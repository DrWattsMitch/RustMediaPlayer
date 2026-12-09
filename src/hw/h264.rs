//! Slice-level H.264 front end for hardware decoders (FFmpeg's
//! `h264dec.c` + `h264_refs.c` driving an `AVHWAccel`: `start_frame`,
//! `decode_slice`, `end_frame`).
//!
//! VAAPI, D3D11VA and Vulkan Video decode macroblocks, not bitstreams. The
//! host parses the parameter sets and slice headers, decides which picture
//! goes into which surface, keeps the decoded picture buffer, derives
//! picture order counts and reference lists, and decides output order.
//! [`H264AccelDecoder`] does all of that in safe Rust, reusing RMP's own
//! parsers ([`crate::codecs::h264::params`], [`crate::codecs::h264::slice`],
//! [`crate::codecs::h264::dpb::PocState`]), and hands each picture to an
//! [`H264Accel`] as one [`H264Picture`]: everything the three APIs' picture
//! and slice parameter structures need.
//!
//! Scope: progressive streams (`frame_mbs_only_flag = 1`), 4:2:0 and
//! 4:2:2, any bit depth the backend accepts, CAVLC and CABAC, I/P/B slices,
//! multiple slices, long-term references, MMCO, reference list
//! modification, explicit weights, frame-num gaps. Interlaced streams (PAFF
//! and MBAFF) are refused by [`probe_sps`] so the caller falls back to the
//! software decoder, which handles them.

use std::collections::HashMap;
use std::sync::Arc;

use super::bitstream::{self, h264_kind};
use super::slots::{Slot, SlotPool};
use super::{
	GpuFrame, GpuTexture, HwBackend, HwDecoder, HwStreamConfig, ReorderQueue, SurfaceFormat,
};
use crate::codecs::h264::consts::{ZIGZAG_4X4, ZIGZAG_8X8};
use crate::codecs::h264::dpb::PocState;
use crate::codecs::h264::nal::unescape;
use crate::codecs::h264::params::{self, Pps, Sps};
use crate::codecs::h264::slice::{self, Mmco, RefModification, SliceHeader, SliceType};
use crate::core::{Keyframe, Packet, Time};
use crate::message::{Message, Result};

pub use crate::codecs::h264::params::ScalingLists;

/// A reference frame in the DPB, as the current picture sees it.
#[derive(Debug, Clone)]
pub struct DpbRef {
	/// The surface. `None` for a "non-existing" frame inferred from a gap
	/// in `frame_num` (8.2.5.2): it may be named in lists but has no
	/// samples.
	pub slot: Option<Slot>,
	/// `FrameNum` of a short-term reference, `LongTermFrameIdx` of a
	/// long-term one (what VA's `frame_idx` and DXVA's `FrameNumList` want).
	pub frame_idx: u32,
	pub long_term: bool,
	/// `TopFieldOrderCnt`, `BottomFieldOrderCnt`.
	pub field_poc: [i32; 2],
}

/// One slice of an [`H264Picture`].
#[derive(Debug)]
pub struct H264Slice<'a> {
	/// The NAL unit as it was in the stream: header byte included,
	/// emulation-prevention bytes kept, no start code.
	pub nal: &'a [u8],
	pub header: &'a SliceHeader,
	/// Bit offset of `slice_data()` from the start of the NAL unit, header
	/// byte included, counted in the *unescaped* payload (FFmpeg's
	/// `get_bits_count(&sl->gb)`, which VA's `slice_data_bit_offset`
	/// takes).
	pub data_bit_offset: u32,
	/// RefPicList0/1 as indices into [`H264Picture::refs`]; `None` is "no
	/// reference picture".
	pub ref_lists: [Vec<Option<usize>>; 2],
}

/// Everything about one picture that VA (`VAPictureParameterBufferH264`,
/// `VASliceParameterBufferH264`, `VAIQMatrixBufferH264`), DXVA
/// (`DXVA_PicParams_H264`, `DXVA_Qmatrix_H264`, `DXVA_Slice_H264_Short`)
/// and Vulkan (`StdVideoDecodeH264PictureInfo`, the SPS/PPS session
/// parameters) take.
#[derive(Debug)]
pub struct H264Picture<'a> {
	pub sps: &'a Sps,
	pub pps: &'a Pps,
	/// The surface to decode into.
	pub target: &'a Slot,
	pub frame_num: u32,
	pub field_poc: [i32; 2],
	pub idr: bool,
	/// `nal_ref_idc != 0`.
	pub reference: bool,
	/// The picture becomes a long-term reference (IDR with
	/// `long_term_reference_flag`, or MMCO 6).
	pub long_term: bool,
	/// Reference frames available to this picture (before its own marking),
	/// at most 16.
	pub refs: &'a [DpbRef],
	pub slices: &'a [H264Slice<'a>],
}

impl H264Picture<'_> {
	/// Scaling lists in zig-zag order, as VA and DXVA take them (despite
	/// `va.h` saying "raster": FFmpeg, Mesa and the Intel drivers all use
	/// scan order).
	pub fn scaling_lists_zigzag(&self) -> ([[u8; 16]; 6], [[u8; 64]; 2]) {
		let s = &self.pps.scaling;
		let mut l4 = [[0u8; 16]; 6];
		let mut l8 = [[0u8; 64]; 2];
		for (dst, src) in l4.iter_mut().zip(&s.l4) {
			for (k, &raster) in ZIGZAG_4X4.iter().enumerate() {
				dst[k] = src[raster as usize];
			}
		}
		for (dst, src) in l8.iter_mut().zip(&s.l8) {
			for (k, &raster) in ZIGZAG_8X8.iter().enumerate() {
				dst[k] = src[raster as usize];
			}
		}
		(l4, l8)
	}
}

/// What [`H264AccelDecoder`] needs from a platform API.
pub trait H264Accel: Send {
	fn backend(&self) -> HwBackend;

	/// `Ok(())` if the device can decode this SPS (profile, level, size,
	/// depth, chroma). Interlace has already been ruled out.
	fn probe(&self, sps: &Sps) -> Result<()>;

	/// (Re)creates the decoder for a new sequence, with `surfaces`
	/// surfaces numbered `0..surfaces`. Called before the first picture
	/// and whenever the size, depth, chroma format or profile changes.
	/// Frames from the previous configuration may still be alive and
	/// must keep their own surfaces.
	fn configure(&mut self, sps: &Sps, surfaces: usize) -> Result<()>;

	/// Submits one picture for decoding into `picture.target`.
	fn decode(&mut self, picture: &H264Picture<'_>) -> Result<()>;

	/// Wraps a decoded surface for the application. The texture must hold
	/// `slot` (a clone) for as long as it lives, so the front end does not
	/// reuse the surface underneath it.
	fn export(&mut self, slot: &Slot) -> Result<Arc<dyn GpuTexture>>;

	/// Layout of the surfaces made by the last [`H264Accel::configure`].
	fn surface_format(&self) -> SurfaceFormat;
}

/// Refuses what the front end does not drive: interlaced coding tools.
pub fn probe_sps(sps: &Sps) -> Result<()> {
	if !sps.frame_mbs_only {
		return Err(Message::Unsupported(
			"interlaced h264 (field pictures / MBAFF) is not hardware accelerated yet".into(),
		));
	}
	Ok(())
}

/// Parses the first SPS of `config` (for [`H264Accel::probe`]).
pub fn config_sps(config: &HwStreamConfig) -> Option<Sps> {
	let nal = config.parameter_sets.sps.first()?;
	params::parse_sps(&unescape(nal.get(1..)?)).ok()
}

#[derive(Debug, Clone)]
struct Entry {
	slot: Option<Slot>,
	frame_num: u32,
	/// `Some(LongTermFrameIdx)` for a long-term reference.
	long_idx: Option<u32>,
	field_poc: [i32; 2],
}

impl Entry {
	fn poc(&self) -> i32 {
		self.field_poc[0].min(self.field_poc[1])
	}

	fn frame_num_wrap(&self, cur: u32, max_frame_num: u32) -> i64 {
		let n = i64::from(self.frame_num);
		if self.frame_num > cur { n - i64::from(max_frame_num) } else { n }
	}

	fn same(&self, other: &Entry) -> bool {
		match (&self.slot, &other.slot) {
			(Some(a), Some(b)) => a.same(b),
			(None, None) => self.frame_num == other.frame_num && self.long_idx == other.long_idx,
			_ => false,
		}
	}
}

#[derive(Debug)]
struct Pending {
	slot: Slot,
	pts: Option<Time>,
	keyframe: Keyframe,
	corrupt: bool,
}

/// Slices of the picture being assembled.
struct PictureInProgress {
	pps_id: usize,
	nal_ref_idc: u8,
	idr: bool,
	frame_num: u32,
	slices: Vec<(Vec<u8>, SliceHeader)>,
	pts: Option<Time>,
	corrupt: bool,
}

/// The configured sequence: what a change of would need a new decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SeqKey {
	profile_idc: u8,
	mb_width: u32,
	mb_height: u32,
	bit_depth: u32,
	chroma_format_idc: u32,
	max_num_ref_frames: u32,
	reorder: usize,
}

impl SeqKey {
	fn of(sps: &Sps) -> Self {
		Self {
			profile_idc: sps.profile_idc,
			mb_width: sps.mb_width,
			mb_height: sps.mb_height,
			bit_depth: sps.bit_depth,
			chroma_format_idc: sps.chroma_format_idc,
			max_num_ref_frames: sps.max_num_ref_frames,
			reorder: sps.reorder_depth(),
		}
	}
}

/// An [`HwDecoder`] for H.264 over any [`H264Accel`].
pub struct H264AccelDecoder<A: H264Accel> {
	accel: A,
	config: HwStreamConfig,
	sps: HashMap<usize, Arc<Sps>>,
	pps: HashMap<usize, Arc<Pps>>,
	seq: Option<SeqKey>,
	active_sps: Option<Arc<Sps>>,
	pool: SlotPool,
	dpb: Vec<Entry>,
	max_long_idx: Option<u32>,
	poc: PocState,
	prev_had_mmco5: bool,
	prev_ref_frame_num: u32,
	output: ReorderQueue<Pending>,
	current: Option<PictureInProgress>,
	/// Waiting for a random access point (start, after reset, after an
	/// error that lost references).
	need_key: bool,
	/// Slices dropped since the last picture (damaged, or before their
	/// parameter sets): the next picture is flagged `corrupt`.
	pending_corrupt: bool,
	/// Surfaces the last configuration made (for diagnostics).
	surfaces: usize,
}

impl<A: H264Accel> H264AccelDecoder<A> {
	/// Front end over `accel`, primed with the parameter sets in `config`.
	pub fn new(accel: A, config: &HwStreamConfig) -> Result<Self> {
		let mut decoder = Self {
			accel,
			config: config.clone(),
			sps: HashMap::new(),
			pps: HashMap::new(),
			seq: None,
			active_sps: None,
			pool: SlotPool::new(0),
			dpb: Vec::new(),
			max_long_idx: None,
			poc: PocState::default(),
			prev_had_mmco5: false,
			prev_ref_frame_num: 0,
			output: ReorderQueue::new(0),
			current: None,
			need_key: true,
			pending_corrupt: false,
			surfaces: 0,
		};
		let sets = config.parameter_sets.clone();
		for nal in sets.sps.iter().chain(&sets.pps) {
			decoder.parameter_set(nal)?;
		}
		Ok(decoder)
	}

	pub fn accel(&self) -> &A {
		&self.accel
	}

	/// Surfaces in the current pool and how many are held (DPB, reorder
	/// queue, application).
	pub fn surface_usage(&self) -> (usize, usize) {
		(self.surfaces, self.pool.in_use())
	}

	/// A slice that could not be used: flags the next picture, unless
	/// decoding has not started yet (joining a stream mid-GOP).
	fn drop_slice(&mut self) {
		if !self.need_key {
			self.pending_corrupt = true;
		}
	}

	fn parameter_set(&mut self, nal: &[u8]) -> Result<()> {
		let Some(kind) = bitstream::h264_nal_type(nal) else { return Ok(()) };
		let rbsp = unescape(&nal[1..]);
		match kind {
			h264_kind::SPS => match params::parse_sps(&rbsp) {
				Ok(sps) => {
					self.sps.insert(sps.id, Arc::new(sps));
				}
				Err(e) => return Err(Message::Unsupported(e.0.into())),
			},
			h264_kind::PPS => {
				let lookup = |id| self.sps.get(&id).map(|s| Sps::clone(s));
				match params::parse_pps(&rbsp, lookup) {
					Ok(pps) => {
						self.pps.insert(pps.id, Arc::new(pps));
					}
					Err(e) => return Err(Message::Unsupported(e.0.into())),
				}
			}
			_ => {}
		}
		Ok(())
	}

	/// Runs one NAL unit; finished pictures go to `out`.
	fn nal(&mut self, nal: &[u8], pts: Option<Time>, out: &mut Vec<GpuFrame>) -> Result<()> {
		let Some(&header) = nal.first() else { return Ok(()) };
		let kind = header & 0x1F;
		let ref_idc = (header >> 5) & 3;
		match kind {
			h264_kind::SLICE | h264_kind::IDR => {
				let rbsp = unescape(&nal[1..]);
				let Some(pps_id) = slice::peek_pps_id(&rbsp) else {
					self.drop_slice();
					return Ok(());
				};
				let Some(pps) = self.pps.get(&pps_id).cloned() else {
					// Slices before their parameter sets (joined mid-stream).
					self.drop_slice();
					return Ok(());
				};
				let Some(sps) = self.sps.get(&pps.sps_id).cloned() else {
					self.drop_slice();
					return Ok(());
				};
				let h = match slice::parse(&rbsp, kind, ref_idc, &sps, &pps) {
					Ok(h) => h,
					Err(_) => {
						self.drop_slice();
						return Ok(());
					}
				};
				if self.current.as_ref().is_some_and(|c| starts_new_picture(c, &h)) {
					self.finish_picture(out)?;
				}
				let cur = self.current.get_or_insert_with(|| PictureInProgress {
					pps_id,
					nal_ref_idc: ref_idc,
					idr: h.idr,
					frame_num: h.frame_num,
					slices: Vec::new(),
					pts,
					corrupt: false,
				});
				if h.redundant_pic_cnt == 0 {
					cur.slices.push((nal.to_vec(), h));
				}
			}
			h264_kind::SPS | h264_kind::PPS => {
				self.finish_picture(out)?;
				match self.parameter_set(nal) {
					// A coding tool the hardware path can't take: let the
					// caller fall back to software.
					Err(Message::Unsupported(e)) if e.contains("not supported") => {
						return Err(Message::Unsupported(e));
					}
					// A damaged parameter set: keep the previous one.
					Err(_) => self.drop_slice(),
					Ok(()) => {}
				}
			}
			// AUD, end of sequence, end of stream.
			9..=11 => self.finish_picture(out)?,
			// Data partitioning exists only in the Extended profile; elsewhere
			// these types are damage.
			2..=4 if self.sps.values().any(|s| s.profile_idc == 88) => {
				return Err(Message::Unsupported("h264 data partitioning is not supported".into()));
			}
			2..=4 => self.drop_slice(),
			_ => {}
		}
		Ok(())
	}

	fn configure(&mut self, sps: &Arc<Sps>, out: &mut Vec<GpuFrame>) -> Result<()> {
		let key = SeqKey::of(sps);
		if self.seq.as_ref() == Some(&key) {
			self.active_sps = Some(sps.clone());
			return Ok(());
		}
		probe_sps(sps)?;
		self.accel.probe(sps)?;
		// Everything decoded with the old configuration goes out first.
		self.drain_output(out)?;
		self.dpb.clear();
		let reorder = sps.reorder_depth();
		let surfaces =
			(sps.max_num_ref_frames as usize).max(1) + reorder + 1 + self.config.extra_surfaces;
		self.accel.configure(sps, surfaces)?;
		self.pool = SlotPool::new(surfaces);
		self.surfaces = surfaces;
		self.output.set_depth(reorder);
		self.seq = Some(key);
		self.active_sps = Some(sps.clone());
		Ok(())
	}

	fn drain_output(&mut self, out: &mut Vec<GpuFrame>) -> Result<()> {
		for p in self.output.drain() {
			out.push(self.export(p)?);
		}
		Ok(())
	}

	fn export(&mut self, p: Pending) -> Result<GpuFrame> {
		let texture = self.accel.export(&p.slot)?;
		let sps = self.active_sps.as_ref().ok_or(Message::Codec("h264 export without a sequence"))?;
		let mut frame = GpuFrame::new(
			texture,
			sps.width(),
			sps.height(),
			self.accel.surface_format(),
			p.pts,
			p.keyframe,
		);
		frame.corrupt = p.corrupt;
		Ok(frame)
	}

	fn finish_picture(&mut self, out: &mut Vec<GpuFrame>) -> Result<()> {
		let Some(pic) = self.current.take() else { return Ok(()) };
		if pic.slices.is_empty() {
			return Ok(());
		}
		let Some(pps) = self.pps.get(&pic.pps_id).cloned() else { return Ok(()) };
		let Some(sps) = self.sps.get(&pps.sps_id).cloned() else { return Ok(()) };
		let all_intra = pic.slices.iter().all(|(_, h)| h.slice_type == SliceType::I);
		if self.need_key && !pic.idr && !all_intra {
			return Ok(()); // no references yet
		}
		self.configure(&sps, out)?;
		// Before any state changes, so a full pool can be retried with the
		// same packet once the application releases frames.
		let target = self.pool.acquire().ok_or(Message::Codec(
			"hardware surface pool exhausted (the application holds too many frames)",
		))?;

		let first = &pic.slices[0].1;
		let max_frame_num = sps.max_frame_num();

		// Frame-num gaps (8.2.5.2): "non-existing" short-term frames.
		if !pic.idr && self.seq.is_some() && !self.need_key {
			let expected = (self.prev_ref_frame_num + 1) % max_frame_num;
			if pic.frame_num != self.prev_ref_frame_num && pic.frame_num != expected {
				self.fill_gap(&sps, pic.frame_num);
			}
		}

		let (top, bottom) = self.poc.compute(&sps, first, self.prev_had_mmco5);
		let cur_poc = top.min(bottom);
		let mmco5 = first.mmco.as_ref().is_some_and(|ops| ops.contains(&Mmco::Reset));
		if pic.idr || mmco5 {
			// The POC restarts: everything waiting goes out first.
			self.drain_output(out)?;
		}

		// The DPB as this picture sees it.
		let refs: Vec<DpbRef> = self
			.dpb
			.iter()
			.map(|e| DpbRef {
				slot: e.slot.clone(),
				frame_idx: e.long_idx.unwrap_or(e.frame_num),
				long_term: e.long_idx.is_some(),
				field_poc: e.field_poc,
			})
			.collect();
		let mut slices = Vec::with_capacity(pic.slices.len());
		let mut corrupt = pic.corrupt | std::mem::take(&mut self.pending_corrupt);
		for (nal, h) in &pic.slices {
			let ref_lists = match self.ref_lists(h, &sps, cur_poc) {
				Ok(lists) => lists,
				Err(_) => {
					corrupt = true;
					let n = h.num_ref_idx;
					[vec![None; n[0]], vec![None; n[1]]]
				}
			};
			corrupt |= ref_lists.iter().flatten().any(Option::is_none);
			slices.push(H264Slice {
				nal,
				header: h,
				data_bit_offset: (h.data_bit_offset + 8) as u32,
				ref_lists,
			});
		}
		let long_term = (pic.idr && first.long_term_reference)
			|| first
				.mmco
				.as_ref()
				.is_some_and(|ops| ops.iter().any(|o| matches!(o, Mmco::CurrentToLong { .. })));
		let picture = H264Picture {
			sps: &sps,
			pps: &pps,
			target: &target,
			frame_num: pic.frame_num,
			field_poc: [top, bottom],
			idr: pic.idr,
			reference: pic.nal_ref_idc != 0,
			long_term,
			refs: &refs,
			slices: &slices,
		};
		let decoded = self.accel.decode(&picture);
		drop(slices);
		if let Err(e) = decoded {
			// The surface goes back to the pool; later pictures that needed
			// this one will be concealed by the hardware or skipped.
			self.pending_corrupt = true;
			if pic.nal_ref_idc != 0 {
				self.need_key = true;
			}
			return Err(e);
		}
		self.need_key = false;

		// Reference marking (8.2.5).
		let (mut top, mut bottom) = (top, bottom);
		let mut frame_num = pic.frame_num;
		if pic.nal_ref_idc != 0 {
			let mut long_idx = None;
			if pic.idr {
				self.dpb.clear();
				if first.long_term_reference {
					long_idx = Some(0);
					self.max_long_idx = Some(0);
				} else {
					self.max_long_idx = None;
				}
			} else if let Some(ops) = &first.mmco {
				for &op in ops {
					self.mmco(op, first, max_frame_num, &mut long_idx);
				}
			} else {
				self.sliding_window(&sps, pic.frame_num);
			}
			if mmco5 {
				let temp = top.min(bottom);
				top -= temp;
				bottom -= temp;
				frame_num = 0;
			}
			let max_refs = sps.max_num_ref_frames.max(1) as usize;
			if long_idx.is_none() && self.dpb.len() >= max_refs {
				self.sliding_window(&sps, frame_num);
			}
			self.dpb.push(Entry {
				slot: Some(target.clone()),
				frame_num,
				long_idx,
				field_poc: [top, bottom],
			});
			self.prev_ref_frame_num = frame_num;
		}
		if mmco5 {
			self.poc.after_mmco5(top);
		}
		self.prev_had_mmco5 = mmco5;

		let keyframe = if pic.idr || all_intra { Keyframe::Key } else { Keyframe::NonKey };
		for p in self
			.output
			.push(i64::from(top.min(bottom)), Pending { slot: target, pts: pic.pts, keyframe, corrupt })
		{
			out.push(self.export(p)?);
		}
		Ok(())
	}

	fn fill_gap(&mut self, sps: &Sps, frame_num: u32) {
		let max = sps.max_frame_num();
		let mut n = (self.prev_ref_frame_num + 1) % max;
		// Only the last max_num_ref_frames can survive the sliding window.
		let gap = (frame_num + max - n) % max;
		let keep = sps.max_num_ref_frames.max(1);
		if gap > keep {
			n = (frame_num + max - keep) % max;
		}
		while n != frame_num {
			self.sliding_window(sps, n);
			self.dpb.push(Entry { slot: None, frame_num: n, long_idx: None, field_poc: [0, 0] });
			self.prev_ref_frame_num = n;
			n = (n + 1) % max;
		}
	}

	/// Drops the short-term reference with the smallest FrameNumWrap when the
	/// DPB is full (8.2.5.3).
	fn sliding_window(&mut self, sps: &Sps, cur_frame_num: u32) {
		let max = sps.max_frame_num();
		let limit = sps.max_num_ref_frames.max(1) as usize;
		while self.dpb.len() >= limit {
			let oldest = self
				.dpb
				.iter()
				.enumerate()
				.filter(|(_, e)| e.long_idx.is_none())
				.min_by_key(|(_, e)| e.frame_num_wrap(cur_frame_num, max))
				.map(|(i, _)| i);
			match oldest {
				Some(i) => {
					self.dpb.remove(i);
				}
				None => break,
			}
		}
	}

	fn mmco(&mut self, op: Mmco, h: &SliceHeader, max_frame_num: u32, cur_long: &mut Option<u32>) {
		let curr = i64::from(h.frame_num);
		let short_by_pic_num = |dpb: &[Entry], diff: u32| {
			let pic_num = curr - (i64::from(diff) + 1);
			dpb.iter().position(|e| {
				e.long_idx.is_none() && e.frame_num_wrap(h.frame_num, max_frame_num) == pic_num
			})
		};
		match op {
			Mmco::ForgetShort { diff } => {
				if let Some(i) = short_by_pic_num(&self.dpb, diff) {
					self.dpb.remove(i);
				}
			}
			Mmco::ForgetLong { long_term_pic_num } => {
				self.dpb.retain(|e| e.long_idx != Some(long_term_pic_num));
			}
			Mmco::ShortToLong { diff, long_term_frame_idx } => {
				if let Some(i) = short_by_pic_num(&self.dpb, diff) {
					let keep = self.dpb[i].clone();
					self.dpb.retain(|e| e.long_idx != Some(long_term_frame_idx) || e.same(&keep));
					if let Some(e) = self.dpb.iter_mut().find(|e| e.same(&keep)) {
						e.long_idx = Some(long_term_frame_idx);
					}
				}
			}
			Mmco::MaxLongIdx { max_plus1 } => {
				self.max_long_idx = max_plus1.checked_sub(1);
				let max = self.max_long_idx;
				self.dpb.retain(|e| match (e.long_idx, max) {
					(Some(i), Some(m)) => i <= m,
					(Some(_), None) => false,
					(None, _) => true,
				});
			}
			Mmco::Reset => {
				self.dpb.clear();
				self.max_long_idx = None;
			}
			Mmco::CurrentToLong { long_term_frame_idx } => {
				self.dpb.retain(|e| e.long_idx != Some(long_term_frame_idx));
				*cur_long = Some(long_term_frame_idx);
			}
		}
	}

	/// RefPicList0/1 for a frame slice (8.2.4.2.1, 8.2.4.2.3, 8.2.4.3), as
	/// indices into the DPB.
	fn ref_lists(&self, h: &SliceHeader, sps: &Sps, cur_poc: i32) -> Result<[Vec<Option<usize>>; 2]> {
		let max_frame_num = sps.max_frame_num();
		let short: Vec<usize> =
			(0..self.dpb.len()).filter(|&i| self.dpb[i].long_idx.is_none()).collect();
		let mut long: Vec<usize> =
			(0..self.dpb.len()).filter(|&i| self.dpb[i].long_idx.is_some()).collect();
		long.sort_by_key(|&i| self.dpb[i].long_idx);
		let fnw = |i: usize| self.dpb[i].frame_num_wrap(h.frame_num, max_frame_num);
		let poc = |i: usize| self.dpb[i].poc();
		let mut init: [Vec<usize>; 2] = match h.slice_type {
			SliceType::I => return Ok([Vec::new(), Vec::new()]),
			SliceType::P => {
				let mut s = short;
				s.sort_by_key(|&i| std::cmp::Reverse(fnw(i)));
				s.extend(&long);
				[s, Vec::new()]
			}
			SliceType::B => {
				let mut before: Vec<usize> = short.iter().copied().filter(|&i| poc(i) <= cur_poc).collect();
				let mut after: Vec<usize> = short.iter().copied().filter(|&i| poc(i) > cur_poc).collect();
				before.sort_by_key(|&i| std::cmp::Reverse(poc(i)));
				after.sort_by_key(|&i| poc(i));
				let mut l0: Vec<usize> = before.iter().chain(&after).copied().collect();
				let mut l1: Vec<usize> = after.iter().chain(&before).copied().collect();
				l0.extend(&long);
				l1.extend(&long);
				[l0, l1]
			}
		};
		if init[1].len() > 1 && init[0] == init[1] {
			init[1].swap(0, 1);
		}
		let mut lists: [Vec<Option<usize>>; 2] = [Vec::new(), Vec::new()];
		for l in 0..2 {
			let n = h.num_ref_idx[l];
			let mut list: Vec<Option<usize>> = init[l].iter().take(n).copied().map(Some).collect();
			list.resize(n, None);
			self.modify(&mut list, &h.ref_mods[l], h, max_frame_num)?;
			lists[l] = list;
		}
		Ok(lists)
	}

	fn modify(
		&self,
		list: &mut Vec<Option<usize>>,
		mods: &[RefModification],
		h: &SliceHeader,
		max_frame_num: u32,
	) -> Result<()> {
		let n = list.len();
		let curr = i64::from(h.frame_num);
		let max = i64::from(max_frame_num);
		let mut pred = curr;
		for (ref_idx, m) in mods.iter().enumerate() {
			if ref_idx >= n {
				return Err(Message::Codec("too many reference list modifications"));
			}
			let found = match *m {
				RefModification::ShortTerm { add, abs_diff } => {
					let diff = i64::from(abs_diff) + 1;
					if diff > max {
						return Err(Message::Codec("invalid abs_diff_pic_num"));
					}
					let mut no_wrap = if add { pred + diff } else { pred - diff };
					if no_wrap < 0 {
						no_wrap += max;
					} else if no_wrap >= max {
						no_wrap -= max;
					}
					pred = no_wrap;
					let pic_num = if no_wrap > curr { no_wrap - max } else { no_wrap };
					(0..self.dpb.len()).find(|&i| {
						self.dpb[i].long_idx.is_none()
							&& self.dpb[i].frame_num_wrap(h.frame_num, max_frame_num) == pic_num
					})
				}
				RefModification::LongTerm(num) => {
					(0..self.dpb.len()).find(|&i| self.dpb[i].long_idx == Some(num))
				}
			}
			.ok_or(Message::Codec("reference list modification names a missing picture"))?;
			list.insert(ref_idx, Some(found));
			let mut k = ref_idx + 1;
			while k < list.len() {
				if list[k] == Some(found) {
					list.remove(k);
				} else {
					k += 1;
				}
			}
			list.truncate(n);
			list.resize(n, None);
		}
		Ok(())
	}
}

/// First slice of a new primary coded picture (7.4.1.2.4), for streams
/// that put several pictures in one packet or split one across packets.
fn starts_new_picture(cur: &PictureInProgress, h: &SliceHeader) -> bool {
	let Some((_, prev)) = cur.slices.last() else { return false };
	h.first_mb == 0
		|| h.frame_num != cur.frame_num
		|| h.pps_id != cur.pps_id
		|| (h.nal_ref_idc == 0) != (cur.nal_ref_idc == 0)
		|| h.idr != cur.idr
		|| (h.idr && h.idr_pic_id != prev.idr_pic_id)
		|| h.poc_lsb != prev.poc_lsb
		|| h.delta_poc_bottom != prev.delta_poc_bottom
		|| h.delta_poc != prev.delta_poc
}

impl<A: H264Accel> HwDecoder for H264AccelDecoder<A> {
	fn backend(&self) -> HwBackend {
		self.accel.backend()
	}

	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		let nals = bitstream::split_nals(&packet.data, self.config.packetization);
		for nal in nals {
			self.nal(nal, packet.pts, &mut out)?;
		}
		// Demuxers give whole access units: the picture is complete.
		self.finish_picture(&mut out)?;
		Ok(out)
	}

	fn flush(&mut self) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		self.finish_picture(&mut out)?;
		self.drain_output(&mut out)?;
		// End of stream: references are not needed any more.
		self.dpb.clear();
		Ok(out)
	}

	fn reset(&mut self) -> Result<()> {
		self.current = None;
		self.output.clear();
		self.dpb.clear();
		self.max_long_idx = None;
		self.poc = PocState::default();
		self.prev_had_mmco5 = false;
		self.prev_ref_frame_num = 0;
		self.need_key = true;
		self.pending_corrupt = false;
		Ok(())
	}
}
