//! Slice-level HEVC front end for hardware decoders (FFmpeg's
//! `hevcdec.c` + `hevc_refs.c` driving an `AVHWAccel`).
//!
//! As with [`super::h264`], VAAPI, D3D11VA and Vulkan Video only
//! reconstruct CTUs. [`HevcAccelDecoder`] parses the parameter sets and
//! slice segment headers with RMP's own parsers
//! ([`crate::codecs::hevc::ps`], [`crate::codecs::hevc::slice`]), derives
//! picture order counts (8.3.1), applies the reference picture set (8.3.2),
//! builds RefPicList0/1 per slice (8.3.4), runs the C.5.2 "bumping" output
//! process, and hands each picture to an [`HevcAccel`] as one
//! [`HevcPicture`]: what `VAPictureParameterBufferHEVC` +
//! `VASliceParameterBufferHEVC` + `VAIQMatrixBufferHEVC`,
//! `DXVA_PicParams_HEVC` + `DXVA_Qmatrix_HEVC` + `DXVA_Slice_HEVC_Short` and
//! `StdVideoDecodeH265PictureInfo` take.
//!
//! The reference handling and output order are those of RMP's software
//! HEVC decoder, which is bit-exact with FFmpeg; the tests compare the two
//! slice by slice.
//!
//! Scope: Main, Main 10 and Main Still Picture (4:2:0, 8 or 10 bits),
//! tiles, WPP, dependent slice segments, long-term references, weighted
//! prediction, scaling lists. Range extensions (4:2:2, 4:4:4, 12 bits) are
//! refused in [`probe_sps`] so the caller falls back to software.

use std::sync::Arc;

use super::accel::{AccelSequence, AccelSession};
use super::bitstream;
use super::slots::{Slot, SlotPool};
use super::{ChromaFormat, GpuFrame, HwBackend, HwCodec, HwDecoder, HwStreamConfig};
use crate::codecs::hevc::ps::{MAX_PPS, MAX_SPS, Pps, ScalingList, Sps};
use crate::codecs::hevc::slice::{self, SliceHeader, SliceType, is_idr, is_irap, nal};
use crate::core::{Keyframe, Packet, Time};
use crate::message::{Message, Result};

/// A picture in the DPB, as the current picture sees it.
#[derive(Debug, Clone)]
pub struct HevcRef {
	/// The surface. `None` for a reference the RPS names but the DPB
	/// lacks (lost, or before the random access point): it has no
	/// samples, and the picture is flagged corrupt.
	pub slot: Option<Slot>,
	pub poc: i32,
	pub long_term: bool,
}

/// One slice segment of an [`HevcPicture`].
#[derive(Debug)]
pub struct HevcSlice<'a> {
	/// The NAL unit as it was in the stream: 2-byte header included,
	/// emulation-prevention bytes kept, no start code.
	pub nal: &'a [u8],
	pub header: &'a SliceHeader,
	/// Offset of `slice_data()` in [`Self::nal`] (escaped bytes, header
	/// included): VA's `slice_data_byte_offset`.
	pub data_offset: u32,
	/// Emulation-prevention bytes before [`Self::data_offset`] (VA's
	/// `slice_data_num_emu_prevn_bytes`).
	pub header_emulation_bytes: u32,
	/// RefPicList0/1 as indices into [`HevcPicture::refs`]. Dependent
	/// segments repeat their independent segment's lists.
	pub ref_lists: [Vec<usize>; 2],
}

/// Everything about one picture that the VA, DXVA and Vulkan HEVC
/// structures take.
#[derive(Debug)]
pub struct HevcPicture<'a> {
	pub sps: &'a Sps,
	pub pps: &'a Pps,
	/// Tile column widths and row heights in CTBs (uniform spacing
	/// resolved).
	pub tile_columns: &'a [u32],
	pub tile_rows: &'a [u32],
	/// The scaling lists in effect (PPS, else SPS), raster order, or
	/// `None` when scaling lists are off (flat 16).
	pub scaling: Option<&'a ScalingList>,
	/// The surface to decode into.
	pub target: &'a Slot,
	pub poc: i32,
	/// NAL unit type of the picture's slices.
	pub nal_type: u8,
	/// The picture is used for reference by later pictures (it is not a
	/// sub-layer non-reference picture of the highest sub-layer).
	pub reference: bool,
	/// Every picture the RPS keeps (StCurrBefore, StCurrAfter, StFoll,
	/// LtCurr, LtFoll), at most 15.
	pub refs: &'a [HevcRef],
	/// RefPicSetStCurrBefore, RefPicSetStCurrAfter, RefPicSetLtCurr as
	/// indices into [`Self::refs`], at most 8 each.
	pub st_curr_before: &'a [usize],
	pub st_curr_after: &'a [usize],
	pub lt_curr: &'a [usize],
	pub slices: &'a [HevcSlice<'a>],
}

impl HevcPicture<'_> {
	pub fn irap(&self) -> bool {
		is_irap(self.nal_type)
	}

	pub fn idr(&self) -> bool {
		is_idr(self.nal_type)
	}

	/// Every slice is an I slice.
	pub fn intra(&self) -> bool {
		self.slices.iter().all(|s| s.header.slice_type == SliceType::I)
	}

	/// The first slice segment's header (picture-level fields: RPS bits,
	/// `slice_temporal_mvp_enabled_flag`...).
	pub fn first_header(&self) -> &SliceHeader {
		self.slices[0].header
	}

	/// Scaling lists in up-right diagonal scan order, as VA and DXVA take
	/// them (`ScalingList4x4[6][16]`, `8x8[6][64]`, `16x16[6][64]`,
	/// `32x32[2][64]`, `DC16x16[6]`, `DC32x32[2]`). Flat 16 when scaling
	/// lists are off.
	pub fn scaling_lists_diagonal(&self) -> ScalingListsScan {
		let flat = ScalingList { sl: [[[16; 64]; 6]; 4], dc: [[16; 6]; 2] };
		let s = self.scaling.unwrap_or(&flat);
		let scan4 = crate::codecs::hevc::ps::diag_scan(4);
		let scan8 = crate::codecs::hevc::ps::diag_scan(8);
		let mut out = ScalingListsScan {
			l4: [[0; 16]; 6],
			l8: [[0; 64]; 6],
			l16: [[0; 64]; 6],
			l32: [[0; 64]; 2],
			dc16: [0; 6],
			dc32: [0; 2],
		};
		for m in 0..6 {
			for (j, &(x, y)) in scan4.iter().enumerate() {
				out.l4[m][j] = s.sl[0][m][usize::from(y) * 4 + usize::from(x)];
			}
			for (j, &(x, y)) in scan8.iter().enumerate() {
				let pos = usize::from(y) * 8 + usize::from(x);
				out.l8[m][j] = s.sl[1][m][pos];
				out.l16[m][j] = s.sl[2][m][pos];
				if m < 2 {
					out.l32[m][j] = s.sl[3][m * 3][pos];
				}
			}
			out.dc16[m] = s.dc[0][m];
			if m < 2 {
				out.dc32[m] = s.dc[1][m * 3];
			}
		}
		out
	}
}

/// Scaling lists in scan order (see [`HevcPicture::scaling_lists_diagonal`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingListsScan {
	pub l4: [[u8; 16]; 6],
	pub l8: [[u8; 64]; 6],
	pub l16: [[u8; 64]; 6],
	/// matrixId 0 (intra) and 1 (inter) of the 32x32 lists (FFmpeg's
	/// `sl[3][0]` and `sl[3][3]`).
	pub l32: [[u8; 64]; 2],
	pub dc16: [u8; 6],
	pub dc32: [u8; 2],
}

/// What [`HevcAccelDecoder`] needs from a platform API.
pub trait HevcAccel: AccelSession {
	/// Submits one picture for decoding into `picture.target`.
	fn decode_hevc(&mut self, picture: &HevcPicture<'_>) -> Result<()>;
}

/// Refuses what the hardware path does not drive: range extensions
/// (4:2:2, 4:4:4, more than 10 bits, RExt coding tools).
pub fn probe_sps(sps: &Sps) -> Result<()> {
	if sps.chroma_format_idc != 1 || sps.bit_depth > 10 {
		return Err(Message::Unsupported(format!(
			"hevc {} at {} bits is not hardware accelerated (Main / Main 10 4:2:0 only)",
			match sps.chroma_format_idc {
				0 => "4:0:0",
				2 => "4:2:2",
				3 => "4:4:4",
				_ => "4:2:0",
			},
			sps.bit_depth
		)));
	}
	if sps.transform_skip_rotation
		|| sps.transform_skip_context
		|| sps.implicit_rdpcm
		|| sps.explicit_rdpcm
		|| sps.intra_smoothing_disabled
		|| sps.high_precision_offsets
		|| sps.persistent_rice_adaptation
	{
		return Err(Message::Unsupported(
			"hevc range extension coding tools are not hardware accelerated".into(),
		));
	}
	Ok(())
}

/// The profile a 4:2:0 SPS needs: `general_profile_idc` when it is one of
/// Main (1), Main 10 (2), Main Still Picture (3), else inferred from the
/// bit depth (streams that signal 0, or RExt streams that only use Main
/// tools).
pub fn profile_of(sps: &Sps) -> u32 {
	match sps.profile_idc {
		1..=3 if !(sps.profile_idc != 2 && sps.bit_depth > 8) => u32::from(sps.profile_idc),
		_ if sps.bit_depth > 8 => 2,
		_ => 1,
	}
}

/// The sequence an SPS needs, with `surfaces` surfaces.
pub fn sequence_of(sps: &Sps, surfaces: usize) -> AccelSequence {
	AccelSequence {
		codec: HwCodec::Hevc,
		profile: profile_of(sps),
		bit_depth: sps.bit_depth as u8,
		chroma: ChromaFormat::Yuv420,
		coded_width: sps.width,
		coded_height: sps.height,
		crop: visible(sps),
		surfaces,
	}
}

fn visible(sps: &Sps) -> [u32; 4] {
	let [l, r, t, b] = sps.crop;
	[l, t, sps.width - l - r, sps.height - t - b]
}

/// Parses the first SPS of `config` (for probing).
pub fn config_sps(config: &HwStreamConfig) -> Option<Sps> {
	let nal = config.parameter_sets.sps.first()?;
	Sps::parse(&unescape(nal)).ok()
}

/// Checks a stream's configuration on a device: the SPS (when the
/// container gives it) through [`probe_sps`] and `device_probe`.
pub fn probe_config(
	config: &HwStreamConfig,
	device_probe: impl Fn(&AccelSequence) -> Result<()>,
) -> Result<()> {
	match config_sps(config) {
		Some(sps) => {
			probe_sps(&sps)?;
			device_probe(&sequence_of(&sps, 1))
		}
		// In-band parameter sets: checked when they arrive.
		None => Ok(()),
	}
}

fn unescape(nal: &[u8]) -> Vec<u8> {
	let mut out = Vec::with_capacity(nal.len());
	let mut zeros = 0;
	for &b in nal {
		if zeros >= 2 && b == 3 {
			zeros = 0;
			continue;
		}
		zeros = if b == 0 { zeros + 1 } else { 0 };
		out.push(b);
	}
	out
}

/// Converts an offset in the unescaped NAL unit to one in the escaped NAL
/// unit; also returns the emulation-prevention bytes before it.
pub fn escaped_offset(nal: &[u8], unescaped: usize) -> (usize, usize) {
	let (mut zeros, mut seen, mut emu) = (0, 0, 0);
	for (i, &b) in nal.iter().enumerate() {
		if zeros >= 2 && b == 3 {
			zeros = 0;
			emu += 1;
			continue;
		}
		if seen == unescaped {
			return (i, emu);
		}
		zeros = if b == 0 { zeros + 1 } else { 0 };
		seen += 1;
	}
	(nal.len(), emu)
}

/// Tile column widths and row heights of a PPS, in CTBs.
type TileSizes = (Vec<u32>, Vec<u32>);

#[derive(Debug)]
struct Entry {
	slot: Slot,
	poc: i32,
	short_ref: bool,
	long_ref: bool,
	/// Waiting for output.
	output: bool,
	pts: Option<Time>,
	keyframe: Keyframe,
	corrupt: bool,
}

/// Slice segments of the picture being assembled.
struct PictureInProgress {
	nal_type: u8,
	tid: u8,
	pts: Option<Time>,
	slices: Vec<(Vec<u8>, SliceHeader)>,
}

/// The configured sequence: what a change of needs a new decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SeqKey {
	seq: AccelSequence,
	max_dec_pic_buffering: u32,
}

/// An [`HwDecoder`] for HEVC over any [`HevcAccel`].
pub struct HevcAccelDecoder<A: HevcAccel> {
	accel: A,
	config: HwStreamConfig,
	sps: Vec<Option<Arc<Sps>>>,
	pps: Vec<Option<Arc<Pps>>>,
	/// Tile column widths / row heights per PPS id.
	tiles: Vec<Option<Arc<TileSizes>>>,
	seq: Option<SeqKey>,
	active_sps: Option<Arc<Sps>>,
	pool: SlotPool,
	dpb: Vec<Entry>,
	prev_tid0_poc: i32,
	/// The next IRAP starts a coded video sequence (start, after EOS).
	first_picture: bool,
	no_rasl_output: bool,
	current: Option<PictureInProgress>,
	/// Waiting for a random access point (start, after reset, after an
	/// error that lost references).
	need_key: bool,
	pending_corrupt: bool,
	surfaces: usize,
}

#[derive(Debug)]
struct Pending {
	slot: Slot,
	pts: Option<Time>,
	keyframe: Keyframe,
	corrupt: bool,
}

impl<A: HevcAccel> HevcAccelDecoder<A> {
	/// Front end over `accel`, primed with the parameter sets in `config`.
	pub fn new(accel: A, config: &HwStreamConfig) -> Result<Self> {
		let mut decoder = Self {
			accel,
			config: config.clone(),
			sps: vec![None; MAX_SPS],
			pps: vec![None; MAX_PPS],
			tiles: vec![None; MAX_PPS],
			seq: None,
			active_sps: None,
			pool: SlotPool::new(0),
			dpb: Vec::new(),
			prev_tid0_poc: 0,
			first_picture: true,
			no_rasl_output: true,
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

	/// Surfaces in the current pool and how many are held.
	pub fn surface_usage(&self) -> (usize, usize) {
		(self.surfaces, self.pool.in_use())
	}

	fn drop_slice(&mut self) {
		if !self.need_key {
			self.pending_corrupt = true;
		}
	}

	fn parameter_set(&mut self, nal: &[u8]) -> Result<()> {
		let Some(kind) = bitstream::hevc_nal_type(nal) else { return Ok(()) };
		let rbsp = unescape(nal);
		match kind {
			nal::SPS => {
				let sps = Sps::parse(&rbsp).map_err(|e| Message::Unsupported(e.0.into()))?;
				let id = sps.id;
				self.sps[id] = Some(Arc::new(sps));
			}
			nal::PPS => {
				let pps = Pps::parse(&rbsp, &self.sps).map_err(|e| Message::Unsupported(e.0.into()))?;
				let sps = self.sps[pps.sps_id]
					.clone()
					.ok_or_else(|| Message::Unsupported("hevc: pps without sps".into()))?;
				let layout = pps.layout(&sps).map_err(|e| Message::Unsupported(e.0.into()))?;
				let sizes = |bd: &[u32]| bd.windows(2).map(|w| w[1] - w[0]).collect::<Vec<u32>>();
				let id = pps.id;
				self.tiles[id] = Some(Arc::new((sizes(&layout.col_bd), sizes(&layout.row_bd))));
				self.pps[id] = Some(Arc::new(pps));
			}
			_ => {}
		}
		Ok(())
	}

	fn nal(&mut self, data: &[u8], pts: Option<Time>, out: &mut Vec<GpuFrame>) -> Result<()> {
		if data.len() < 3 || data[0] & 0x80 != 0 {
			return Ok(());
		}
		let t = (data[0] >> 1) & 0x3f;
		let layer = ((data[0] & 1) << 5) | (data[1] >> 3);
		let tid = (data[1] & 7).saturating_sub(1);
		if layer != 0 {
			return Ok(());
		}
		match t {
			nal::VPS => {}
			nal::SPS | nal::PPS => {
				self.finish_picture(out)?;
				if self.parameter_set(data).is_err() {
					// A damaged parameter set: keep the previous one.
					self.drop_slice();
				}
			}
			nal::AUD => self.finish_picture(out)?,
			nal::EOS | nal::EOB => {
				self.finish_picture(out)?;
				self.first_picture = true;
			}
			0..=9 | 16..=21 => {
				// first_slice_segment_in_pic_flag.
				if data[2] & 0x80 != 0 {
					self.finish_picture(out)?;
					self.current = Some(PictureInProgress { nal_type: t, tid, pts, slices: Vec::new() });
				}
				let Some(cur) = self.current.as_mut() else {
					// Joined mid-picture.
					self.drop_slice();
					return Ok(());
				};
				if cur.nal_type != t {
					self.pending_corrupt = true;
					return Ok(());
				}
				let prev = cur.slices.iter().rev().map(|(_, h)| h).find(|h| !h.dependent);
				match slice::parse(&unescape(data), t, &self.sps, &self.pps, prev) {
					Ok(h) => self.current.as_mut().expect("checked").slices.push((data.to_vec(), h)),
					Err(_) => self.drop_slice(),
				}
			}
			_ => {}
		}
		Ok(())
	}

	fn configure(&mut self, sps: &Arc<Sps>, out: &mut Vec<GpuFrame>) -> Result<()> {
		let dpb = sps.max_dec_pic_buffering.max(1);
		let surfaces = dpb as usize + 2 + self.config.extra_surfaces;
		let key = SeqKey { seq: sequence_of(sps, surfaces), max_dec_pic_buffering: dpb };
		if self.seq.as_ref() == Some(&key) {
			self.active_sps = Some(sps.clone());
			return Ok(());
		}
		probe_sps(sps)?;
		self.accel.probe(&key.seq)?;
		// Everything decoded with the old configuration goes out first.
		while self.bump(out)? {}
		self.dpb.clear();
		self.accel.configure(&key.seq)?;
		self.pool = SlotPool::new(surfaces);
		self.surfaces = surfaces;
		self.seq = Some(key);
		self.active_sps = Some(sps.clone());
		Ok(())
	}

	fn export(&mut self, p: Pending) -> Result<GpuFrame> {
		let sps = self.active_sps.as_ref().ok_or(Message::Codec("hevc export without a sequence"))?;
		let crop = visible(sps);
		let [_, _, w, h] = crop;
		let texture = self.accel.export(&p.slot, crop)?;
		let mut frame = GpuFrame::new(texture, w, h, self.accel.surface_format(), p.pts, p.keyframe);
		frame.corrupt = p.corrupt;
		Ok(frame)
	}

	/// Outputs the waiting picture with the smallest POC (C.5.2.4).
	/// Returns false if none is waiting.
	fn bump(&mut self, out: &mut Vec<GpuFrame>) -> Result<bool> {
		let Some(k) = self
			.dpb
			.iter()
			.enumerate()
			.filter(|(_, e)| e.output)
			.min_by_key(|(_, e)| e.poc)
			.map(|(k, _)| k)
		else {
			return Ok(false);
		};
		let e = &mut self.dpb[k];
		e.output = false;
		let p = Pending { slot: e.slot.clone(), pts: e.pts, keyframe: e.keyframe, corrupt: e.corrupt };
		out.push(self.export(p)?);
		let e = &self.dpb[k];
		if !e.short_ref && !e.long_ref {
			self.dpb.remove(k);
		}
		Ok(true)
	}

	fn finish_picture(&mut self, out: &mut Vec<GpuFrame>) -> Result<()> {
		let Some(pic) = self.current.take() else { return Ok(()) };
		let Some((_, first)) = pic.slices.first() else { return Ok(()) };
		if !first.first_slice_in_pic {
			return Ok(());
		}
		let t = pic.nal_type;
		let Some(pps) = self.pps[first.pps_id].clone() else { return Ok(()) };
		let Some(sps) = self.sps[pps.sps_id].clone() else { return Ok(()) };
		let tiles = self.tiles[first.pps_id].clone().unwrap_or_default();
		if self.need_key && !is_irap(t) {
			return Ok(()); // no references yet
		}
		// RASL pictures of an IRAP that starts the sequence are skipped.
		let rasl = t == nal::RASL_N || t == nal::RASL_R;
		if is_irap(t) {
			self.no_rasl_output =
				is_idr(t) || (nal::BLA_W_LP..=nal::BLA_N_LP).contains(&t) || self.first_picture;
		}
		if rasl && self.no_rasl_output {
			return Ok(());
		}
		self.configure(&sps, out)?;
		// Before any state changes, so a full pool can be retried with the
		// same packet once the application releases frames.
		if self.pool.in_use() >= self.pool.len() {
			return Err(Message::Codec(
				"hardware surface pool exhausted (the application holds too many frames)",
			));
		}

		// POC (8.3.1).
		let max_lsb = 1i32 << sps.log2_max_poc_lsb;
		let lsb = first.poc_lsb as i32;
		let msb = if is_irap(t) && self.no_rasl_output {
			0
		} else {
			let prev_lsb = self.prev_tid0_poc & (max_lsb - 1);
			let prev_msb = self.prev_tid0_poc - prev_lsb;
			if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
				prev_msb + max_lsb
			} else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
				prev_msb - max_lsb
			} else {
				prev_msb
			}
		};
		let poc = msb + lsb;
		let rasl_radl = (6..=9).contains(&t);
		if pic.tid == 0 && !rasl_radl && !slice::is_sub_layer_non_ref(t) {
			self.prev_tid0_poc = poc;
		}
		self.first_picture = false;

		// Reference picture set (8.3.2).
		if is_irap(t) && self.no_rasl_output {
			for e in &mut self.dpb {
				e.short_ref = false;
				e.long_ref = false;
			}
			if first.no_output_of_prior_pics && t != nal::CRA_NUT {
				self.dpb.retain(|e| !e.output);
			} else {
				while self.bump(out)? {}
			}
			self.dpb.retain(|e| e.output || e.short_ref || e.long_ref);
		}
		let mut keep = vec![(false, false); self.dpb.len()];
		let find = |dpb: &[Entry], p: i32, mask: i32| dpb.iter().position(|e| (e.poc & mask) == p);
		// Indices into `dpb`, or the POC of a missing reference.
		let mut st_before: Vec<std::result::Result<usize, i32>> = Vec::new();
		let mut st_after = Vec::new();
		let mut lt_curr = Vec::new();
		if let Some(st) = &first.short_term_rps {
			for i in 0..st.num_delta_pocs {
				let p = poc + st.delta_poc[i];
				let found = find(&self.dpb, p, !0);
				if let Some(k) = found {
					keep[k].0 = true;
				}
				if st.used[i] {
					let r = found.ok_or(p);
					if i < st.num_negative { st_before.push(r) } else { st_after.push(r) }
				}
			}
		}
		let lt = &first.long_term;
		for i in 0..lt.count {
			let (p, mask) = if lt.has_msb[i] {
				(lt.poc_lsb[i] + poc - lt.msb_cycle[i] * max_lsb - lsb, !0)
			} else {
				(lt.poc_lsb[i], max_lsb - 1)
			};
			let found = find(&self.dpb, p, mask);
			if let Some(k) = found {
				keep[k].1 = true;
			}
			if lt.used[i] {
				lt_curr.push(found.ok_or(p));
			}
		}
		for (e, &(s, l)) in self.dpb.iter_mut().zip(&keep) {
			e.short_ref = s && !l;
			e.long_ref = l;
		}
		// Pictures dropped from the DPB here shift the indices: map the
		// survivors to their new positions.
		let mut new_index = vec![None; self.dpb.len()];
		let mut n = 0;
		for (i, e) in self.dpb.iter().enumerate() {
			if e.output || e.short_ref || e.long_ref {
				new_index[i] = Some(n);
				n += 1;
			}
		}
		self.dpb.retain(|e| e.output || e.short_ref || e.long_ref);

		// The references the hardware sees: the DPB's reference pictures,
		// then placeholders for missing ones.
		let mut refs: Vec<HevcRef> = Vec::new();
		let mut ref_of_dpb = vec![None; self.dpb.len()];
		for (k, e) in self.dpb.iter().enumerate() {
			if e.short_ref || e.long_ref {
				ref_of_dpb[k] = Some(refs.len());
				refs.push(HevcRef { slot: Some(e.slot.clone()), poc: e.poc, long_term: e.long_ref });
			}
		}
		let mut corrupt = std::mem::take(&mut self.pending_corrupt);
		let mut resolve = |r: std::result::Result<usize, i32>, long_term: bool| -> usize {
			match r.ok().and_then(|k| new_index[k]).and_then(|k| ref_of_dpb[k]) {
				Some(i) => i,
				None => {
					corrupt = true;
					let poc = r.err().unwrap_or_default();
					refs.push(HevcRef { slot: None, poc, long_term });
					refs.len() - 1
				}
			}
		};
		let st_before: Vec<usize> = st_before.into_iter().map(|r| resolve(r, false)).collect();
		let st_after: Vec<usize> = st_after.into_iter().map(|r| resolve(r, false)).collect();
		let lt_curr: Vec<usize> = lt_curr.into_iter().map(|r| resolve(r, true)).collect();
		if refs.len() > 15 || st_before.len() > 8 || st_after.len() > 8 || lt_curr.len() > 8 {
			self.pending_corrupt = true;
			self.need_key = true;
			return Ok(());
		}
		corrupt |= refs.iter().any(|r| r.slot.is_none());

		// Reference lists per slice segment (8.3.4).
		let mut slices = Vec::with_capacity(pic.slices.len());
		let mut lists: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
		for (nal_unit, h) in &pic.slices {
			if !h.dependent {
				lists = match ref_lists(h, &st_before, &st_after, &lt_curr) {
					Some(l) => l,
					None => {
						corrupt = true;
						[Vec::new(), Vec::new()]
					}
				};
			}
			let (data_offset, emu) = escaped_offset(nal_unit, h.data_offset);
			slices.push(HevcSlice {
				nal: nal_unit,
				header: h,
				data_offset: data_offset as u32,
				header_emulation_bytes: emu as u32,
				ref_lists: lists.clone(),
			});
		}
		#[cfg(test)]
		for s in slices.iter().filter(|s| !s.header.dependent) {
			trace::record(poc, &s.ref_lists, &refs);
		}

		// C.5.2.2: bumping before the current picture is decoded (it takes
		// a DPB entry but is not waiting for output yet).
		let max_dec = sps.max_dec_pic_buffering.max(1) as usize;
		loop {
			let waiting = self.dpb.iter().filter(|e| e.output).count();
			let full = self.dpb.len() + 1 > max_dec;
			if (waiting > sps.max_num_reorder as usize || (full && waiting > 0)) && self.bump(out)? {
				continue;
			}
			break;
		}
		let target = self.pool.acquire().ok_or(Message::Codec(
			"hardware surface pool exhausted (the application holds too many frames)",
		))?;
		let reference =
			!(slice::is_sub_layer_non_ref(t) && u32::from(pic.tid) + 1 >= sps.max_sub_layers);
		let scaling = pps.scaling_list.as_ref().or(sps.scaling_list.as_ref());
		let picture = HevcPicture {
			sps: &sps,
			pps: &pps,
			tile_columns: &tiles.0,
			tile_rows: &tiles.1,
			scaling,
			target: &target,
			poc,
			nal_type: t,
			reference,
			refs: &refs,
			st_curr_before: &st_before,
			st_curr_after: &st_after,
			lt_curr: &lt_curr,
			slices: &slices,
		};
		let decoded = self.accel.decode_hevc(&picture);
		drop(slices);
		if let Err(e) = decoded {
			self.pending_corrupt = true;
			self.need_key = true;
			return Err(e);
		}
		self.need_key = false;

		// The current picture enters the DPB as a short-term reference;
		// C.5.2.3 output.
		self.dpb.push(Entry {
			slot: target,
			poc,
			short_ref: true,
			long_ref: false,
			output: first.pic_output,
			pts: pic.pts,
			keyframe: if is_irap(t) { Keyframe::Key } else { Keyframe::NonKey },
			corrupt,
		});
		while self.dpb.iter().filter(|e| e.output).count() > sps.max_num_reorder as usize
			&& self.bump(out)?
		{}
		Ok(())
	}
}

/// RefPicList0/1 of an independent slice segment (8.3.4), as indices into
/// the picture's references. `None` when the lists can't be built.
fn ref_lists(
	h: &SliceHeader,
	before: &[usize],
	after: &[usize],
	lt: &[usize],
) -> Option<[Vec<usize>; 2]> {
	let mut lists = [Vec::new(), Vec::new()];
	if h.slice_type == SliceType::I {
		return Some(lists);
	}
	let total = before.len() + after.len() + lt.len();
	if total == 0 {
		return None;
	}
	let n_lists = if h.slice_type == SliceType::B { 2 } else { 1 };
	for (l, list) in lists.iter_mut().enumerate().take(n_lists) {
		let order: [&[usize]; 3] = if l == 0 { [before, after, lt] } else { [after, before, lt] };
		let n = h.num_ref_idx[l] as usize;
		let len = n.max(total);
		let mut temp = Vec::with_capacity(len);
		while temp.len() < len {
			for &i in order.iter().flat_map(|v| v.iter()) {
				if temp.len() < len {
					temp.push(i);
				}
			}
		}
		for i in 0..n {
			let idx = match &h.list_entry[l] {
				Some(e) => e[i] as usize,
				None => i,
			};
			list.push(*temp.get(idx)?);
		}
	}
	Some(lists)
}

impl<A: HevcAccel> HwDecoder for HevcAccelDecoder<A> {
	fn backend(&self) -> HwBackend {
		self.accel.backend()
	}

	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		let nals = bitstream::split_nals(&packet.data, self.config.packetization);
		for unit in nals {
			self.nal(unit, packet.pts, &mut out)?;
		}
		// Demuxers give whole access units: the picture is complete.
		self.finish_picture(&mut out)?;
		Ok(out)
	}

	fn flush(&mut self) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		self.finish_picture(&mut out)?;
		while self.bump(&mut out)? {}
		self.dpb.clear();
		Ok(out)
	}

	fn reset(&mut self) -> Result<()> {
		self.current = None;
		self.dpb.clear();
		self.prev_tid0_poc = 0;
		self.first_picture = true;
		self.need_key = true;
		self.pending_corrupt = false;
		Ok(())
	}
}

/// Test hook: the reference lists of every slice the front end sends, as
/// (current POC, [(POC, long-term)] per list), to compare with the
/// software decoder's.
#[cfg(test)]
pub(crate) mod trace {
	use std::cell::RefCell;

	use super::HevcRef;

	pub type Lists = [Vec<(i32, bool)>; 2];

	thread_local! {
		static LOG: RefCell<Vec<(i32, Lists)>> = const { RefCell::new(Vec::new()) };
	}

	pub fn record(poc: i32, lists: &[Vec<usize>; 2], refs: &[HevcRef]) {
		let conv = |l: &Vec<usize>| l.iter().map(|&i| (refs[i].poc, refs[i].long_term)).collect();
		LOG.with(|log| log.borrow_mut().push((poc, [conv(&lists[0]), conv(&lists[1])])));
	}

	pub fn take() -> Vec<(i32, Lists)> {
		LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
	}
}
