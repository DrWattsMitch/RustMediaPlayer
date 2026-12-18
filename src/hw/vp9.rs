//! Frame-level VP9 front end for hardware decoders (FFmpeg's `vp9.c`
//! driving an `AVHWAccel`).
//!
//! VAAPI and D3D11VA parse VP9's compressed header and tiles themselves,
//! and keep the probability contexts. The host parses the uncompressed
//! header ([`crate::codecs::vp9::header`]), keeps the state that persists
//! between frames (segmentation, loop filter deltas, the eight reference
//! slots), derives the per-segment quantizers and loop filter levels that
//! VA wants, and hands each frame to a [`Vp9Accel`] as one [`Vp9Picture`].
//!
//! Hidden frames (alt-refs) are decoded and not output;
//! `show_existing_frame` outputs a slot's surface again. Superframes are
//! split here.
//!
//! Scope: profiles 0 and 2 (4:2:0, 8 or 10 bits). Profile 1/3 (4:2:2,
//! 4:4:0, 4:4:4), 12 bits and inter frames whose size differs from the
//! sequence's (reference scaling) are refused or dropped until the next key
//! frame; the caller can fall back to software.

use super::accel::{AccelSequence, AccelSession};
use super::slots::{Slot, SlotPool};
use super::{ChromaFormat, GpuFrame, HwBackend, HwCodec, HwDecoder, HwStreamConfig};
use crate::codecs::vp9::header::{
	self, ColorConfig, FrameHeader, Persistent, RefInfo, SEG_ALT_LF, SEG_ALT_Q, SEG_REF_FRAME,
	SEG_SKIP, Segmentation,
};
use crate::codecs::vp9::tables::{AC_QLOOKUP, DC_QLOOKUP};
use crate::core::{Keyframe, Packet, Time};
use crate::message::{Message, Result};

/// A frame held in one of the eight reference slots.
#[derive(Debug, Clone)]
pub struct Vp9Ref {
	pub slot: Slot,
	pub width: u32,
	pub height: u32,
}

/// Per-segment values derived from the frame header
/// (`setup_segmentation_dequant`, `vp9_loop_filter_frame_init`), as VA's
/// `VASegmentParameterVP9` takes them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Vp9Segment {
	/// `filter_level[ref][mode]`: ref 0 intra, 1 last, 2 golden, 3 altref;
	/// mode 0 for ZEROMV, 1 for the others.
	pub filter_level: [[u8; 2]; 4],
	pub luma_dc_quant: i16,
	pub luma_ac_quant: i16,
	pub chroma_dc_quant: i16,
	pub chroma_ac_quant: i16,
	pub reference_enabled: bool,
	pub reference: u8,
	pub skip: bool,
}

/// One VP9 frame for the hardware.
#[derive(Debug)]
pub struct Vp9Picture<'a> {
	pub header: &'a FrameHeader,
	/// Segmentation after this frame's header.
	pub seg: &'a Segmentation,
	pub ref_deltas: [i8; 4],
	pub mode_deltas: [i8; 2],
	pub segments: [Vp9Segment; 8],
	/// The previous frame's motion vectors may be used
	/// (`use_prev_frame_mvs`).
	pub use_prev_frame_mvs: bool,
	/// The eight reference slots before this frame refreshes them.
	pub ref_map: &'a [Option<Vp9Ref>; 8],
	pub target: &'a Slot,
	/// The whole frame: uncompressed header, compressed header, tiles.
	pub data: &'a [u8],
}

impl Vp9Picture<'_> {
	/// Size of the compressed header (VA's `first_partition_size`).
	pub fn compressed_header_size(&self) -> usize {
		self.header.compressed_size
	}

	/// Bytes of uncompressed header (VA's `frame_header_length_in_bytes`).
	pub fn uncompressed_header_size(&self) -> usize {
		self.header.header_size
	}
}

/// What [`Vp9AccelDecoder`] needs from a platform API.
pub trait Vp9Accel: AccelSession {
	/// Submits one frame for decoding into `picture.target`.
	fn decode_vp9(&mut self, picture: &Vp9Picture<'_>) -> Result<()>;
}

/// The sequence a VP9 frame needs.
pub fn sequence_of(h: &FrameHeader, surfaces: usize) -> AccelSequence {
	let c = h.color;
	AccelSequence {
		codec: HwCodec::Vp9,
		profile: u32::from(h.profile),
		bit_depth: c.bit_depth,
		chroma: match (c.ss_x, c.ss_y) {
			(true, true) => ChromaFormat::Yuv420,
			(true, false) => ChromaFormat::Yuv422,
			_ => ChromaFormat::Yuv444,
		},
		coded_width: h.width.next_multiple_of(8),
		coded_height: h.height.next_multiple_of(8),
		crop: [0, 0, h.width, h.height],
		surfaces,
	}
}

/// Refuses what the hardware path does not take: anything but 4:2:0 at 8
/// or 10 bits.
pub fn probe_header(h: &FrameHeader) -> Result<()> {
	let c = h.color;
	if !(c.ss_x && c.ss_y) || c.bit_depth > 10 {
		return Err(Message::Unsupported(format!(
			"vp9 profile {} ({}-bit{}) is not hardware accelerated (4:2:0 8/10-bit only)",
			h.profile,
			c.bit_depth,
			if c.ss_x && c.ss_y { "" } else { ", not 4:2:0" }
		)));
	}
	Ok(())
}

/// Checks a stream's configuration: the profile, when the container says.
pub fn probe_config(config: &HwStreamConfig) -> Result<()> {
	match config.profile {
		Some(1 | 3) => Err(Message::Unsupported(format!(
			"vp9 profile {} (4:2:2 / 4:4:4) is not hardware accelerated",
			config.profile.unwrap_or(0)
		))),
		_ if config.bit_depth > 10 || config.chroma != ChromaFormat::Yuv420 => {
			Err(Message::Unsupported("vp9 is hardware accelerated at 4:2:0, 8 or 10 bits only".into()))
		}
		_ => Ok(()),
	}
}

/// Per-segment quantizers and loop filter levels (the software decoder's
/// `setup_segment_tables`, libvpx's `setup_segmentation_dequant` and
/// `vp9_loop_filter_frame_init`).
pub fn segment_values(
	h: &FrameHeader,
	seg: &Segmentation,
	persistent: &Persistent,
) -> [Vp9Segment; 8] {
	let q = |base: i32, delta: i8, table: &[i16; 256]| {
		table[(base + i32::from(delta)).clamp(0, 255) as usize]
	};
	let depth = usize::from(h.color.bit_depth.saturating_sub(8) / 2).min(2);
	let (dc, ac) = (&DC_QLOOKUP[depth], &AC_QLOOKUP[depth]);
	let scale = 1i32 << (h.filter_level >> 5);
	std::array::from_fn(|s| {
		let s8 = s as u8;
		let mut qindex = i32::from(h.base_q);
		if seg.active(s8, SEG_ALT_Q) {
			let d = i32::from(seg.data(s8, SEG_ALT_Q));
			qindex = (if seg.abs_delta { d } else { qindex + d }).clamp(0, 255);
		}
		let mut lvl = i32::from(h.filter_level);
		if seg.active(s8, SEG_ALT_LF) {
			let d = i32::from(seg.data(s8, SEG_ALT_LF));
			lvl = (if seg.abs_delta { d } else { lvl + d }).clamp(0, 63);
		}
		let mut filter_level = [[lvl as u8; 2]; 4];
		if h.lf_delta_enabled {
			let rd = persistent.ref_deltas.map(i32::from);
			let md = persistent.mode_deltas.map(i32::from);
			filter_level[0] = [(lvl + rd[0] * scale).clamp(0, 63) as u8; 2];
			for (rf, row) in filter_level.iter_mut().enumerate().skip(1) {
				for (m, v) in row.iter_mut().enumerate() {
					*v = (lvl + rd[rf] * scale + md[m] * scale).clamp(0, 63) as u8;
				}
			}
		}
		Vp9Segment {
			filter_level,
			luma_dc_quant: q(qindex, h.y_dc_delta, dc),
			luma_ac_quant: q(qindex, 0, ac),
			chroma_dc_quant: q(qindex, h.uv_dc_delta, dc),
			chroma_ac_quant: q(qindex, h.uv_ac_delta, ac),
			reference_enabled: seg.active(s8, SEG_REF_FRAME),
			reference: seg.data(s8, SEG_REF_FRAME).clamp(0, 3) as u8,
			skip: seg.active(s8, SEG_SKIP),
		}
	})
}

struct Slots<'a>(&'a [Option<Vp9Ref>; 8]);

impl RefInfo for Slots<'_> {
	fn ref_size(&self, slot: usize) -> Option<(u32, u32)> {
		self.0.get(slot)?.as_ref().map(|r| (r.width, r.height))
	}
}

/// An [`HwDecoder`] for VP9 over any [`Vp9Accel`].
pub struct Vp9AccelDecoder<A: Vp9Accel> {
	accel: A,
	config: HwStreamConfig,
	persistent: Persistent,
	color: ColorConfig,
	refs: [Option<Vp9Ref>; 8],
	seq: Option<AccelSequence>,
	pool: SlotPool,
	need_key: bool,
	pending_corrupt: bool,
	/// Corrupt flag of the frame in each slot (for `show_existing_frame`).
	corrupt: [bool; 8],
	last_size: (u32, u32),
	last_show_frame: bool,
	last_key_frame: bool,
	intra_only: bool,
	last_intra_only: bool,
}

impl<A: Vp9Accel> Vp9AccelDecoder<A> {
	pub fn new(accel: A, config: &HwStreamConfig) -> Result<Self> {
		probe_config(config)?;
		Ok(Self {
			accel,
			config: config.clone(),
			persistent: Persistent::default(),
			color: ColorConfig::default(),
			refs: Default::default(),
			seq: None,
			pool: SlotPool::new(0),
			need_key: true,
			pending_corrupt: false,
			corrupt: [false; 8],
			last_size: (0, 0),
			last_show_frame: false,
			last_key_frame: false,
			intra_only: false,
			last_intra_only: false,
		})
	}

	pub fn accel(&self) -> &A {
		&self.accel
	}

	/// Surfaces in the current pool and how many are held.
	pub fn surface_usage(&self) -> (usize, usize) {
		(self.pool.len(), self.pool.in_use())
	}

	fn frame(&mut self, data: &[u8], pts: Option<Time>, out: &mut Vec<GpuFrame>) -> Result<()> {
		let mut persistent = self.persistent.clone();
		let h = match header::parse_uncompressed(data, &mut persistent, &Slots(&self.refs), self.color)
		{
			Ok(h) => h,
			Err(_) => {
				self.damage();
				return Ok(());
			}
		};
		if let Some(slot) = h.show_existing {
			if self.need_key {
				return Ok(());
			}
			match self.refs[slot].clone() {
				Some(r) => {
					let corrupt = self.corrupt[slot];
					out.push(self.export(&r, pts, Keyframe::NonKey, corrupt)?);
				}
				None => self.pending_corrupt = true,
			}
			return Ok(());
		}
		if self.need_key && !h.key_frame && !h.intra_only {
			return Ok(());
		}
		let surfaces = 8 + 1 + self.config.extra_surfaces;
		let seq = sequence_of(&h, surfaces);
		if self.seq.as_ref() != Some(&seq) {
			if !h.key_frame && !h.intra_only {
				// Reference scaling (an inter frame of another size) needs
				// surfaces of several sizes: not done.
				self.damage();
				return Ok(());
			}
			probe_header(&h)?;
			self.accel.probe(&seq)?;
			self.accel.configure(&seq)?;
			self.pool = SlotPool::new(surfaces);
			self.refs = Default::default();
			self.seq = Some(seq);
		}
		if !h.intra_only_frame() {
			let usable = h.ref_slot.iter().all(|&s| self.refs[s].is_some());
			if !usable {
				self.damage();
				return Ok(());
			}
		}
		let target = self.pool.acquire().ok_or(Message::Codec(
			"hardware surface pool exhausted (the application holds too many frames)",
		))?;
		self.persistent = persistent;
		if h.intra_only_frame() {
			self.color = h.color;
		}
		let use_prev_frame_mvs = !h.error_resilient
			&& (h.width, h.height) == self.last_size
			&& !self.last_intra_only
			&& self.last_show_frame
			&& !self.last_key_frame;
		let segments = segment_values(&h, &self.persistent.seg, &self.persistent);
		let picture = Vp9Picture {
			header: &h,
			seg: &self.persistent.seg,
			ref_deltas: self.persistent.ref_deltas,
			mode_deltas: self.persistent.mode_deltas,
			segments,
			use_prev_frame_mvs,
			ref_map: &self.refs,
			target: &target,
			data,
		};
		if let Err(e) = self.accel.decode_vp9(&picture) {
			self.damage();
			return Err(e);
		}
		let corrupt = std::mem::take(&mut self.pending_corrupt)
			|| (!h.intra_only_frame() && h.ref_slot.iter().any(|&s| self.corrupt[s]));
		self.need_key = false;
		for i in 0..8 {
			if h.refresh >> i & 1 == 1 {
				self.refs[i] = Some(Vp9Ref { slot: target.clone(), width: h.width, height: h.height });
				self.corrupt[i] = corrupt;
			}
		}
		self.last_show_frame = h.show_frame;
		self.last_size = (h.width, h.height);
		self.last_key_frame = h.key_frame;
		if !h.key_frame {
			self.intra_only = h.intra_only;
		}
		self.last_intra_only = self.intra_only;
		if h.show_frame {
			let key = if h.key_frame { Keyframe::Key } else { Keyframe::NonKey };
			let r = Vp9Ref { slot: target, width: h.width, height: h.height };
			out.push(self.export(&r, pts, key, corrupt)?);
		}
		Ok(())
	}

	/// A frame that could not be used: later frames that predict from it
	/// are corrupt; without a reference yet, wait for a key frame.
	fn damage(&mut self) {
		self.pending_corrupt = true;
		if self.need_key {
			self.pending_corrupt = false;
		}
	}

	fn export(
		&mut self,
		r: &Vp9Ref,
		pts: Option<Time>,
		key: Keyframe,
		corrupt: bool,
	) -> Result<GpuFrame> {
		let texture = self.accel.export(&r.slot, [0, 0, r.width, r.height])?;
		let mut frame =
			GpuFrame::new(texture, r.width, r.height, self.accel.surface_format(), pts, key);
		frame.corrupt = corrupt;
		Ok(frame)
	}
}

impl<A: Vp9Accel> HwDecoder for Vp9AccelDecoder<A> {
	fn backend(&self) -> HwBackend {
		self.accel.backend()
	}

	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		for frame in header::split_superframe(&packet.data) {
			self.frame(frame, packet.pts, &mut out)?;
		}
		Ok(out)
	}

	fn flush(&mut self) -> Result<Vec<GpuFrame>> {
		Ok(Vec::new())
	}

	fn reset(&mut self) -> Result<()> {
		self.refs = Default::default();
		self.persistent = Persistent::default();
		self.need_key = true;
		self.pending_corrupt = false;
		self.last_size = (0, 0);
		self.last_show_frame = false;
		self.last_key_frame = false;
		Ok(())
	}
}
