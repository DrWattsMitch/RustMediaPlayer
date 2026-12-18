//! Frame-level AV1 front end for hardware decoders (FFmpeg's `av1dec.c`
//! driving an `AVHWAccel`).
//!
//! VAAPI, D3D11VA and Vulkan Video decode AV1 tiles; the host parses the
//! OBUs, sequence and frame headers ([`crate::codecs::av1_headers`]),
//! keeps the eight reference slots, and hands each frame to an
//! [`Av1Accel`] as one [`Av1Picture`] with the tiles' positions in the
//! temporal unit.
//!
//! Frames with `show_frame` are output as soon as they are decoded,
//! `show_existing_frame` outputs a slot's surface again, and hidden frames
//! only refresh slots. Film grain is synthesized by the hardware: when the
//! backend wants it in a surface of its own
//! ([`AccelSession::separate_film_grain_output`], VA), the front end gives
//! each grained frame a second surface and outputs that one, keeping the
//! grain-free surface as the reference.
//!
//! Scope: Main (4:2:0, 8/10-bit) and High (4:4:4) as far as the device
//! allows, frame size changes within the sequence's maximum size
//! (surfaces are allocated at that size), superres, intra block copy.
//! Large-scale tile (tile list OBUs) and scalability (operating points
//! other than 0) are not supported.

use super::accel::{AccelSequence, AccelSession};
use super::slots::{Slot, SlotPool};
use super::{ChromaFormat, GpuFrame, HwBackend, HwCodec, HwDecoder, HwStreamConfig};
use crate::codecs::av1_headers::{
	Av1Parser, FrameHeader, FrameType, NUM_REF_FRAMES, RefSlot, SequenceHeader, TileData,
};
use crate::core::{Keyframe, Packet, Time};
use crate::message::{Message, Result};

/// The surfaces of a reference slot.
#[derive(Debug, Clone)]
pub struct Av1Ref {
	/// The reconstructed frame (grain-free).
	pub slot: Slot,
	/// What is displayed: the film-grain surface, or `slot`.
	pub display: Slot,
	pub width: u32,
	pub height: u32,
	corrupt: bool,
}

/// One AV1 frame for the hardware.
#[derive(Debug)]
pub struct Av1Picture<'a> {
	pub seq: &'a SequenceHeader,
	pub header: &'a FrameHeader,
	/// The slots' surfaces before this frame refreshes them.
	pub refs: &'a [Option<Av1Ref>; NUM_REF_FRAMES],
	/// What the parser knows about each slot (sizes, order hints, frame
	/// types, saved global motion) before this frame refreshes them.
	pub ref_info: &'a [RefSlot; NUM_REF_FRAMES],
	/// The surface to reconstruct into.
	pub target: &'a Slot,
	/// Where the hardware writes the frame with film grain applied, when
	/// the backend asked for separate outputs and the frame has grain.
	pub film_grain_target: Option<&'a Slot>,
	/// The temporal unit; tiles are byte ranges of it.
	pub data: &'a [u8],
	pub tiles: &'a [TileData],
}

impl Av1Picture<'_> {
	/// Superblock size as log2 of mode-info units (4 for 64x64, 5 for
	/// 128x128).
	pub fn sb_shift(&self) -> u32 {
		if self.seq.use_128x128_superblock { 5 } else { 4 }
	}
}

/// What [`Av1AccelDecoder`] needs from a platform API.
pub trait Av1Accel: AccelSession {
	/// Submits one frame for decoding into `picture.target`.
	fn decode_av1(&mut self, picture: &Av1Picture<'_>) -> Result<()>;
}

/// The sequence a sequence header needs.
pub fn sequence_of(seq: &SequenceHeader, surfaces: usize) -> AccelSequence {
	let c = seq.color;
	AccelSequence {
		codec: HwCodec::Av1,
		profile: u32::from(seq.profile),
		bit_depth: c.bit_depth,
		chroma: match (c.mono_chrome, c.subsampling_x, c.subsampling_y) {
			(true, _, _) => ChromaFormat::Mono,
			(false, true, true) => ChromaFormat::Yuv420,
			(false, true, false) => ChromaFormat::Yuv422,
			_ => ChromaFormat::Yuv444,
		},
		coded_width: seq.max_frame_width,
		coded_height: seq.max_frame_height,
		crop: [0, 0, seq.max_frame_width, seq.max_frame_height],
		surfaces,
	}
}

/// Refuses what the front end does not drive (the device checks the
/// rest): 12-bit and 4:2:2, which no hardware decodes.
pub fn probe_sequence(seq: &SequenceHeader) -> Result<()> {
	let c = seq.color;
	if c.bit_depth > 10 || (c.subsampling_x && !c.subsampling_y) {
		return Err(Message::Unsupported(format!(
			"av1 profile {} at {} bits is not hardware accelerated",
			seq.profile, c.bit_depth
		)));
	}
	Ok(())
}

/// Checks a stream's configuration: the `av1C` profile and depth.
pub fn probe_config(config: &HwStreamConfig) -> Result<()> {
	let mut parser = Av1Parser::new();
	parser.prime(&config.extradata);
	match &parser.seq {
		Some(seq) => probe_sequence(seq),
		None if config.bit_depth > 10 => {
			Err(Message::Unsupported("12-bit av1 is not hardware accelerated".into()))
		}
		None => Ok(()),
	}
}

/// An [`HwDecoder`] for AV1 over any [`Av1Accel`].
pub struct Av1AccelDecoder<A: Av1Accel> {
	accel: A,
	config: HwStreamConfig,
	parser: Av1Parser,
	refs: [Option<Av1Ref>; NUM_REF_FRAMES],
	seq: Option<AccelSequence>,
	pool: SlotPool,
	need_key: bool,
	pending_corrupt: bool,
}

impl<A: Av1Accel> Av1AccelDecoder<A> {
	pub fn new(accel: A, config: &HwStreamConfig) -> Result<Self> {
		probe_config(config)?;
		let mut parser = Av1Parser::new();
		parser.prime(&config.extradata);
		Ok(Self {
			accel,
			config: config.clone(),
			parser,
			refs: Default::default(),
			seq: None,
			pool: SlotPool::new(0),
			need_key: true,
			pending_corrupt: false,
		})
	}

	pub fn accel(&self) -> &A {
		&self.accel
	}

	/// Surfaces in the current pool and how many are held.
	pub fn surface_usage(&self) -> (usize, usize) {
		(self.pool.len(), self.pool.in_use())
	}

	fn configure(&mut self, seq: &SequenceHeader) -> Result<()> {
		let grain = seq.film_grain_params_present && self.accel.separate_film_grain_output();
		let per_frame = if grain { 2 } else { 1 };
		let surfaces = per_frame * (NUM_REF_FRAMES + 1) + self.config.extra_surfaces;
		let wanted = sequence_of(seq, surfaces);
		if self.seq.as_ref() == Some(&wanted) {
			return Ok(());
		}
		probe_sequence(seq)?;
		self.accel.probe(&wanted)?;
		self.accel.configure(&wanted)?;
		self.pool = SlotPool::new(surfaces);
		self.refs = Default::default();
		self.seq = Some(wanted);
		Ok(())
	}

	fn acquire(&mut self) -> Result<Slot> {
		self.pool.acquire().ok_or(Message::Codec(
			"hardware surface pool exhausted (the application holds too many frames)",
		))
	}

	fn export(&mut self, r: &Av1Ref, pts: Option<Time>, key: Keyframe) -> Result<GpuFrame> {
		let texture = self.accel.export(&r.display, [0, 0, r.width, r.height])?;
		let mut frame =
			GpuFrame::new(texture, r.width, r.height, self.accel.surface_format(), pts, key);
		frame.corrupt = r.corrupt;
		Ok(frame)
	}

	fn temporal_unit(
		&mut self,
		data: &[u8],
		pts: Option<Time>,
		out: &mut Vec<GpuFrame>,
	) -> Result<()> {
		let frames = match self.parser.parse(data) {
			Ok(f) => f,
			Err(e) if e.0.contains("not supported") => return Err(Message::Unsupported(e.0.into())),
			Err(_) => {
				if !self.need_key {
					self.pending_corrupt = true;
				}
				return Ok(());
			}
		};
		for frame in frames {
			let h = &frame.header;
			if h.show_existing_frame {
				if self.need_key {
					continue;
				}
				let idx = usize::from(h.frame_to_show_map_idx);
				let Some(r) = self.refs[idx].clone() else {
					self.pending_corrupt = true;
					continue;
				};
				let key = h.frame_type == FrameType::Key;
				if key {
					// A shown key frame refreshes every slot (§7.21).
					for s in self.refs.iter_mut() {
						*s = Some(r.clone());
					}
				}
				let key = if key { Keyframe::Key } else { Keyframe::NonKey };
				out.push(self.export(&r, pts, key)?);
				continue;
			}
			if self.need_key && h.frame_type != FrameType::Key {
				continue;
			}
			let seq =
				self.parser.seq.clone().ok_or(Message::Codec("av1 frame without a sequence header"))?;
			self.configure(&seq)?;
			let mut corrupt = std::mem::take(&mut self.pending_corrupt);
			if !h.intra() {
				for &i in &h.ref_frame_idx {
					match &self.refs[usize::from(i)] {
						Some(r) => corrupt |= r.corrupt,
						None => {
							// A slot the parser has but the decoder lost.
							corrupt = true;
						}
					}
				}
				if h.ref_frame_idx.iter().any(|&i| self.refs[usize::from(i)].is_none()) {
					self.pending_corrupt = true;
					continue;
				}
			}
			let target = self.acquire()?;
			let grain = h.film_grain.apply_grain && self.accel.separate_film_grain_output();
			let grain_target = if grain { Some(self.acquire()?) } else { None };
			let picture = Av1Picture {
				seq: &seq,
				header: h,
				refs: &self.refs,
				ref_info: &frame.refs,
				target: &target,
				film_grain_target: grain_target.as_ref(),
				data,
				tiles: &frame.tiles,
			};
			if let Err(e) = self.accel.decode_av1(&picture) {
				self.pending_corrupt = true;
				return Err(e);
			}
			self.need_key = false;
			let r = Av1Ref {
				display: grain_target.unwrap_or_else(|| target.clone()),
				slot: target,
				width: h.upscaled_width,
				height: h.frame_height,
				corrupt,
			};
			for i in 0..NUM_REF_FRAMES {
				if h.refresh_frame_flags >> i & 1 == 1 {
					self.refs[i] = Some(r.clone());
				}
			}
			if h.show_frame {
				let key = if h.frame_type == FrameType::Key { Keyframe::Key } else { Keyframe::NonKey };
				out.push(self.export(&r, pts, key)?);
			}
		}
		Ok(())
	}
}

impl<A: Av1Accel> HwDecoder for Av1AccelDecoder<A> {
	fn backend(&self) -> HwBackend {
		self.accel.backend()
	}

	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		self.temporal_unit(&packet.data, packet.pts, &mut out)?;
		Ok(out)
	}

	fn flush(&mut self) -> Result<Vec<GpuFrame>> {
		Ok(Vec::new())
	}

	fn reset(&mut self) -> Result<()> {
		self.parser.reset();
		self.refs = Default::default();
		self.need_key = true;
		self.pending_corrupt = false;
		Ok(())
	}
}
