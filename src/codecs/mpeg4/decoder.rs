//! Picture-level MPEG-4 Part 2 decoding (FFmpeg `ff_h263_decode_frame`
//! with `ff_mpeg4_decode_picture_header`): start codes and headers, VOP
//! timing (which B pictures' direct mode depends on), encoder detection
//! and its bug workarounds, references, display order, and DivX/Xvid
//! "packed" B-frames.
//!
//! * I, P and S VOPs are references. Unless the stream is `low_delay`,
//!   each is shown when the next reference is decoded (or at flush); B
//!   VOPs are shown when decoded (FFmpeg's one-picture delay).
//! * Packed bitstreams (AVI files from DivX 5 and Xvid) store a P VOP and
//!   the following B VOP in one packet and a placeholder N-VOP in the
//!   next; the B VOP is kept and decoded in place of the placeholder, as
//!   FFmpeg does.
//! * Timestamps: packets in AVI carry decode-order times, so each shown
//!   frame takes the smallest timestamp of the decoded pictures not yet
//!   shown. With presentation timestamps (MP4, Matroska) this gives each
//!   picture its own.
//! * N-VOPs (not coded) output nothing, as in FFmpeg.

use std::borrow::Cow;
use std::sync::Arc;

use super::gmc;
use super::header::{self, EncoderId, SpriteUsage, Vol};
use super::idct::Idct;
use super::picture::{Bugs, Frame, MbLayer, MotionInfo, RefPicture, VopParams, VopType};
use crate::codecs::bitstream::BitReader;
use crate::codecs::resilience::{ErrorPolicy, default_error_policy};
use crate::core::{
	self, CodecPrivate, CodecState, DecodeOut, FrameBuffer, Keyframe, Packet, Parameters, PlaneRef,
	State, Time, VideoFrame, VideoState, video,
};
use crate::message::{Message, Result};

/// Largest packet FFmpeg treats as an N-VOP placeholder.
const MAX_NVOP_SIZE: usize = 19;
/// Largest picture accepted (FFmpeg's limit for H.263-family codecs is
/// similar; 8192×8192 also caps per-picture allocations).
const MAX_DIM: u32 = 8192;

/// A decoded picture, shared between the output and the reference list.
#[derive(Debug)]
pub struct DecodedPicture {
	pub picture: RefPicture,
	pub width: u32,
	pub height: u32,
	pub kind: VopType,
	pub pts: Option<Time>,
	pub corrupt: bool,
}

impl DecodedPicture {
	/// The visible picture as a [`VideoFrame`] (no copy).
	pub fn to_frame(self: &Arc<Self>, pts: Option<Time>) -> VideoFrame {
		fn plane0(p: &DecodedPicture) -> &[u8] {
			&p.picture.frame.planes[0]
		}
		fn plane1(p: &DecodedPicture) -> &[u8] {
			&p.picture.frame.planes[1]
		}
		fn plane2(p: &DecodedPicture) -> &[u8] {
			&p.picture.frame.planes[2]
		}
		let project: [fn(&DecodedPicture) -> &[u8]; 3] = [plane0, plane1, plane2];
		let pixel = video::Pixel { depth: 8, format: video::PixelFormat::YUV420 };
		let dims = pixel.plane_dims(self.width, self.height).unwrap_or_default();
		let planes = (0..3).filter_map(|c| {
			let (row_bytes, rows) = *dims.get(c)?;
			PlaneRef::new(
				FrameBuffer::project(self.clone(), project[c]),
				0,
				self.picture.frame.stride[c],
				row_bytes,
				rows,
			)
		});
		let key = if self.kind == VopType::I { Keyframe::Key } else { Keyframe::NonKey };
		let mut frame = VideoFrame::from_planes(planes, self.width, self.height, pixel, key, pts);
		frame.corrupt = self.corrupt;
		frame
	}
}

/// Result of parsing headers up to a VOP.
enum Header {
	/// Headers only (extradata) or nothing to show.
	None,
	/// A VOP not coded (N-VOP), or one to drop.
	Skipped,
	Vop(Box<VopParams>),
}

/// MPEG-4 Part 2 decoder state (FFmpeg's `Mpeg4DecContext`).
#[derive(Debug, Clone)]
pub struct Mpeg4DecoderState {
	vol: Option<Vol>,
	enc: EncoderId,
	low_delay: bool,
	time_increment_bits: u32,
	picture_number: u64,
	time_base: i64,
	last_time_base: i64,
	time: i64,
	last_non_b_time: i64,
	pp_time: i64,
	t_frame: i64,
	/// `[older, newer]` references.
	refs: [Option<Arc<DecodedPicture>>; 2],
	newest_shown: bool,
	mb: MbLayer,
	/// The B VOP of a packed packet, decoded at the next packet.
	packed: Vec<u8>,
	spare: Option<Frame>,
	/// Timestamps of decoded pictures not yet shown, ascending.
	pending_pts: Vec<Time>,
	policy: ErrorPolicy,
	/// Pictures dropped (B without references, damaged headers).
	pub skipped_pictures: u64,
	/// Macroblocks concealed after damage.
	pub concealed_macroblocks: u64,
}

impl Default for Mpeg4DecoderState {
	fn default() -> Self {
		Self::new()
	}
}

impl Mpeg4DecoderState {
	pub fn new() -> Self {
		Self {
			vol: None,
			enc: EncoderId::default(),
			low_delay: false,
			time_increment_bits: 0,
			picture_number: 0,
			time_base: 0,
			last_time_base: 0,
			time: 0,
			last_non_b_time: 0,
			pp_time: 0,
			t_frame: 0,
			refs: [None, None],
			newest_shown: false,
			mb: MbLayer::default(),
			packed: Vec::new(),
			spare: None,
			pending_pts: Vec::new(),
			policy: default_error_policy(),
			skipped_pictures: 0,
			concealed_macroblocks: 0,
		}
	}

	pub fn with_policy(mut self, policy: ErrorPolicy) -> Self {
		self.policy = policy;
		self
	}

	/// The current video object layer, once one was seen.
	pub fn vol(&self) -> Option<&Vol> {
		self.vol.as_ref()
	}

	/// Parses codec extradata (the VOS/VO/VOL headers MP4, Matroska and
	/// AVI store out of band).
	pub fn load_extradata(&mut self, data: &[u8]) {
		if !data.is_empty() {
			let mut gb = BitReader::new(data);
			let _ = self.parse_headers(&mut gb, true);
		}
	}

	/// Decodes one packet; returns the pictures ready for display, with
	/// their timestamps.
	pub fn decode(
		&mut self,
		data: &[u8],
		pts: Option<Time>,
	) -> Result<Vec<(Arc<DecodedPicture>, Option<Time>)>> {
		let mut out = Vec::new();
		if data.is_empty() {
			return Ok(out);
		}
		let divx_packed = self.enc.divx_packed;
		if divx_packed && !self.packed.is_empty() {
			// A new sequence header drops the stored B VOP.
			if let Some(i) = data.windows(3).position(|w| w == [0, 0, 1]) {
				if data.get(i + 3) == Some(&0xB0) {
					self.packed.clear();
				}
			}
		}
		let input: Cow<[u8]> =
			if !self.packed.is_empty() && (divx_packed || data.len() <= MAX_NVOP_SIZE) {
				Cow::Owned(std::mem::take(&mut self.packed))
			} else {
				self.packed.clear();
				Cow::Borrowed(data)
			};
		let from_buffer = matches!(input, Cow::Owned(_));
		let mut gb = BitReader::new(&input);
		let params = match self.parse_headers(&mut gb, false) {
			Ok(Header::Vop(p)) => p,
			Ok(Header::None) => return Ok(out),
			Ok(Header::Skipped) => return Ok(out),
			Err(e) => {
				self.skipped_pictures += 1;
				return match self.policy {
					ErrorPolicy::Strict => Err(Message::Codec(e)),
					_ => Ok(out),
				};
			}
		};
		let consumed = self.decode_vop(&mut gb, *params, pts, &mut out);
		// Packed bitstreams: keep the B VOP that follows the one decoded.
		if self.enc.divx_packed && consumed.is_some() {
			let current = if from_buffer { 0 } else { consumed.unwrap_or(0) };
			if data.len().saturating_sub(current) > 7 {
				let found = data[current..]
					.windows(5)
					.find(|w| w[..4] == [0, 0, 1, 0xB6])
					.is_some_and(|w| w[4] & 0x40 == 0);
				if found {
					self.packed = data[current..].to_vec();
				}
			}
		}
		Ok(out)
	}

	/// Shows the last reference at the end of the stream.
	pub fn flush(&mut self) -> Vec<(Arc<DecodedPicture>, Option<Time>)> {
		let mut out = Vec::new();
		if let Some(newest) = self.refs[1].take() {
			if !self.newest_shown {
				let pts = self.take_pts(newest.pts);
				out.push((newest, pts));
			}
		}
		self.refs = [None, None];
		self.newest_shown = false;
		self.packed.clear();
		self.pending_pts.clear();
		out
	}

	fn take_pts(&mut self, own: Option<Time>) -> Option<Time> {
		if self.pending_pts.is_empty() {
			return own;
		}
		Some(self.pending_pts.remove(0))
	}

	fn push_pts(&mut self, pts: Option<Time>) {
		let Some(pts) = pts else { return };
		let at = self.pending_pts.partition_point(|p| p.as_seconds() <= pts.as_seconds());
		self.pending_pts.insert(at, pts);
		// Bound the queue (only damaged or unusual timing grows it).
		if self.pending_pts.len() > 64 {
			self.pending_pts.remove(0);
		}
	}

	/// Start codes up to and including a VOP header
	/// (`ff_mpeg4_decode_picture_header`).
	fn parse_headers(
		&mut self,
		gb: &mut BitReader,
		extradata: bool,
	) -> std::result::Result<Header, &'static str> {
		gb.align();
		let mut start: u32 = 0xFF;
		let mut seen_vol = false;
		loop {
			if gb.bits_left() < 8 {
				let total = gb.limit();
				if total == 8 && (self.enc.divx_version.is_some() || self.enc.xvid_build.is_some()) {
					return Ok(Header::Skipped);
				}
				if extradata || seen_vol {
					return Ok(Header::None);
				}
				return Err("mpeg4: no VOP in packet");
			}
			let v = gb.bits(8);
			start = (start << 8) | v;
			if start & 0xFFFF_FF00 != 0x100 {
				continue;
			}
			match start {
				0x120..=0x12F => {
					if !seen_vol {
						seen_vol = true;
						let vol = Vol::parse(gb)?;
						if vol.width == 0 || vol.height == 0 || vol.width > MAX_DIM || vol.height > MAX_DIM {
							return Err("mpeg4: unsupported picture size");
						}
						if vol.data_partitioning {
							return Err("mpeg4: data partitioning is not supported");
						}
						match vol.low_delay {
							Some(ld) => self.low_delay = ld,
							None if self.picture_number == 0 => {
								self.low_delay =
									matches!(vol.vo_type, header::SIMPLE_VO_TYPE | header::ADV_SIMPLE_VO_TYPE);
							}
							None => {}
						}
						self.time_increment_bits = vol.time_increment_bits;
						self.vol = Some(vol);
					}
				}
				header::USER_DATA => self.enc.parse_user_data(gb),
				header::GOP_START => {
					if let Some(t) = header::parse_gop(gb) {
						self.time_base = i64::from(t);
					}
				}
				header::VOP_START => {
					if extradata {
						return Ok(Header::None);
					}
					return self.vop_header(gb);
				}
				_ => {}
			}
			gb.align();
			start = 0xFF;
		}
	}

	/// FFmpeg `ff_mpeg4_workaround_bugs` (without the codec tag, which
	/// RMP's demuxers don't pass on).
	fn bugs(&mut self) -> (Bugs, Idct) {
		let e = &mut self.enc;
		if e.xvid_build.is_some() && e.divx_version.is_some() {
			e.divx_version = None;
			e.divx_build = None;
		}
		let mut b = Bugs::default();
		let divx = e.divx_version;
		let dbuild = e.divx_build.unwrap_or(u32::MAX);
		let xvid = e.xvid_build.unwrap_or(u32::MAX);
		let lavc = e.lavc_build.unwrap_or(u32::MAX);
		if divx.is_some_and(|v| v >= 500) && dbuild < 1814 {
			b.qpel_chroma = true;
		}
		if divx.is_some_and(|v| v > 502) && dbuild < 1814 {
			b.qpel_chroma2 = true;
		}
		if xvid <= 1 {
			b.qpel_chroma = true;
		}
		if xvid <= 12 {
			b.edge = true;
		}
		if xvid <= 32 {
			b.dc_clip = true;
		}
		if lavc < 4655 {
			b.direct_blocksize = true;
		}
		if lavc < 4670 {
			b.edge = true;
		}
		if lavc <= 4712 {
			b.dc_clip = true;
		}
		if lavc != u32::MAX
			&& (lavc & 0xFF) >= 100
			&& lavc > 3_621_476
			&& lavc < 3_752_552
			&& !(3_752_037..=3_752_191).contains(&lavc)
		{
			b.iedge = true;
		}
		if divx.is_some() {
			b.direct_blocksize = true;
			b.hpel_chroma = true;
		}
		if divx.is_some_and(|v| v < 500) {
			b.edge = true;
		}
		let idct = if e.xvid_build.is_some() { Idct::Xvid } else { Idct::Simple };
		(b, idct)
	}

	/// FFmpeg `decode_vop_header`.
	fn vop_header(&mut self, gb: &mut BitReader) -> std::result::Result<Header, &'static str> {
		let vol = self.vol.clone().ok_or("mpeg4: VOP before VOL")?;
		let (bugs, idct) = self.bugs();
		let kind = match gb.bits(2) {
			0 => VopType::I,
			1 => VopType::P,
			2 => VopType::B,
			_ => VopType::S,
		};
		if kind == VopType::B && self.low_delay && !vol.vol_control_parameters {
			self.low_delay = false;
		}
		let mut time_incr = 0i64;
		while gb.bit() {
			time_incr += 1;
			if gb.overrun() {
				return Err("mpeg4: truncated VOP header");
			}
		}
		gb.skip(1); // marker
		let gmc_sprite = vol.sprite == SpriteUsage::Gmc;
		if self.time_increment_bits == 0 || gb.peek(self.time_increment_bits + 1) & 1 == 0 {
			// Wrong or missing increment size: guess it from what follows.
			self.time_increment_bits = 1;
			while self.time_increment_bits < 16 {
				let b = self.time_increment_bits;
				if kind == VopType::P || (kind == VopType::S && gmc_sprite) {
					if gb.peek(b + 6) & 0x37 == 0x30 {
						break;
					}
				} else if gb.peek(b + 5) & 0x1F == 0x18 {
					break;
				}
				self.time_increment_bits += 1;
			}
		}
		let time_increment = i64::from(gb.bits(self.time_increment_bits));
		let res = i64::from(vol.time_resolution);
		let (mut pb_time, mut pp_field_time, mut pb_field_time) = (0i64, 0i64, 0i64);
		if kind != VopType::B {
			self.last_time_base = self.time_base;
			self.time_base += time_incr;
			self.time = self.time_base * res + time_increment;
			if bugs.ump4 && self.time < self.last_non_b_time {
				self.time_base += 1;
				self.time += res;
			}
			self.pp_time = self.time - self.last_non_b_time;
			self.last_non_b_time = self.time;
		} else {
			self.time = (self.last_time_base + time_incr) * res + time_increment;
			pb_time = self.pp_time - (self.last_non_b_time - self.time);
			let pp = self.pp_time;
			if pp <= pb_time || pp <= pp - pb_time || pp <= 0 {
				// Messed-up order (after a seek): FFmpeg skips the B VOP.
				return Ok(Header::Skipped);
			}
			if self.t_frame == 0 {
				self.t_frame = pb_time;
			}
			if self.t_frame == 0 {
				self.t_frame = 1;
			}
			let rd = |a: i64, b: i64| if a >= 0 { (a + (b >> 1)) / b } else { (a - (b >> 1)) / b };
			let base = rd(self.last_non_b_time - pp, self.t_frame);
			pp_field_time = (rd(self.last_non_b_time, self.t_frame) - base) * 2;
			pb_field_time = (rd(self.time, self.t_frame) - base) * 2;
			if pp_field_time <= pb_field_time || pb_field_time <= 1 {
				pb_field_time = 2;
				pp_field_time = 4;
				if !vol.progressive {
					return Ok(Header::Skipped);
				}
			}
		}
		gb.skip(1); // marker
		if !gb.bit() {
			// vop_coded = 0: N-VOP.
			self.finish_header(&vol);
			return Ok(Header::Skipped);
		}
		if vol.new_pred {
			let len = (self.time_increment_bits + 3).min(15);
			gb.skip(len as usize);
			if gb.bit() {
				gb.skip(len as usize);
			}
			gb.skip(1);
		}
		let no_rounding = (kind == VopType::P || (kind == VopType::S && gmc_sprite)) && gb.bit();
		gb.skip(vol.cplx_trash[0] as usize);
		if kind != VopType::I {
			gb.skip(vol.cplx_trash[1] as usize);
		}
		if kind == VopType::B {
			gb.skip(vol.cplx_trash[2] as usize);
		}
		if gb.bits_left() < 3 {
			return Err("mpeg4: truncated VOP header");
		}
		let intra_dc_threshold = u32::from(super::tables::DC_THRESHOLD[gb.bits(3) as usize]);
		let (mut top_field_first, mut alternate_scan) = (false, false);
		if !vol.progressive {
			top_field_first = gb.bit();
			alternate_scan = gb.bit();
		}
		let divx500_413 = self.enc.divx_version == Some(500) && self.enc.divx_build == Some(413);
		let mut sprite = None;
		if kind == VopType::S && vol.sprite != SpriteUsage::None {
			let s = gmc::parse(
				gb,
				vol.sprite_warping_points,
				vol.sprite_warping_accuracy,
				vol.width as i32,
				vol.height as i32,
				divx500_413,
			);
			if gmc_sprite {
				// A damaged or overflowing warp predicts with a zero warp
				// (FFmpeg clears the sprite offsets and deltas).
				sprite = Some(s.unwrap_or(gmc::Sprite {
					warping_points: vol.sprite_warping_points,
					accuracy: vol.sprite_warping_accuracy,
					real_points: vol.sprite_warping_points,
					shift: [16, 16],
					..gmc::Sprite::default()
				}));
			}
		}
		let qscale = gb.bits(vol.quant_precision);
		if qscale == 0 {
			return Err("mpeg4: zero quantiser");
		}
		let f_code = if kind != VopType::I { gb.bits(3) } else { 1 };
		if f_code == 0 {
			return Err("mpeg4: zero f_code");
		}
		let b_code = if kind == VopType::B { gb.bits(3) } else { 1 };
		if b_code == 0 {
			return Err("mpeg4: zero b_code");
		}
		if vol.scalability {
			if vol.enhancement_type && gb.bit() {
				return Err("mpeg4: scalable shapes are not supported");
			}
			gb.skip(2);
		}
		self.finish_header(&vol);
		let (width, height) = (vol.width as i32, vol.height as i32);
		let (mb_w, mb_h) = (vol.width.div_ceil(16) as usize, vol.height.div_ceil(16) as usize);
		let (edge_w, edge_h) =
			if bugs.edge { (width, height) } else { (mb_w as i32 * 16, mb_h as i32 * 16) };
		Ok(Header::Vop(Box::new(VopParams {
			kind,
			mb_w,
			mb_h,
			width,
			height,
			edge_w,
			edge_h,
			qscale,
			quant_precision: vol.quant_precision,
			f_code,
			b_code,
			no_rounding,
			intra_dc_threshold,
			progressive: vol.progressive,
			alternate_scan,
			top_field_first,
			quarter_sample: vol.quarter_sample,
			mpeg_quant: vol.mpeg_quant,
			intra_matrix: vol.intra_matrix,
			inter_matrix: vol.inter_matrix,
			resync_marker: vol.resync_marker,
			time_increment_bits: self.time_increment_bits,
			sprite,
			bugs,
			idct,
			pp_time: self.pp_time.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
			pb_time: pb_time.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
			pp_field_time: pp_field_time as i32,
			pb_field_time: pb_field_time as i32,
		})))
	}

	/// The end of `decode_vop_header`: the low-delay guess for old DivX 4
	/// / Xvid streams, and the picture count.
	fn finish_header(&mut self, vol: &Vol) {
		if vol.vo_type == 0
			&& !vol.vol_control_parameters
			&& self.enc.divx_version.is_none()
			&& self.picture_number == 0
		{
			self.low_delay = true;
		}
		self.picture_number += 1;
	}

	/// Decodes the VOP whose header was just read. Returns the bytes
	/// consumed when a picture was decoded.
	fn decode_vop(
		&mut self,
		gb: &mut BitReader,
		p: VopParams,
		pts: Option<Time>,
		out: &mut Vec<(Arc<DecodedPicture>, Option<Time>)>,
	) -> Option<usize> {
		if p.kind == VopType::B && (self.refs[0].is_none() || self.refs[1].is_none()) {
			self.skipped_pictures += 1;
			return None;
		}
		if p.kind != VopType::B && p.mb_w * p.mb_h / 2 > gb.bits_left() {
			self.skipped_pictures += 1;
			return None;
		}
		let mut frame = match self.spare.take() {
			Some(f) if f.fits(p.mb_w, p.mb_h) => f,
			_ => Frame::new(p.mb_w, p.mb_h, 0),
		};
		let mut info = MotionInfo::default();
		// P/S without a reference (stream starting mid-GOP): predict
		// from mid-grey, as FFmpeg does from its dummy reference.
		let grey;
		let (fwd, bwd): (Option<&Frame>, Option<&RefPicture>) = match p.kind {
			VopType::I => (None, None),
			VopType::P | VopType::S => match self.refs[1].as_deref() {
				Some(r) if r.picture.frame.fits(p.mb_w, p.mb_h) => (Some(&r.picture.frame), None),
				_ => {
					grey = Frame::new(p.mb_w, p.mb_h, 128);
					(Some(&grey), None)
				}
			},
			VopType::B => {
				let (Some(a), Some(b)) = (self.refs[0].as_deref(), self.refs[1].as_deref()) else {
					return None;
				};
				if !a.picture.frame.fits(p.mb_w, p.mb_h) || !b.picture.frame.fits(p.mb_w, p.mb_h) {
					self.skipped_pictures += 1;
					return None;
				}
				(Some(&a.picture.frame), Some(&b.picture))
			}
		};
		let no_ref = p.kind != VopType::I && p.kind != VopType::B && self.refs[1].is_none();
		let damage = self.mb.decode(gb, &p, &mut frame, &mut info, fwd, bwd);
		self.concealed_macroblocks += damage.macroblocks as u64;
		let consumed = gb.pos().min(gb.limit()) / 8;
		let picture = Arc::new(DecodedPicture {
			picture: RefPicture { frame, info },
			width: p.width as u32,
			height: p.height as u32,
			kind: p.kind,
			pts,
			corrupt: damage.macroblocks > 0 || no_ref,
		});
		self.push_pts(pts);
		if p.kind == VopType::B {
			let pts = self.take_pts(picture.pts);
			out.push((picture, pts));
			return Some(consumed);
		}
		if let Some(prev) = self.refs[1].clone() {
			if !self.newest_shown {
				let pts = self.take_pts(prev.pts);
				out.push((prev, pts));
			}
		}
		let newest = self.refs[1].take();
		let evicted = std::mem::replace(&mut self.refs[0], newest);
		if let Some(old) = evicted.and_then(|p| Arc::try_unwrap(p).ok()) {
			self.spare = Some(old.picture.frame);
		}
		self.refs[1] = Some(picture.clone());
		self.newest_shown = self.low_delay;
		if self.low_delay {
			let pts = self.take_pts(picture.pts);
			out.push((picture, pts));
		}
		Some(consumed)
	}
}

/// [`core::Decoder`] for `mpeg4` (MPEG-4 Part 2: DivX, Xvid, FFmpeg's
/// `mpeg4`, camera and phone video).
#[derive(Debug, Clone, Default)]
pub struct Mpeg4Decoder;

impl Mpeg4Decoder {
	pub fn new() -> Self {
		Self
	}
}

fn private(extradata: &[u8]) -> CodecPrivate {
	let mut dec = Mpeg4DecoderState::new();
	dec.load_extradata(extradata);
	CodecPrivate::Mpeg4(Box::new(dec))
}

fn to_frames(
	video: &mut VideoState,
	pictures: Vec<(Arc<DecodedPicture>, Option<Time>)>,
) -> Vec<core::Frame> {
	pictures
		.into_iter()
		.map(|(p, pts)| {
			video.width = p.width;
			video.height = p.height;
			video.pixel = video::Pixel { depth: 8, format: video::PixelFormat::YUV420 };
			video.has_keyframe |= p.kind == VopType::I;
			core::Frame::Video(p.to_frame(pts))
		})
		.collect()
}

impl core::Decoder for Mpeg4Decoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Video(VideoState {
			width: parameters.width.unwrap_or(0),
			height: parameters.height.unwrap_or(0),
			pixel: video::Pixel { depth: 8, format: video::PixelFormat::YUV420 },
			reorder: Vec::new(),
			has_keyframe: false,
			hdr: parameters.hdr,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: private(&parameters.extradata),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Video(video) = state else {
			return Err(Message::Codec("mpeg4 decoder requires a video state"));
		};
		if !matches!(video.private, CodecPrivate::Mpeg4(_)) {
			video.private = private(&video.codec_state.extradata);
		}
		let CodecPrivate::Mpeg4(dec) = &mut video.private else {
			return Err(Message::Codec("mpeg4 decoder state missing"));
		};
		let pictures = dec.decode(&packet.data, packet.pts)?;
		let mut frames = to_frames(video, pictures);
		video.attach_hdr(&mut frames);
		Ok(DecodeOut { value: frames })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		let State::Video(video) = state else { return Ok(DecodeOut { value: Vec::new() }) };
		let pictures = match &mut video.private {
			CodecPrivate::Mpeg4(dec) => dec.flush(),
			_ => Vec::new(),
		};
		let mut frames = to_frames(video, pictures);
		video.attach_hdr(&mut frames);
		Ok(DecodeOut { value: frames })
	}
}
