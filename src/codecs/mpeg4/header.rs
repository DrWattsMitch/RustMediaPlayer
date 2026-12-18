//! MPEG-4 Part 2 headers (ISO/IEC 14496-2 §6.2): visual object
//! sequence, video object layer (VOL), group of VOPs, user data (encoder
//! identification), and the video object plane (VOP) header fields that do
//! not depend on decoder state.
//!
//! FFmpeg: `decode_vol_header`, `decode_user_data`,
//! `mpeg4_decode_gop_header`, `decode_vop_header` in `mpeg4videodec.c`.

use super::tables;
use crate::codecs::bitstream::BitReader;

pub const VOS_START: u32 = 0x1B0;
pub const USER_DATA: u32 = 0x1B2;
pub const GOP_START: u32 = 0x1B3;
pub const VISUAL_OBJ_START: u32 = 0x1B5;
pub const VOP_START: u32 = 0x1B6;

/// `vol_sprite_usage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpriteUsage {
	None,
	Static,
	Gmc,
}

/// `video_object_layer_shape`.
pub const RECT_SHAPE: u32 = 0;
pub const BIN_ONLY_SHAPE: u32 = 2;

/// The video object layer: everything a VOP header and the macroblock
/// layer need from the sequence level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vol {
	pub vo_type: u32,
	pub vol_control_parameters: bool,
	/// `low_delay` from the VOL control parameters, when present.
	pub low_delay: Option<bool>,
	pub shape: u32,
	/// `vop_time_increment_resolution` (ticks per second).
	pub time_resolution: u32,
	pub time_increment_bits: u32,
	/// `fixed_vop_time_increment` (FFmpeg's `framerate.den`), 1 if absent.
	pub fixed_increment: u32,
	pub width: u32,
	pub height: u32,
	pub progressive: bool,
	pub sprite: SpriteUsage,
	pub sprite_warping_points: u32,
	pub sprite_warping_accuracy: u32,
	pub sprite_brightness_change: bool,
	pub quant_precision: u32,
	/// MPEG quantisation (with matrices) instead of H.263's.
	pub mpeg_quant: bool,
	/// Raster-order matrices (only meaningful with `mpeg_quant`).
	pub intra_matrix: [u16; 64],
	pub inter_matrix: [u16; 64],
	pub quarter_sample: bool,
	pub resync_marker: bool,
	pub data_partitioning: bool,
	pub rvlc: bool,
	pub new_pred: bool,
	pub reduced_res: bool,
	pub scalability: bool,
	pub enhancement_type: bool,
	/// Complexity-estimation bits to skip in VOP headers (I, P, B).
	pub cplx_trash: [u32; 3],
}

impl Default for Vol {
	fn default() -> Self {
		let mut intra = [0; 64];
		let mut inter = [0; 64];
		intra.copy_from_slice(&tables::DEFAULT_INTRA_MATRIX);
		inter.copy_from_slice(&tables::DEFAULT_INTER_MATRIX);
		Self {
			vo_type: 0,
			vol_control_parameters: false,
			low_delay: None,
			shape: RECT_SHAPE,
			time_resolution: 0,
			time_increment_bits: 0,
			fixed_increment: 1,
			width: 0,
			height: 0,
			progressive: true,
			sprite: SpriteUsage::None,
			sprite_warping_points: 0,
			sprite_warping_accuracy: 0,
			sprite_brightness_change: false,
			quant_precision: 5,
			mpeg_quant: false,
			intra_matrix: intra,
			inter_matrix: inter,
			quarter_sample: false,
			resync_marker: false,
			data_partitioning: false,
			rvlc: false,
			new_pred: false,
			reduced_res: false,
			scalability: false,
			enhancement_type: false,
			cplx_trash: [0; 3],
		}
	}
}

/// Simple and Advanced Simple object types (the ones FFmpeg presumes
/// `low_delay` for when the VOL does not say).
pub const SIMPLE_VO_TYPE: u32 = 1;
pub const ADV_SIMPLE_VO_TYPE: u32 = 17;
const CORE_STUDIO_VO_TYPE: u32 = 15;
const SIMPLE_STUDIO_VO_TYPE: u32 = 14;

/// Why a header was refused.
pub type HeaderError = &'static str;

impl Vol {
	/// Parses a VOL header body (after the start code). `prev` supplies
	/// the dimensions an `MP4S` stream keeps (not used here) and nothing
	/// else: each VOL is complete.
	pub fn parse(gb: &mut BitReader) -> Result<Self, HeaderError> {
		let mut v = Vol::default();
		gb.skip(1); // random_accessible_vol
		v.vo_type = gb.bits(8);
		if v.vo_type == CORE_STUDIO_VO_TYPE || v.vo_type == SIMPLE_STUDIO_VO_TYPE {
			return Err("mpeg4: studio profile is not supported");
		}
		let vo_ver_id = if gb.bit() {
			let id = gb.bits(4);
			gb.skip(3); // priority
			id
		} else {
			1
		};
		let aspect = gb.bits(4);
		if aspect == 15 {
			gb.skip(16); // par_width, par_height
		}
		v.vol_control_parameters = gb.bit();
		if v.vol_control_parameters {
			gb.skip(2); // chroma_format (4:2:0 is the only legal value)
			v.low_delay = Some(gb.bit());
			if gb.bit() {
				// VBV parameters: 15+1+15+1+15+1+3+11+1+15+1 bits.
				gb.skip(79);
			}
		}
		v.shape = gb.bits(2);
		if v.shape != RECT_SHAPE {
			return Err("mpeg4: only rectangular video object layers are supported");
		}
		gb.skip(1); // marker
		v.time_resolution = gb.bits(16);
		if v.time_resolution == 0 {
			return Err("mpeg4: zero time increment resolution");
		}
		v.time_increment_bits = (32 - (v.time_resolution - 1).leading_zeros()).max(1);
		gb.skip(1); // marker
		v.fixed_increment = if gb.bit() { gb.bits(v.time_increment_bits) } else { 1 };

		gb.skip(1);
		v.width = gb.bits(13);
		gb.skip(1);
		v.height = gb.bits(13);
		gb.skip(1);
		v.progressive = !gb.bit(); // interlaced
		gb.skip(1); // obmc_disable (OBMC is not part of any profile used)
		let sprite = if vo_ver_id == 1 { gb.bits(1) } else { gb.bits(2) };
		v.sprite = match sprite {
			0 => SpriteUsage::None,
			1 => SpriteUsage::Static,
			2 => SpriteUsage::Gmc,
			_ => return Err("mpeg4: reserved sprite usage"),
		};
		if v.sprite != SpriteUsage::None {
			if v.sprite == SpriteUsage::Static {
				gb.skip(14 * 4); // sprite width/height/left/top + markers
			}
			v.sprite_warping_points = gb.bits(6);
			if v.sprite_warping_points > 3 {
				return Err("mpeg4: more than 3 sprite warping points");
			}
			v.sprite_warping_accuracy = gb.bits(2);
			v.sprite_brightness_change = gb.bit();
			if v.sprite == SpriteUsage::Static {
				gb.skip(1); // low_latency_sprite
			}
		}
		if gb.bit() {
			// not_8_bit
			v.quant_precision = gb.bits(4);
			if gb.bits(4) != 8 {
				return Err("mpeg4: only 8-bit video is supported");
			}
			if !(3..=9).contains(&v.quant_precision) {
				v.quant_precision = 5;
			}
		}
		v.mpeg_quant = gb.bit();
		if v.mpeg_quant {
			if gb.bit() {
				read_matrix(gb, &mut v.intra_matrix)?;
			}
			if gb.bit() {
				read_matrix(gb, &mut v.inter_matrix)?;
			}
		}
		v.quarter_sample = vo_ver_id != 1 && gb.bit();
		if gb.bits_left() < 4 {
			return Err("mpeg4: truncated VOL header");
		}
		if !gb.bit() {
			parse_complexity_estimation(gb, &mut v);
		}
		v.resync_marker = !gb.bit();
		v.data_partitioning = gb.bit();
		if v.data_partitioning {
			v.rvlc = gb.bit();
		}
		if vo_ver_id != 1 {
			v.new_pred = gb.bit();
			if v.new_pred {
				gb.skip(3);
			}
			v.reduced_res = gb.bit();
		}
		v.scalability = gb.bit();
		if v.scalability {
			let saved = gb.clone();
			gb.skip(1 + 4 + 1); // hierarchy type, ref layer id, sampling dir
			let factors = [gb.bits(5), gb.bits(5), gb.bits(5), gb.bits(5)];
			v.enhancement_type = gb.bit();
			if factors.contains(&0) {
				// "Illegal scalability header (very broken encoder)":
				// FFmpeg ignores it.
				v.scalability = false;
				*gb = saved;
			}
		}
		if gb.overrun() {
			return Err("mpeg4: truncated VOL header");
		}
		Ok(v)
	}
}

/// A custom quantiser matrix in zigzag order; a 0 ends it and the last
/// value repeats (FFmpeg's reading, which also accepts a leading 0).
fn read_matrix(gb: &mut BitReader, m: &mut [u16; 64]) -> Result<(), HeaderError> {
	let mut last = 0u16;
	let mut i = 0;
	while i < 64 {
		if gb.bits_left() < 8 {
			return Err("mpeg4: insufficient data for custom matrix");
		}
		let v = gb.bits(8) as u16;
		if v == 0 {
			break;
		}
		last = v;
		m[usize::from(tables::ZIGZAG[i])] = v;
		i += 1;
	}
	for &z in &tables::ZIGZAG[i..] {
		m[usize::from(z)] = last;
	}
	Ok(())
}

/// `define_vop_complexity_estimation_header`: only the number of bits
/// each VOP header then carries matters.
fn parse_complexity_estimation(gb: &mut BitReader, v: &mut Vol) {
	let start = gb.clone();
	let method = gb.bits(2);
	let mut t = [0u32; 3];
	if method >= 2 {
		return;
	}
	let mut flag = |gb: &mut BitReader, kind: usize, bits: u32| {
		if gb.bit() {
			t[kind] += bits;
		}
	};
	if !gb.bit() {
		for _ in 0..6 {
			flag(gb, 0, 8); // shape complexity
		}
	}
	if !gb.bit() {
		flag(gb, 0, 8); // intra blocks
		flag(gb, 1, 8); // inter blocks
		flag(gb, 1, 8); // inter4v blocks
		flag(gb, 0, 8); // not coded blocks
	}
	if !gb.bit() {
		// Missing marker: FFmpeg rewinds and treats the header as absent.
		*gb = start;
		v.cplx_trash = [0; 3];
		return;
	}
	if !gb.bit() {
		flag(gb, 0, 8);
		flag(gb, 0, 8);
		flag(gb, 0, 8);
		flag(gb, 0, 4);
	}
	if !gb.bit() {
		flag(gb, 1, 8); // apm
		flag(gb, 1, 8); // npm
		flag(gb, 2, 8); // interpolate_mc_q
		flag(gb, 1, 8); // forwback_mc_q
		flag(gb, 1, 8); // halfpel2
		flag(gb, 1, 8); // halfpel4
	}
	if !gb.bit() {
		*gb = start;
		v.cplx_trash = [0; 3];
		return;
	}
	if method == 1 {
		flag(gb, 0, 8); // sadct
		flag(gb, 1, 8); // quarterpel
	}
	v.cplx_trash = t;
}

/// Encoder identification from user data, used to work around encoder
/// bugs the way FFmpeg does (`decode_user_data`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EncoderId {
	pub divx_version: Option<u32>,
	pub divx_build: Option<u32>,
	/// "DivX...p": B-frames packed with their P-frame in one packet.
	pub divx_packed: bool,
	pub xvid_build: Option<u32>,
	pub lavc_build: Option<u32>,
}

impl EncoderId {
	/// Reads one user data string (up to the next start code) and
	/// updates the identification.
	pub fn parse_user_data(&mut self, gb: &mut BitReader) {
		let mut buf = Vec::with_capacity(64);
		while buf.len() < 255 && gb.bits_left() > 0 {
			if gb.peek(23) == 0 {
				break;
			}
			buf.push(gb.bits(8) as u8);
		}
		let text = String::from_utf8_lossy(&buf);
		let text = text.as_ref();

		// "DivX%dBuild%d%c" or "DivX%db%d%c".
		if let Some(rest) = text.strip_prefix("DivX") {
			let (ver, rest) = leading_int(rest);
			if let Some(ver) = ver {
				let rest = rest.strip_prefix("Build").or_else(|| rest.strip_prefix('b'));
				if let Some(rest) = rest {
					let (build, rest) = leading_int(rest);
					if let Some(build) = build {
						self.divx_version = Some(ver);
						self.divx_build = Some(build);
						self.divx_packed = rest.starts_with('p');
					}
				}
			}
		}

		// libavcodec: "FFmpe...b%d", "FFmpeg v%d.%d.%d / libavcodec build: %d",
		// "Lavc%d.%d.%d", or plain "ffmpeg".
		let mut lavc = None;
		if let Some(rest) = text.strip_prefix("FFmpe") {
			if let Some(at) = rest.find('b') {
				lavc = leading_int(&rest[at + 1..]).0;
			}
		}
		if lavc.is_none() {
			if let Some(at) = text.find("libavcodec build: ") {
				if text.starts_with("FFmpeg v") {
					lavc = leading_int(&text[at + 18..]).0;
				}
			}
		}
		if lavc.is_none() {
			if let Some(rest) = text.strip_prefix("Lavc") {
				let (a, rest) = leading_int(rest);
				if let Some(a) = a {
					let (b, c) = match rest.strip_prefix('.').map(leading_int) {
						Some((Some(b), rest)) => (b, rest.strip_prefix('.').and_then(|r| leading_int(r).0)),
						_ => (0, None),
					};
					// sscanf counts what it matched; FFmpeg needs at least
					// the first number and builds the version from all three
					// (missing ones read as 0).
					lavc = Some(((a & 0xFF) << 16) + ((b & 0xFF) << 8) + (c.unwrap_or(0) & 0xFF));
				}
			}
		}
		if lavc.is_none() && text == "ffmpeg" {
			lavc = Some(4600);
		}
		if lavc.is_some() {
			self.lavc_build = lavc;
		}

		// "XviD%d".
		if let Some(rest) = text.strip_prefix("XviD") {
			if let (Some(build), _) = leading_int(rest) {
				self.xvid_build = Some(build);
			}
		}
	}
}

/// sscanf-style `%d` at the start of `s` (optional sign skipped, value
/// clamped to u32).
fn leading_int(s: &str) -> (Option<u32>, &str) {
	let s = s.trim_start();
	let digits = s.bytes().take_while(u8::is_ascii_digit).count();
	if digits == 0 {
		return (None, s);
	}
	let value =
		s[..digits].bytes().fold(0u64, |v, d| (v * 10 + u64::from(d - b'0')).min(u64::from(u32::MAX)));
	(Some(value as u32), &s[digits..])
}

/// The GOP header's time code, in seconds (FFmpeg resets its time base
/// to it).
pub fn parse_gop(gb: &mut BitReader) -> Option<u32> {
	if gb.peek(23) == 0 {
		return None;
	}
	let hours = gb.bits(5);
	let minutes = gb.bits(6);
	gb.skip(1);
	let seconds = gb.bits(6);
	gb.skip(2);
	Some(seconds + 60 * (minutes + 60 * hours))
}

#[cfg(test)]
mod tests {
	use super::*;

	fn id(text: &str) -> EncoderId {
		let mut data = text.as_bytes().to_vec();
		data.extend_from_slice(&[0, 0, 1]);
		let mut id = EncoderId::default();
		id.parse_user_data(&mut BitReader::new(&data));
		id
	}

	#[test]
	fn encoder_identification() {
		let d = id("DivX503b1393p");
		assert_eq!((d.divx_version, d.divx_build, d.divx_packed), (Some(503), Some(1393), true));
		assert_eq!(id("XviD0073").xvid_build, Some(73));
		assert_eq!(id("Lavc60.31.102").lavc_build, Some((60 << 16) + (31 << 8) + 102));
		assert_eq!(id("FFmpeg0.4.9b4752").lavc_build, Some(4752));
		assert_eq!(id("hello").lavc_build, None);
	}
}
