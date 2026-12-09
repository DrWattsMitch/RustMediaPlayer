//! Bitstream framing for hardware decoders: `avcC` / `hvcC` / `av1C`
//! configuration records, and Annex B ↔ length-prefixed conversion
//! (FFmpeg's `h264_mp4toannexb` / `hevc_mp4toannexb` bitstream filters).
//!
//! VideoToolbox wants length-prefixed samples plus parameter sets;
//! MediaCodec, VAAPI and D3D11VA want Annex B. The container may give
//! either.

use super::{ChromaFormat, HwCodec, HwStreamConfig, Packetization, ParameterSets};
use crate::codecs::h264::nal::{AvcConfig, split_annex_b, split_length_prefixed, unescape};

/// Annex B start code used when writing (4 bytes, as FFmpeg does for
/// parameter sets and the first NAL of an access unit).
pub const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// `nal_unit_type` of an H.264 NAL unit.
pub fn h264_nal_type(nal: &[u8]) -> Option<u8> {
	nal.first().map(|b| b & 0x1F)
}

/// `nal_unit_type` of an HEVC NAL unit.
pub fn hevc_nal_type(nal: &[u8]) -> Option<u8> {
	nal.first().map(|b| (b >> 1) & 0x3F)
}

/// H.264 NAL types.
pub mod h264_kind {
	pub const SLICE: u8 = 1;
	pub const IDR: u8 = 5;
	pub const SPS: u8 = 7;
	pub const PPS: u8 = 8;
	pub const AUD: u8 = 9;
}

/// HEVC NAL types.
pub mod hevc_kind {
	pub const BLA_W_LP: u8 = 16;
	pub const CRA: u8 = 21;
	pub const VPS: u8 = 32;
	pub const SPS: u8 = 33;
	pub const PPS: u8 = 34;
	pub const AUD: u8 = 35;
}

/// Splits a packet into NAL units (without start codes / lengths).
///
/// Length-prefixed packets that don't tile exactly are retried as Annex B:
/// some muxers put start codes in MP4 samples.
pub fn split_nals(data: &[u8], packetization: Packetization) -> Vec<&[u8]> {
	match packetization {
		Packetization::LengthPrefixed(n) if tiles_exactly(data, n) => split_length_prefixed(data, n),
		_ => split_annex_b(data),
	}
}

fn tiles_exactly(data: &[u8], size: usize) -> bool {
	if !(1..=4).contains(&size) {
		return false;
	}
	let mut at = 0usize;
	while at < data.len() {
		let Some(prefix) = data.get(at..at + size) else { return false };
		let len = prefix.iter().fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
		at = match at.checked_add(size).and_then(|a| a.checked_add(len)) {
			Some(a) => a,
			None => return false,
		};
	}
	at == data.len()
}

/// Writes `nals` as an Annex B stream.
pub fn annex_b<'a>(nals: impl IntoIterator<Item = &'a [u8]>) -> Vec<u8> {
	let mut out = Vec::new();
	for nal in nals {
		out.extend_from_slice(&START_CODE);
		out.extend_from_slice(nal);
	}
	out
}

/// Writes `nals` with `size`-byte big-endian length prefixes (1 to 4).
pub fn length_prefixed<'a>(nals: impl IntoIterator<Item = &'a [u8]>, size: usize) -> Vec<u8> {
	let size = size.clamp(1, 4);
	let mut out = Vec::new();
	for nal in nals {
		let len = (nal.len() as u32).to_be_bytes();
		out.extend_from_slice(&len[4 - size..]);
		out.extend_from_slice(nal);
	}
	out
}

/// A packet as Annex B, whatever its framing.
pub fn to_annex_b(data: &[u8], packetization: Packetization) -> Vec<u8> {
	match packetization {
		Packetization::AnnexB => data.to_vec(),
		_ => annex_b(split_nals(data, packetization)),
	}
}

/// A packet with 4-byte length prefixes, whatever its framing.
pub fn to_length_prefixed(data: &[u8], packetization: Packetization) -> Vec<u8> {
	match packetization {
		Packetization::LengthPrefixed(4) if tiles_exactly(data, 4) => data.to_vec(),
		_ => length_prefixed(split_nals(data, packetization), 4),
	}
}

/// The parameter sets as one Annex B blob (VPS, SPS, PPS).
pub fn parameter_sets_annex_b(sets: &ParameterSets) -> Vec<u8> {
	annex_b(sets.vps.iter().chain(&sets.sps).chain(&sets.pps).map(Vec::as_slice))
}

/// Adds the parameter sets carried in `nals` to `sets` (replacing ones with
/// the same ID is left to the decoder: these are appended if new).
pub fn collect_parameter_sets(codec: HwCodec, nals: &[&[u8]], sets: &mut ParameterSets) -> bool {
	let mut changed = false;
	for &nal in nals {
		let list = match codec {
			HwCodec::H264 => match h264_nal_type(nal) {
				Some(h264_kind::SPS) => &mut sets.sps,
				Some(h264_kind::PPS) => &mut sets.pps,
				_ => continue,
			},
			HwCodec::Hevc => match hevc_nal_type(nal) {
				Some(hevc_kind::VPS) => &mut sets.vps,
				Some(hevc_kind::SPS) => &mut sets.sps,
				Some(hevc_kind::PPS) => &mut sets.pps,
				_ => continue,
			},
			_ => return false,
		};
		if !list.iter().any(|n| n.as_slice() == nal) {
			list.push(nal.to_vec());
			changed = true;
		}
	}
	changed
}

/// Parsed `HEVCDecoderConfigurationRecord` (ISO/IEC 14496-15 §8.3.3.1).
#[derive(Debug, Clone, Default)]
pub struct HvcConfig {
	pub nal_length_size: usize,
	pub profile_idc: u8,
	pub level_idc: u8,
	pub chroma_format_idc: u8,
	pub bit_depth_luma: u8,
	pub sets: ParameterSets,
}

impl HvcConfig {
	pub fn parse(data: &[u8]) -> Option<Self> {
		if data.len() < 23 || data[0] != 1 {
			return None;
		}
		let mut cfg = Self {
			nal_length_size: usize::from(data[21] & 3) + 1,
			profile_idc: data[1] & 0x1F,
			level_idc: data[12],
			chroma_format_idc: data[16] & 3,
			bit_depth_luma: (data[17] & 7) + 8,
			sets: ParameterSets::default(),
		};
		let arrays = usize::from(data[22]);
		let mut at = 23;
		for _ in 0..arrays {
			let kind = data.get(at)? & 0x3F;
			let count = usize::from(u16::from_be_bytes([*data.get(at + 1)?, *data.get(at + 2)?]));
			at += 3;
			for _ in 0..count {
				let len = usize::from(u16::from_be_bytes([*data.get(at)?, *data.get(at + 1)?]));
				let nal = data.get(at + 2..at + 2 + len)?.to_vec();
				at += 2 + len;
				match kind {
					hevc_kind::VPS => cfg.sets.vps.push(nal),
					hevc_kind::SPS => cfg.sets.sps.push(nal),
					hevc_kind::PPS => cfg.sets.pps.push(nal),
					_ => {}
				}
			}
		}
		Some(cfg)
	}
}

/// Parameter sets from Annex B extradata (Matroska `V_MPEG4/ISO/AVC` with
/// start codes, MPEG-TS probe data).
fn annex_b_sets(codec: HwCodec, data: &[u8]) -> ParameterSets {
	let mut sets = ParameterSets::default();
	collect_parameter_sets(codec, &split_annex_b(data), &mut sets);
	sets
}

pub(super) fn describe_h264(cfg: &mut HwStreamConfig) {
	if let Some(avcc) = AvcConfig::parse(&cfg.extradata) {
		cfg.packetization = Packetization::LengthPrefixed(avcc.nal_length_size);
		cfg.parameter_sets.sps = avcc.sps;
		cfg.parameter_sets.pps = avcc.pps;
	} else {
		cfg.packetization = Packetization::AnnexB;
		cfg.parameter_sets = annex_b_sets(HwCodec::H264, &cfg.extradata);
	}
	if let Some(sps) = cfg.parameter_sets.sps.first() {
		describe_h264_sps(cfg, &sps.clone());
	}
}

/// Fills profile, level, depth, chroma, size and reorder depth from an
/// H.264 SPS NAL unit.
pub fn describe_h264_sps(cfg: &mut HwStreamConfig, nal: &[u8]) {
	if nal.len() >= 4 {
		cfg.profile = Some(u32::from(nal[1]));
		cfg.level = Some(u32::from(nal[3]));
	}
	let Some(rbsp) = nal.get(1..).map(unescape) else { return };
	match crate::codecs::h264::params::parse_sps(&rbsp) {
		Ok(sps) => {
			cfg.bit_depth = sps.bit_depth as u8;
			cfg.chroma =
				if sps.chroma_format_idc == 2 { ChromaFormat::Yuv422 } else { ChromaFormat::Yuv420 };
			cfg.reorder_depth = Some(sps.reorder_depth());
			if cfg.width == 0 || cfg.height == 0 {
				cfg.width = sps.width();
				cfg.height = sps.height();
			}
		}
		Err(e) if e.0.contains("4:4:4") => cfg.chroma = ChromaFormat::Yuv444,
		Err(e) if e.0.contains("monochrome") => cfg.chroma = ChromaFormat::Mono,
		Err(_) => {}
	}
}

pub(super) fn describe_hevc(cfg: &mut HwStreamConfig) {
	if let Some(hvcc) = HvcConfig::parse(&cfg.extradata) {
		cfg.packetization = Packetization::LengthPrefixed(hvcc.nal_length_size);
		cfg.profile = Some(u32::from(hvcc.profile_idc));
		cfg.level = Some(u32::from(hvcc.level_idc));
		cfg.bit_depth = hvcc.bit_depth_luma;
		cfg.chroma = chroma_from_idc(u32::from(hvcc.chroma_format_idc));
		cfg.parameter_sets = hvcc.sets;
	} else {
		cfg.packetization = Packetization::AnnexB;
		cfg.parameter_sets = annex_b_sets(HwCodec::Hevc, &cfg.extradata);
	}
	if let Some(sps) = cfg.parameter_sets.sps.first() {
		describe_hevc_sps(cfg, &sps.clone());
	}
}

/// Fills profile, depth, chroma, size and reorder depth from an HEVC SPS
/// NAL unit.
pub fn describe_hevc_sps(cfg: &mut HwStreamConfig, nal: &[u8]) {
	let Some(rbsp) = nal.get(2..).map(unescape) else { return };
	if let Ok(sps) = crate::codecs::hevc::ps::Sps::parse(&rbsp) {
		cfg.profile = Some(u32::from(sps.profile_idc));
		cfg.bit_depth = sps.bit_depth as u8;
		cfg.chroma = chroma_from_idc(sps.chroma_format_idc);
		cfg.reorder_depth = Some(sps.max_num_reorder as usize);
		if cfg.width == 0 || cfg.height == 0 {
			cfg.width = sps.width - sps.crop[0] - sps.crop[1];
			cfg.height = sps.height - sps.crop[2] - sps.crop[3];
		}
	}
}

fn chroma_from_idc(idc: u32) -> ChromaFormat {
	match idc {
		0 => ChromaFormat::Mono,
		2 => ChromaFormat::Yuv422,
		3 => ChromaFormat::Yuv444,
		_ => ChromaFormat::Yuv420,
	}
}

/// `AV1CodecConfigurationRecord` (av1-isobmff §2.3.3): profile, level,
/// depth and chroma from its fixed 4-byte header.
pub(super) fn describe_av1(cfg: &mut HwStreamConfig) {
	let d = &cfg.extradata;
	if d.len() < 4 || d[0] != 0x81 {
		return;
	}
	cfg.profile = Some(u32::from(d[1] >> 5));
	cfg.level = Some(u32::from(d[1] & 0x1F));
	let high = d[2] & 0x40 != 0;
	let twelve = d[2] & 0x20 != 0;
	cfg.bit_depth = if twelve {
		12
	} else if high {
		10
	} else {
		8
	};
	let (mono, sx, sy) = (d[2] & 0x10 != 0, d[2] & 0x08 != 0, d[2] & 0x04 != 0);
	cfg.chroma = match (mono, sx, sy) {
		(true, _, _) => ChromaFormat::Mono,
		(false, true, true) => ChromaFormat::Yuv420,
		(false, true, false) => ChromaFormat::Yuv422,
		_ => ChromaFormat::Yuv444,
	};
	// AV1 output order is the bitstream's (show_frame / show_existing_frame).
	cfg.reorder_depth = Some(0);
}
