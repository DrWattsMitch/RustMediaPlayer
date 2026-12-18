//! DTS core frame headers (ETSI TS 102 114 §5.3) and the four ways a
//! core stream can be packed: big- or little-endian 16-bit words, each
//! either fully used or holding 14 bits (DTS on CD and in WAV files).
//!
//! FFmpeg: `ff_dca_parse_core_frame_header` (`dca.c`) and
//! `avpriv_dca_convert_bitstream`.

use crate::codecs::bitstream::BitReader;

pub const SYNC_CORE_BE: u32 = 0x7FFE_8001;
pub const SYNC_CORE_LE: u32 = 0xFE7F_0180;
pub const SYNC_CORE_14B_BE: u32 = 0x1FFF_E800;
pub const SYNC_CORE_14B_LE: u32 = 0xFF1F_00E8;
/// DTS-HD extension substream (EXSS), after a core frame or on its own.
pub const SYNC_SUBSTREAM: u32 = 0x6458_2025;

/// `sr_code` → sample rate (0: invalid).
pub const SAMPLE_RATES: [u32; 16] =
	[0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 0, 0];

/// `pcmr_code` → source bits per sample (0: invalid).
pub const BITS_PER_SAMPLE: [u8; 8] = [16, 16, 20, 20, 0, 24, 24, 0];

/// Channels of each `audio_mode` below 10 (FFmpeg's `ff_dca_channels`).
pub const AMODE_CHANNELS: [u8; 10] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5];

/// How 16-bit words carry the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packing {
	Be16,
	Le16,
	Be14,
	Le14,
}

impl Packing {
	pub fn detect(data: &[u8]) -> Option<Self> {
		let word = u32::from_be_bytes(data.get(..4)?.try_into().ok()?);
		match word {
			SYNC_CORE_BE => Some(Self::Be16),
			SYNC_CORE_LE => Some(Self::Le16),
			SYNC_CORE_14B_BE => Some(Self::Be14),
			SYNC_CORE_14B_LE => Some(Self::Le14),
			_ => None,
		}
	}

	/// Bytes in the packed stream for `core_bytes` bytes of core data.
	pub fn packed_len(self, core_bytes: usize) -> usize {
		match self {
			Self::Be16 | Self::Le16 => core_bytes,
			// Each 16-bit word holds 14 bits.
			Self::Be14 | Self::Le14 => (core_bytes * 8).div_ceil(14) * 2,
		}
	}
}

/// Converts a packed core stream to plain big-endian bytes
/// (`avpriv_dca_convert_bitstream`). `src` must start with a sync word.
pub fn convert(src: &[u8], packing: Packing, dst: &mut Vec<u8>) {
	dst.clear();
	match packing {
		Packing::Be16 => dst.extend_from_slice(src),
		Packing::Le16 => {
			for pair in src.chunks(2) {
				match pair {
					[a, b] => dst.extend_from_slice(&[*b, *a]),
					[a] => dst.push(*a),
					_ => {}
				}
			}
		}
		Packing::Be14 | Packing::Le14 => {
			let mut acc = 0u32;
			let mut bits = 0u32;
			for pair in src.chunks_exact(2) {
				let word = if packing == Packing::Be14 {
					u16::from_be_bytes([pair[0], pair[1]])
				} else {
					u16::from_le_bytes([pair[0], pair[1]])
				};
				acc = (acc << 14) | u32::from(word & 0x3FFF);
				bits += 14;
				while bits >= 8 {
					bits -= 8;
					dst.push((acc >> bits) as u8);
				}
				acc &= (1 << bits) - 1;
			}
			if bits > 0 {
				dst.push((acc << (8 - bits)) as u8);
			}
		}
	}
}

/// A parsed core frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
	pub packing: Packing,
	pub normal_frame: bool,
	pub crc_present: bool,
	/// PCM blocks of 32 samples (a multiple of 8).
	pub npcmblocks: u32,
	/// Core frame size in bytes after conversion to 16-bit big endian.
	pub core_size: usize,
	pub audio_mode: u8,
	pub sr_code: u8,
	pub br_code: u8,
	pub drc_present: bool,
	pub ts_present: bool,
	pub aux_present: bool,
	pub hdcd_master: bool,
	pub ext_audio_type: u8,
	pub ext_audio_present: bool,
	pub sync_ssf: bool,
	pub lfe_present: u8,
	pub predictor_history: bool,
	pub filter_perfect: bool,
	pub encoder_rev: u8,
	pub copy_hist: u8,
	pub pcmr_code: u8,
	pub sumdiff_front: bool,
	pub sumdiff_surround: bool,
	pub dn_code: u8,
	/// Bytes of this frame in the packed input: the core frame plus a
	/// DTS-HD substream that directly follows it (big-endian streams
	/// only), when the substream header is in the parsed data.
	pub frame_size: usize,
}

impl FrameHeader {
	/// Parses the header at the start of `data` (any packing).
	pub fn parse(data: &[u8]) -> Option<Self> {
		let packing = Packing::detect(data)?;
		let mut be = Vec::with_capacity(20);
		let head = data.get(..packing.packed_len(18).min(data.len()))?;
		convert(head, packing, &mut be);
		let mut h = Self::parse_be(&be, packing)?;
		h.frame_size = packing.packed_len(h.core_size);
		if packing == Packing::Be16 {
			if let Some(rest) = data.get(h.frame_size..) {
				if let Some(size) = substream_size(rest) {
					h.frame_size += size;
				}
			}
		}
		Some(h)
	}

	fn parse_be(data: &[u8], packing: Packing) -> Option<Self> {
		let mut gb = BitReader::new(data);
		if gb.bits(32) != SYNC_CORE_BE {
			return None;
		}
		let normal_frame = gb.bit();
		let deficit = gb.bits(5) + 1;
		if deficit != 32 {
			return None;
		}
		let crc_present = gb.bit();
		let npcmblocks = gb.bits(7) + 1;
		if npcmblocks & 7 != 0 {
			return None;
		}
		let core_size = gb.bits(14) as usize + 1;
		if core_size < 96 {
			return None;
		}
		let audio_mode = gb.bits(6) as u8;
		if audio_mode >= 16 {
			return None;
		}
		let sr_code = gb.bits(4) as u8;
		if SAMPLE_RATES[usize::from(sr_code)] == 0 {
			return None;
		}
		let br_code = gb.bits(5) as u8;
		if gb.bit() {
			return None;
		}
		let drc_present = gb.bit();
		let ts_present = gb.bit();
		let aux_present = gb.bit();
		let hdcd_master = gb.bit();
		let ext_audio_type = gb.bits(3) as u8;
		let ext_audio_present = gb.bit();
		let sync_ssf = gb.bit();
		let lfe_present = gb.bits(2) as u8;
		if lfe_present == 3 {
			return None;
		}
		let predictor_history = gb.bit();
		if crc_present {
			gb.skip(16);
		}
		let filter_perfect = gb.bit();
		let encoder_rev = gb.bits(4) as u8;
		let copy_hist = gb.bits(2) as u8;
		let pcmr_code = gb.bits(3) as u8;
		if BITS_PER_SAMPLE[usize::from(pcmr_code)] == 0 {
			return None;
		}
		let sumdiff_front = gb.bit();
		let sumdiff_surround = gb.bit();
		let dn_code = gb.bits(4) as u8;
		if gb.overrun() {
			return None;
		}
		Some(Self {
			packing,
			normal_frame,
			crc_present,
			npcmblocks,
			core_size,
			audio_mode,
			sr_code,
			br_code,
			drc_present,
			ts_present,
			aux_present,
			hdcd_master,
			ext_audio_type,
			ext_audio_present,
			sync_ssf,
			lfe_present,
			predictor_history,
			filter_perfect,
			encoder_rev,
			copy_hist,
			pcmr_code,
			sumdiff_front,
			sumdiff_surround,
			dn_code,
			frame_size: 0,
		})
	}

	pub fn sample_rate(&self) -> u32 {
		SAMPLE_RATES[usize::from(self.sr_code)]
	}

	/// Samples per channel in the frame.
	pub fn samples(&self) -> u32 {
		self.npcmblocks * 32
	}

	/// Primary channels plus LFE (0 for user-defined audio modes).
	pub fn channels(&self) -> u8 {
		let primary = AMODE_CHANNELS.get(usize::from(self.audio_mode)).copied().unwrap_or(0);
		primary + u8::from(self.lfe_present > 0)
	}
}

/// Size of the DTS-HD extension substream starting `data`, if it does.
pub fn substream_size(data: &[u8]) -> Option<usize> {
	if u32::from_be_bytes(data.get(..4)?.try_into().ok()?) != SYNC_SUBSTREAM {
		return None;
	}
	let mut gb = BitReader::new(data.get(4..12)?);
	gb.skip(8 + 2); // user data, substream index
	let wide = gb.bit();
	let (header_bits, size_bits) = if wide { (12, 20) } else { (8, 16) };
	gb.skip(header_bits);
	Some(gb.bits(size_bits) as usize + 1)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn fourteen_bit_conversion_round_trips_words() {
		// Two 14-bit words: 0x1FFF and 0x2800 -> 28 bits 0x7FFE800.
		let src = [0x1F, 0xFF, 0x28, 0x00];
		let mut dst = Vec::new();
		convert(&src, Packing::Be14, &mut dst);
		assert_eq!(&dst[..3], &[0x7F, 0xFE, 0x80]);
	}
}
