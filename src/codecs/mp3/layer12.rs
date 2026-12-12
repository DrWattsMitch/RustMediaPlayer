//! MPEG-1/2 Audio Layer I and Layer II (ISO/IEC 11172-3 §2.4.1.5–2.4.3.3,
//! 13818-3 §2.4.2 for the low-sampling-frequency Layer II tables).
//!
//! Both layers code 32 subbands with a per-band bit allocation and
//! scalefactors; there is no Huffman stage and no bit reservoir, so a frame
//! decodes on its own. Layer I frames hold 12 samples per subband (384 PCM
//! samples per channel), Layer II frames 36 (three parts of 12, 1152 PCM
//! samples). The dequantised subband samples go through the same synthesis
//! filterbank as Layer III ([`super::synth`]).
//!
//! The bit-allocation tables are FFmpeg's `mpegaudiodata.c` alloc tables
//! (`ff_mpa_alloc_tables`, selected by `ff_mpa_l2_select_table`) in the
//! compact form minimp3 (public domain) uses: each table row lists, per
//! group of subbands, how many bits the allocation index takes and which
//! quantiser class each index selects.
//!
//! Dequantisation follows §2.4.3.2/§2.4.3.3: a sample `s` of an `n`-level
//! quantiser becomes `(s - (n - 1) / 2) * 2 / n * scalefactor`, with the
//! scalefactor `2^(1 - index / 3)`. Output is scaled to the 16-bit range
//! the synthesis window expects.

use super::bits::BitReader;
use super::header::{ChannelMode, FrameHeader};
use super::layer3::GRANULE_SIZE;

/// Subbands an MPEG audio frame has.
const SUBBANDS: usize = 32;

/// Per-band, per-channel allocation, scalefactor-selection and scalefactor
/// state of one frame (minimp3's `L12_scale_info`). Index `2 * band + ch`.
pub struct ScaleInfo {
	pub total_bands: usize,
	pub stereo_bands: usize,
	bitalloc: [u8; 2 * SUBBANDS],
	scfsi: [u8; 2 * SUBBANDS],
	/// Three scalefactors (one per part of 12 samples) per band and channel.
	scf: [f32; 3 * 2 * SUBBANDS],
}

/// One run of subbands that share an allocation table: `count` bands whose
/// allocation index is `bits` wide and maps through `CODE_TAB[offset..]`.
#[derive(Clone, Copy)]
struct AllocGroup {
	offset: u8,
	bits: u8,
	count: u8,
}

/// Quantiser class per allocation index (the "nbal" tables of Annex B
/// Tables 3-B.2a..d and 13818-3 Table B.1). Classes 2..=16 are `2^c - 1`
/// level quantisers coded in `c` bits; 17, 18 and 19 are the grouped 3, 5
/// and 9 level quantisers (three samples per 5, 7 or 10 bit code word).
const CODE_TAB: [u8; 92] = [
	0, 17, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, // 11172-3 B.2a/b bands 0-2
	0, 17, 18, 3, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, // B.2a/b bands 3-10
	0, 17, 18, 3, 19, 4, 5, 16, // B.2a/b bands 11-22
	0, 17, 18, 16, // B.2a/b bands 23-29
	0, 17, 18, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, // B.2c/d, 13818-3 B.1 bands 4-29
	0, 17, 18, 3, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, // 13818-3 B.1 bands 0-3
	0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, // Layer I
];

const ALLOC_L1: &[AllocGroup] = &[AllocGroup { offset: 76, bits: 4, count: 32 }];
/// MPEG-2 LSF Layer II (13818-3 Table B.1).
const ALLOC_L2_LSF: &[AllocGroup] = &[
	AllocGroup { offset: 60, bits: 4, count: 4 },
	AllocGroup { offset: 44, bits: 3, count: 7 },
	AllocGroup { offset: 44, bits: 2, count: 19 },
];
/// MPEG-1 Layer II, high rates (11172-3 Tables B.2a/B.2b).
const ALLOC_L2_HIGH: &[AllocGroup] = &[
	AllocGroup { offset: 0, bits: 4, count: 3 },
	AllocGroup { offset: 16, bits: 4, count: 8 },
	AllocGroup { offset: 32, bits: 3, count: 12 },
	AllocGroup { offset: 40, bits: 2, count: 7 },
];
/// MPEG-1 Layer II, low rates (11172-3 Tables B.2c/B.2d).
const ALLOC_L2_LOW: &[AllocGroup] =
	&[AllocGroup { offset: 44, bits: 4, count: 2 }, AllocGroup { offset: 44, bits: 3, count: 10 }];

/// `2^-20 / levels * 2^(-k/3)` for each quantiser class, at index
/// `3 * (class - 2) + k`: the `2 / n` of the dequantisation formula, the
/// fractional part of the scalefactor exponent and the 16-bit output scale
/// in one.
const DEQ: [f32; 18 * 3] = {
	const LEVELS: [f32; 18] = [
		3.0, 7.0, 15.0, 31.0, 63.0, 127.0, 255.0, 511.0, 1023.0, 2047.0, 4095.0, 8191.0, 16383.0,
		32767.0, 65535.0, 3.0, 5.0, 9.0,
	];
	let mut out = [0.0f32; 18 * 3];
	let mut i = 0;
	while i < 18 {
		out[3 * i] = 9.536_743e-7 / LEVELS[i];
		out[3 * i + 1] = 7.569_318e-7 / LEVELS[i];
		out[3 * i + 2] = 6.007_772e-7 / LEVELS[i];
		i += 1;
	}
	out
};

/// The allocation table of a frame and how many bands are coded / coded
/// per channel (FFmpeg `ff_mpa_l2_select_table`; joint stereo codes bands
/// from `bound` on once for both channels, §2.4.2.3 `bound`).
fn alloc_table(h: &FrameHeader) -> (&'static [AllocGroup], usize, usize) {
	let stereo_bands = match h.channel_mode {
		ChannelMode::Mono => 0,
		ChannelMode::JointStereo => usize::from(h.mode_extension) * 4 + 4,
		_ => SUBBANDS,
	};
	let (table, bands) = if h.layer == 1 {
		(ALLOC_L1, 32)
	} else if !h.is_mpeg1() {
		(ALLOC_L2_LSF, 30)
	} else {
		let kbps_per_channel = h.bitrate_kbps >> u32::from(h.channel_mode != ChannelMode::Mono);
		let rate_index = (h.raw[2] >> 2) & 3;
		if kbps_per_channel < 56 {
			(ALLOC_L2_LOW, if rate_index == 2 { 12 } else { 8 })
		} else if kbps_per_channel >= 96 && rate_index != 1 {
			(ALLOC_L2_HIGH, 30)
		} else {
			(ALLOC_L2_HIGH, 27)
		}
	};
	(table, bands, stereo_bands.min(bands))
}

/// Reads bit allocation, scalefactor selection (Layer II) and scalefactors.
pub fn read_scale_info(h: &FrameHeader, bs: &mut BitReader) -> ScaleInfo {
	let (table, total_bands, stereo_bands) = alloc_table(h);
	let mut sci = ScaleInfo {
		total_bands,
		stereo_bands,
		bitalloc: [0; 2 * SUBBANDS],
		scfsi: [0; 2 * SUBBANDS],
		scf: [0.0; 3 * 2 * SUBBANDS],
	};

	let mut groups = table.iter();
	let mut group = AllocGroup { offset: 0, bits: 0, count: 0 };
	let mut next_group_at = 0usize;
	for band in 0..total_bands {
		if band == next_group_at {
			if let Some(&g) = groups.next() {
				group = g;
				next_group_at += usize::from(g.count);
			}
		}
		let tab = &CODE_TAB[usize::from(group.offset)..];
		let first = tab[bs.get_bits(u32::from(group.bits)) as usize];
		let second =
			if band < stereo_bands { tab[bs.get_bits(u32::from(group.bits)) as usize] } else { first };
		sci.bitalloc[2 * band] = first;
		// Bands past the stereo bound share channel 0's allocation (for the
		// scalefactor reads below); their samples are coded once.
		sci.bitalloc[2 * band + 1] = if stereo_bands > 0 { second } else { 0 };
	}

	for i in 0..2 * total_bands {
		sci.scfsi[i] = match sci.bitalloc[i] {
			0 => 6,
			_ if h.layer == 1 => 2,
			_ => bs.get_bits(2) as u8,
		};
	}

	for i in 0..2 * total_bands {
		let class = usize::from(sci.bitalloc[i]);
		// Which of the three parts read a new scalefactor (bit 2 = part 0):
		// scfsi 0 → all three, 1 → parts 0 and 2, 2 → part 0, 3 → parts 0
		// and 1 (11172-3 §2.4.2.7 `scfsi`). A part that reads none
		// repeats the previous one.
		let mask = if class == 0 { 0 } else { 4 + ((19 >> sci.scfsi[i]) & 3) };
		let mut s = 0.0f32;
		for (part, bit) in [4, 2, 1].into_iter().enumerate() {
			if mask & bit != 0 {
				let index = bs.get_bits(6) as usize;
				s = DEQ[(class * 3 - 6) + index % 3] * ((1u32 << 21) >> (index / 3)) as f32;
			}
			sci.scf[3 * i + part] = s;
		}
	}

	for band in stereo_bands..total_bands {
		sci.bitalloc[2 * band + 1] = 0;
	}
	sci
}

/// Reads `group` consecutive samples of every band and channel, four times
/// (one call is one "granule" of 4 × `group` samples: 4 for Layer I, 12 for
/// Layer II) into `grbuf` laid out `[channel][subband][18 slots]`, starting
/// at slot `slot`. Returns the number of slots written.
pub fn dequantize_granule(
	grbuf: &mut [f32; 2 * GRANULE_SIZE],
	slot: usize,
	bs: &mut BitReader,
	sci: &ScaleInfo,
	group: usize,
) -> usize {
	for j in 0..4 {
		for i in 0..2 * sci.total_bands {
			let class = u32::from(sci.bitalloc[i]);
			if class == 0 {
				continue;
			}
			let (band, ch) = (i / 2, i % 2);
			let at = ch * GRANULE_SIZE + band * 18 + slot + group * j;
			let dst = &mut grbuf[at..at + group];
			if class < 17 {
				let half = (1i32 << (class - 1)) - 1;
				for d in dst.iter_mut() {
					*d = (bs.get_bits(class) as i32 - half) as f32;
				}
			} else {
				// Grouped: three samples in one code word, base 3, 5 or 9.
				let levels = (2u32 << (class - 17)) + 1;
				let mut code = bs.get_bits(levels + 2 - (levels >> 3));
				for d in dst.iter_mut() {
					*d = (code % levels) as f32 - (levels / 2) as f32;
					code /= levels;
				}
			}
		}
	}
	group * 4
}

/// Applies part `part`'s scalefactors to the 12 slots in `grbuf`, after
/// copying channel 0's samples of the jointly coded bands to channel 1.
pub fn apply_scalefactors(sci: &ScaleInfo, part: usize, grbuf: &mut [f32; 2 * GRANULE_SIZE]) {
	let (from, to) = (sci.stereo_bands * 18, sci.total_bands * 18);
	grbuf.copy_within(from..to, GRANULE_SIZE + from);
	for band in 0..sci.total_bands {
		let left = sci.scf[3 * (2 * band) + part];
		let right = sci.scf[3 * (2 * band + 1) + part];
		for k in 0..12 {
			grbuf[band * 18 + k] *= left;
			grbuf[GRANULE_SIZE + band * 18 + k] *= right;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn header(bytes: [u8; 4]) -> FrameHeader {
		FrameHeader::parse(&bytes).unwrap()
	}

	#[test]
	fn selects_the_iso_allocation_tables() {
		// MPEG-1 Layer II 192 kbit/s stereo 48 kHz: 96 kbit/s per channel,
		// 48 kHz → table B.2a (27 bands).
		let (t, bands, stereo) = alloc_table(&header([0xFF, 0xFD, 0xA4, 0x00]));
		assert_eq!((t.len(), bands, stereo), (4, 27, 27));
		// 44.1 kHz at the same rate → table B.2b (30 bands).
		let (_, bands, _) = alloc_table(&header([0xFF, 0xFD, 0xA0, 0x00]));
		assert_eq!(bands, 30);
		// 64 kbit/s stereo (32 per channel) at 32 kHz → B.2d (12 bands).
		let (t, bands, _) = alloc_table(&header([0xFF, 0xFD, 0x48, 0x00]));
		assert_eq!((t.len(), bands), (2, 12));
		// Joint stereo, mode extension 1 → bound at band 8.
		let (_, _, stereo) = alloc_table(&header([0xFF, 0xFD, 0xA4, 0x50]));
		assert_eq!(stereo, 8);
		// Layer I mono.
		let (t, bands, stereo) = alloc_table(&header([0xFF, 0xFF, 0x90, 0xC0]));
		assert_eq!((t.len(), bands, stereo), (1, 32, 0));
		// MPEG-2 LSF Layer II.
		let (t, bands, _) = alloc_table(&header([0xFF, 0xF5, 0x80, 0x00]));
		assert_eq!((t.len(), bands), (3, 30));
	}

	#[test]
	fn code_table_slices_stay_in_range() {
		for table in [ALLOC_L1, ALLOC_L2_LSF, ALLOC_L2_HIGH, ALLOC_L2_LOW] {
			for g in table {
				assert!(usize::from(g.offset) + (1 << g.bits) <= CODE_TAB.len());
			}
		}
	}
}
