//! MLP / Dolby TrueHD major sync header (FFmpeg's `mlp_parse.c`), shared by
//! the decoder and the raw `.thd` / `.mlp` demuxer.

use crate::codecs::bitstream::BitReader;

pub const SYNC_MLP: u8 = 0xbb;
pub const SYNC_TRUEHD: u8 = 0xba;

// FFmpeg's `AV_CH_*` bits.
pub const CH_FL: u64 = 1 << 0;
pub const CH_FR: u64 = 1 << 1;
pub const CH_FC: u64 = 1 << 2;
pub const CH_LFE: u64 = 1 << 3;
pub const CH_BL: u64 = 1 << 4;
pub const CH_BR: u64 = 1 << 5;
pub const CH_FLC: u64 = 1 << 6;
pub const CH_FRC: u64 = 1 << 7;
pub const CH_BC: u64 = 1 << 8;
pub const CH_SL: u64 = 1 << 9;
pub const CH_SR: u64 = 1 << 10;
pub const CH_TC: u64 = 1 << 11;
pub const CH_TFL: u64 = 1 << 12;
pub const CH_TFC: u64 = 1 << 13;
pub const CH_TFR: u64 = 1 << 14;
pub const CH_WL: u64 = 1 << 31;
pub const CH_WR: u64 = 1 << 32;
pub const CH_SDL: u64 = 1 << 33;
pub const CH_SDR: u64 = 1 << 34;
pub const CH_LFE2: u64 = 1 << 35;

pub const LAYOUT_MONO: u64 = CH_FC;
pub const LAYOUT_STEREO: u64 = CH_FL | CH_FR;
const LAYOUT_2_1: u64 = LAYOUT_STEREO | CH_BC;
pub const LAYOUT_QUAD: u64 = LAYOUT_STEREO | CH_BL | CH_BR;
const LAYOUT_SURROUND: u64 = LAYOUT_STEREO | CH_FC;
const LAYOUT_4POINT0: u64 = LAYOUT_SURROUND | CH_BC;
pub const LAYOUT_5POINT0_BACK: u64 = LAYOUT_SURROUND | CH_BL | CH_BR;
pub const LAYOUT_5POINT1_BACK: u64 = LAYOUT_5POINT0_BACK | CH_LFE;

const MLP_QUANTS: [u8; 16] = [16, 20, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

const MLP_LAYOUT: [u64; 32] = [
	LAYOUT_MONO,
	LAYOUT_STEREO,
	LAYOUT_2_1,
	LAYOUT_QUAD,
	LAYOUT_STEREO | CH_LFE,
	LAYOUT_2_1 | CH_LFE,
	LAYOUT_QUAD | CH_LFE,
	LAYOUT_SURROUND,
	LAYOUT_4POINT0,
	LAYOUT_5POINT0_BACK,
	LAYOUT_SURROUND | CH_LFE,
	LAYOUT_4POINT0 | CH_LFE,
	LAYOUT_5POINT1_BACK,
	LAYOUT_4POINT0,
	LAYOUT_5POINT0_BACK,
	LAYOUT_SURROUND | CH_LFE,
	LAYOUT_4POINT0 | CH_LFE,
	LAYOUT_5POINT1_BACK,
	LAYOUT_QUAD | CH_LFE,
	LAYOUT_5POINT0_BACK,
	LAYOUT_5POINT1_BACK,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
];

/// Channels of each TrueHD channel-arrangement bit (`thd_layout`).
const THD_LAYOUT: [u64; 13] = [
	CH_FL | CH_FR,
	CH_FC,
	CH_LFE,
	CH_SL | CH_SR,
	CH_TFL | CH_TFR,
	CH_FLC | CH_FRC,
	CH_BL | CH_BR,
	CH_BC,
	CH_TC,
	CH_SDL | CH_SDR,
	CH_WL | CH_WR,
	CH_TFC,
	CH_LFE2,
];

/// `mlp_samplerate`.
pub fn sample_rate(code: u32) -> u32 {
	if code == 0xf {
		return 0;
	}
	(if code & 8 != 0 { 44_100 } else { 48_000 }) << (code & 7)
}

fn truehd_layout(chanmap: u32) -> u64 {
	THD_LAYOUT
		.iter()
		.enumerate()
		.filter(|&(i, _)| (chanmap >> i) & 1 != 0)
		.fold(0, |acc, (_, &l)| acc | l)
}

/// `MLPHeaderInfo`: the parts of a major sync the decoder and demuxer use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MajorSync {
	pub stream_type: u8,
	pub header_size: usize,
	pub group1_bits: u32,
	pub group2_bits: u32,
	pub group1_samplerate: u32,
	pub group2_samplerate: u32,
	pub channel_arrangement: u32,
	pub channel_modifier_thd_stream0: u32,
	pub channel_modifier_thd_stream1: u32,
	pub channel_modifier_thd_stream2: u32,
	pub channel_layout_mlp: u64,
	pub channel_layout_thd_stream1: u64,
	pub channel_layout_thd_stream2: u64,
	pub access_unit_size: u32,
	pub access_unit_size_pow2: u32,
	pub is_vbr: bool,
	pub peak_bitrate: u32,
	pub num_substreams: u32,
	pub extended_substream_info: u32,
	pub substream_info: u32,
}

impl MajorSync {
	pub fn channels_thd_stream1(&self) -> u32 {
		self.channel_layout_thd_stream1.count_ones()
	}

	pub fn channels_thd_stream2(&self) -> u32 {
		self.channel_layout_thd_stream2.count_ones()
	}

	/// The layout FFmpeg's parser reports for the stream.
	pub fn stream_layout(&self) -> u64 {
		if self.stream_type == SYNC_MLP {
			self.channel_layout_mlp
		} else if self.channel_layout_thd_stream2 == 0 {
			self.channel_layout_thd_stream1
		} else {
			self.channel_layout_thd_stream2
		}
	}

	/// Parses a major sync; `buf` starts at the sync word (four bytes into
	/// an access unit). `None` if it is missing, truncated or fails its
	/// checksum (`ff_mlp_read_major_sync`).
	pub fn parse(buf: &[u8]) -> Option<Self> {
		if buf.len() < 28 {
			return None;
		}
		let mut header_size = 28;
		if buf[..4] == [0xf8, 0x72, 0x6f, 0xba] && buf[25] & 1 != 0 {
			header_size += 2 + usize::from(buf[26] >> 4) * 2;
		}
		if buf.len() < header_size {
			return None;
		}
		let checked = header_size - 2;
		if checksum16(&buf[..checked]) != u16::from_le_bytes([buf[checked], buf[checked + 1]]) {
			return None;
		}
		let mut gb = BitReader::new(&buf[..header_size]);
		if gb.bits(24) != 0xf8726f {
			return None;
		}
		let mut mh = MajorSync { stream_type: gb.bits(8) as u8, header_size, ..Self::default() };
		let ratebits;
		match mh.stream_type {
			SYNC_MLP => {
				mh.group1_bits = u32::from(MLP_QUANTS[gb.bits(4) as usize]);
				mh.group2_bits = u32::from(MLP_QUANTS[gb.bits(4) as usize]);
				ratebits = gb.bits(4);
				mh.group1_samplerate = sample_rate(ratebits);
				mh.group2_samplerate = sample_rate(gb.bits(4));
				gb.skip(11);
				mh.channel_arrangement = gb.bits(5);
				mh.channel_layout_mlp = MLP_LAYOUT[mh.channel_arrangement as usize];
			}
			SYNC_TRUEHD => {
				mh.group1_bits = 24;
				ratebits = gb.bits(4);
				mh.group1_samplerate = sample_rate(ratebits);
				gb.skip(4);
				mh.channel_modifier_thd_stream0 = gb.bits(2);
				mh.channel_modifier_thd_stream1 = gb.bits(2);
				mh.channel_arrangement = gb.bits(5);
				mh.channel_layout_thd_stream1 = truehd_layout(mh.channel_arrangement);
				mh.channel_modifier_thd_stream2 = gb.bits(2);
				mh.channel_layout_thd_stream2 = truehd_layout(gb.bits(13));
			}
			_ => return None,
		}
		mh.access_unit_size = 40 << (ratebits & 7);
		mh.access_unit_size_pow2 = 64 << (ratebits & 7);
		gb.skip(48);
		mh.is_vbr = gb.bit();
		mh.peak_bitrate = ((u64::from(gb.bits(15)) * u64::from(mh.group1_samplerate) + 8) >> 4) as u32;
		mh.num_substreams = gb.bits(4);
		gb.skip(2);
		mh.extended_substream_info = gb.bits(2);
		mh.substream_info = gb.bits(8);
		Some(mh)
	}
}

/// FFmpeg's table for `av_crc_init(ctx, 0, bits, poly)`: big-endian CRC
/// kept byte-swapped so the update is `t[(crc ^ b) & 0xff] ^ (crc >> 8)`.
const fn crc_table(bits: u32, poly: u32) -> [u32; 256] {
	let mut t = [0u32; 256];
	let mut i = 0;
	while i < 256 {
		let mut c = (i as u32) << 24;
		let mut j = 0;
		while j < 8 {
			c = (c << 1) ^ ((poly << (32 - bits)) & (((c as i32) >> 31) as u32));
			j += 1;
		}
		t[i] = c.swap_bytes();
		i += 1;
	}
	t
}

pub(crate) static CRC_63: [u32; 256] = crc_table(8, 0x63);
pub(crate) static CRC_2D: [u32; 256] = crc_table(16, 0x2d);

pub(crate) fn crc(table: &[u32; 256], mut crc: u32, buf: &[u8]) -> u32 {
	for &b in buf {
		crc = table[((crc as u8) ^ b) as usize] ^ (crc >> 8);
	}
	crc
}

/// `ff_mlp_checksum16`: CRC of all but the last two bytes, XORed with
/// those two (little-endian).
pub fn checksum16(buf: &[u8]) -> u16 {
	let n = buf.len().saturating_sub(2);
	let mut c = crc(&CRC_2D, 0, &buf[..n]) as u16;
	if buf.len() >= 2 {
		c ^= u16::from_le_bytes([buf[n], buf[n + 1]]);
	}
	c
}

/// `ff_mlp_checksum8`.
pub fn checksum8(buf: &[u8]) -> u8 {
	let Some((&last, body)) = buf.split_last() else {
		return 0;
	};
	(crc(&CRC_63, 0x3c, body) as u8) ^ last
}

/// `ff_mlp_calculate_parity`: XOR of all bytes.
pub fn parity(buf: &[u8]) -> u8 {
	buf.iter().fold(0, |a, &b| a ^ b)
}
