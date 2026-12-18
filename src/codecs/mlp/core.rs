//! Access-unit decoding for MLP and Dolby TrueHD: a port of FFmpeg's
//! `mlpdec.c` and `mlpdsp.c`. Lossless, so the output is bit-exact.

use std::sync::OnceLock;

use super::header::{
	self, CH_BC, CH_BL, CH_BR, CH_FC, CH_FL, CH_FLC, CH_FR, CH_FRC, CH_LFE, CH_LFE2, CH_SDL, CH_SDR,
	CH_SL, CH_SR, CH_TC, CH_TFC, CH_TFL, CH_TFR, CH_WL, CH_WR, LAYOUT_5POINT0_BACK,
	LAYOUT_5POINT1_BACK, LAYOUT_MONO, LAYOUT_QUAD, LAYOUT_STEREO, MajorSync, SYNC_MLP, SYNC_TRUEHD,
};
use super::tables::{HUFFMAN_TABLES, NOISE_TABLE};
use crate::codecs::bitstream::{BitReader, Code, Vlc};

const MAX_MATRIX_CHANNEL_MLP: u32 = 5;
const MAX_MATRIX_CHANNEL_TRUEHD: u32 = 7;
pub const MAX_CHANNELS: usize = 8;
const MAX_MATRICES_MLP: u32 = 6;
const MAX_MATRICES_TRUEHD: u32 = 8;
const MAX_MATRICES: usize = 8;
const MAX_SUBSTREAMS: usize = 4;
const MAX_SAMPLERATE: u32 = 4 * 48_000;
const MAX_BLOCKSIZE: usize = 160;
const MAX_BLOCKSIZE_POW2: usize = 256;
const MAX_FIR_ORDER: usize = 8;
const MAX_IIR_ORDER: usize = 4;

const PARAM_BLOCKSIZE: u8 = 1 << 7;
const PARAM_MATRIX: u8 = 1 << 6;
const PARAM_OUTSHIFT: u8 = 1 << 5;
const PARAM_QUANTSTEP: u8 = 1 << 4;
const PARAM_FIR: u8 = 1 << 3;
const PARAM_IIR: u8 = 1 << 2;
const PARAM_HUFFOFFSET: u8 = 1 << 1;
const PARAM_PRESENCE: u8 = 1 << 0;

const FIR: usize = 0;
const IIR: usize = 1;

/// TrueHD channel-assignment order (`thd_channel_order`).
const THD_CHANNEL_ORDER: [u64; 20] = [
	CH_FL, CH_FR, CH_FC, CH_LFE, CH_SL, CH_SR, CH_TFL, CH_TFR, CH_FLC, CH_FRC, CH_BL, CH_BR, CH_BC,
	CH_TC, CH_SDL, CH_SDR, CH_WL, CH_WR, CH_TFC, CH_LFE2,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
	Mlp,
	TrueHd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpError {
	/// Corrupt or truncated data.
	Invalid,
	/// Valid but not supported (FFmpeg's `AVERROR_PATCHWELCOME`).
	Unsupported,
}

type Res<T> = std::result::Result<T, MlpError>;

#[derive(Debug, Clone, Copy, Default)]
struct FilterParams {
	order: u8,
	shift: u8,
	state: [i32; MAX_FIR_ORDER],
}

#[derive(Debug, Clone, Copy, Default)]
struct ChannelParams {
	filter: [FilterParams; 2],
	coeff: [[i32; MAX_FIR_ORDER]; 2],
	huff_offset: i16,
	sign_huff_offset: i32,
	codebook: u8,
	huff_lsbs: u8,
}

#[derive(Debug, Clone, Copy)]
struct SubStream {
	restart_seen: bool,
	end_of_stream: bool,
	noise_type: bool,
	min_channel: u8,
	max_channel: u8,
	coded_channels: u64,
	max_matrix_channel: u8,
	ch_assign: [u8; MAX_CHANNELS],
	mask: u64,
	channel_params: [ChannelParams; MAX_CHANNELS],
	noise_shift: u8,
	noisegen_seed: u32,
	data_check_present: bool,
	param_presence_flags: u8,
	num_primitive_matrices: u8,
	matrix_out_ch: [u8; MAX_MATRICES],
	lsb_bypass: [bool; MAX_MATRICES],
	matrix_coeff: [[i32; MAX_CHANNELS]; MAX_MATRICES],
	matrix_noise_shift: [u8; MAX_MATRICES],
	quant_step_size: [u8; MAX_CHANNELS],
	blocksize: u16,
	blockpos: u16,
	output_shift: [i8; MAX_CHANNELS],
	lossless_check_data: u32,
}

impl Default for SubStream {
	fn default() -> Self {
		Self {
			restart_seen: false,
			end_of_stream: false,
			noise_type: false,
			min_channel: 0,
			max_channel: 0,
			coded_channels: 0,
			max_matrix_channel: 0,
			ch_assign: [0; MAX_CHANNELS],
			mask: 0,
			channel_params: [ChannelParams::default(); MAX_CHANNELS],
			noise_shift: 0,
			noisegen_seed: 0,
			data_check_present: false,
			param_presence_flags: 0,
			num_primitive_matrices: 0,
			matrix_out_ch: [0; MAX_MATRICES],
			lsb_bypass: [false; MAX_MATRICES],
			matrix_coeff: [[0; MAX_CHANNELS]; MAX_MATRICES],
			matrix_noise_shift: [0; MAX_MATRICES],
			quant_step_size: [0; MAX_CHANNELS],
			blocksize: 0,
			blockpos: 0,
			output_shift: [0; MAX_CHANNELS],
			lossless_check_data: 0xffff_ffff,
		}
	}
}

/// One decoded access unit: interleaved samples in FFmpeg's native
/// channel order for `layout`.
#[derive(Debug, Clone)]
pub struct DecodedUnit {
	pub samples: Vec<i32>,
	pub channels: usize,
	pub sample_rate: u32,
	/// `true`: 24-bit samples scaled to `s32`; `false`: `s16` range.
	pub is32: bool,
}

fn vlcs() -> &'static [Vlc; 3] {
	static V: OnceLock<[Vlc; 3]> = OnceLock::new();
	V.get_or_init(|| {
		std::array::from_fn(|t| {
			let codes: Vec<Code> = HUFFMAN_TABLES[t]
				.iter()
				.enumerate()
				.filter(|(_, (_, len))| *len > 0)
				.map(|(i, &(code, len))| Code { code: u32::from(code), len, symbol: i as u32 })
				.collect();
			Vlc::new(&codes, 9).expect("valid MLP huffman table")
		})
	})
}

/// `MLPDecodeContext`.
#[derive(Clone)]
pub struct MlpCore {
	kind: Kind,
	/// The decoder's notion of the output channel count
	/// (`avctx->ch_layout.nb_channels`), 0 until known.
	nb_channels: u32,
	is_major_sync_unit: bool,
	major_sync_header_size: usize,
	params_valid: bool,
	num_substreams: u32,
	substream_info: u32,
	max_decoded_substream: usize,
	needs_reordering: bool,
	access_unit_size: u32,
	access_unit_size_pow2: u32,
	sample_rate: u32,
	is32: bool,
	substream: [SubStream; MAX_SUBSTREAMS],
	matrix_changed: u32,
	filter_changed: [[u32; 2]; MAX_CHANNELS],
	noise_buffer: [i8; MAX_BLOCKSIZE_POW2],
	bypassed_lsbs: [[u8; MAX_CHANNELS]; MAX_BLOCKSIZE],
	sample_buffer: [[i32; MAX_CHANNELS]; MAX_BLOCKSIZE],
}

impl std::fmt::Debug for MlpCore {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("MlpCore").field("kind", &self.kind).finish_non_exhaustive()
	}
}

impl MlpCore {
	/// `channels`: the container's channel count if it has one; otherwise
	/// the count is taken from the first major sync, as FFmpeg's parser
	/// does.
	pub fn new(kind: Kind, channels: Option<u32>) -> Self {
		Self {
			kind,
			nb_channels: channels.unwrap_or(0),
			is_major_sync_unit: false,
			major_sync_header_size: 0,
			params_valid: false,
			num_substreams: 0,
			substream_info: 0,
			max_decoded_substream: 0,
			needs_reordering: false,
			access_unit_size: 0,
			access_unit_size_pow2: 0,
			sample_rate: 0,
			is32: kind == Kind::TrueHd,
			substream: [SubStream::default(); MAX_SUBSTREAMS],
			matrix_changed: 0,
			filter_changed: [[0; 2]; MAX_CHANNELS],
			noise_buffer: [0; MAX_BLOCKSIZE_POW2],
			bypassed_lsbs: [[0; MAX_CHANNELS]; MAX_BLOCKSIZE],
			sample_buffer: [[0; MAX_CHANNELS]; MAX_BLOCKSIZE],
		}
	}

	/// `mlp_decode_flush`.
	pub fn flush(&mut self) {
		self.params_valid = false;
		for s in &mut self.substream[..=self.max_decoded_substream] {
			s.lossless_check_data = 0xffff_ffff;
		}
	}

	/// `read_major_sync`.
	fn read_major_sync(&mut self, buf: &[u8]) -> Res<()> {
		let mh = MajorSync::parse(buf).ok_or(MlpError::Invalid)?;
		if self.nb_channels == 0 {
			self.nb_channels = mh.stream_layout().count_ones();
		}
		if mh.group1_bits == 0
			|| mh.group2_bits > mh.group1_bits
			|| mh.group1_samplerate == 0
			|| mh.num_substreams == 0
		{
			return Err(MlpError::Invalid);
		}
		if (mh.group2_samplerate != 0 && mh.group2_samplerate != mh.group1_samplerate)
			|| mh.group1_samplerate > MAX_SAMPLERATE
			|| mh.access_unit_size as usize > MAX_BLOCKSIZE
			|| mh.access_unit_size_pow2 as usize > MAX_BLOCKSIZE_POW2
		{
			return Err(MlpError::Invalid);
		}
		if self.kind == Kind::Mlp && mh.num_substreams > 2 {
			return Err(MlpError::Invalid);
		}
		if mh.num_substreams as usize > MAX_SUBSTREAMS {
			return Err(MlpError::Unsupported);
		}
		match (self.kind, mh.stream_type) {
			(Kind::Mlp, SYNC_MLP) | (Kind::TrueHd, SYNC_TRUEHD) => {}
			_ => return Err(MlpError::Unsupported),
		}
		self.major_sync_header_size = mh.header_size;
		self.access_unit_size = mh.access_unit_size;
		self.access_unit_size_pow2 = mh.access_unit_size_pow2;
		self.num_substreams = mh.num_substreams;
		self.substream_info = mh.substream_info;
		// The 4th substream carries Atmos object data, not audio.
		self.max_decoded_substream = (mh.num_substreams as usize - 1).min(2);
		self.sample_rate = mh.group1_samplerate;
		self.is32 = mh.group1_bits > 16;
		self.params_valid = true;
		for s in &mut self.substream {
			s.restart_seen = false;
		}

		let n = mh.num_substreams;
		let multi = usize::from(n > 1);
		if self.kind == Kind::Mlp {
			if multi == 1 {
				self.substream[0].mask = LAYOUT_STEREO;
			}
			self.substream[multi].mask = mh.channel_layout_mlp;
		} else {
			self.substream[1].mask = mh.channel_layout_thd_stream1;
			if mh.channels_thd_stream1() == 2 && mh.channels_thd_stream2() == 2 && self.nb_channels == 2 {
				self.substream[0].mask = LAYOUT_STEREO;
			}
			if multi == 1 {
				self.substream[0].mask = LAYOUT_STEREO;
			}
			if n == 1
				&& mh.channels_thd_stream1() == 1
				&& mh.channels_thd_stream2() == 1
				&& self.nb_channels == 1
			{
				self.substream[0].mask = LAYOUT_MONO;
			}
			if n > 2 {
				self.substream[2].mask = if mh.channel_layout_thd_stream2 != 0 {
					mh.channel_layout_thd_stream2
				} else {
					mh.channel_layout_thd_stream1
				};
			}
			if self.nb_channels > 2 {
				if n > 2 {
					self.substream[1].mask = mh.channel_layout_thd_stream1;
				} else {
					self.substream[multi].mask = mh.channel_layout_thd_stream2;
				}
			}
		}
		self.needs_reordering = (18..=20).contains(&mh.channel_arrangement);
		Ok(())
	}

	/// `read_restart_header`. `start` is the substream's data (the header
	/// follows its first two bits) for the checksum FFmpeg only logs.
	fn read_restart_header(&mut self, gb: &mut BitReader, substr: usize) -> Res<()> {
		let kind = self.kind;
		let max_decoded = self.max_decoded_substream;
		let std_max_matrix_channel =
			if kind == Kind::Mlp { MAX_MATRIX_CHANNEL_MLP } else { MAX_MATRIX_CHANNEL_TRUEHD };
		if gb.bits(13) != 0x31ea >> 1 {
			return Err(MlpError::Invalid);
		}
		let noise_type = gb.bit();
		if kind == Kind::Mlp && noise_type {
			return Err(MlpError::Invalid);
		}
		gb.skip(16); // output timestamp
		let min_channel = gb.bits(4);
		let max_channel = gb.bits(4);
		let max_matrix_channel = gb.bits(4);
		if max_matrix_channel > std_max_matrix_channel {
			return Err(MlpError::Invalid);
		}
		if max_matrix_channel > MAX_MATRIX_CHANNEL_MLP && !noise_type {
			return Err(MlpError::Unsupported);
		}
		if max_channel as usize + 1 > MAX_CHANNELS || max_channel + 1 < min_channel {
			return Err(MlpError::Invalid);
		}
		let s = &mut self.substream[substr];
		s.min_channel = min_channel as u8;
		s.max_channel = max_channel as u8;
		// min_channel may be max_channel + 1: no coded channels.
		let count = (max_channel + 1).saturating_sub(min_channel);
		s.coded_channels = ((1u64 << count) - 1) << min_channel;
		s.max_matrix_channel = max_matrix_channel as u8;
		s.noise_type = noise_type;
		s.noise_shift = gb.bits(4) as u8;
		s.noisegen_seed = gb.bits(23);
		gb.skip(19);
		s.data_check_present = gb.bit();
		gb.skip(8); // lossless check: FFmpeg only logs a mismatch
		gb.skip(16);

		s.ch_assign = [0; MAX_CHANNELS];
		for ch in 0..=max_matrix_channel as u8 {
			let mut assign = gb.bits(6) as i64;
			if kind == Kind::TrueHd {
				assign = thd_assign_index(s.mask, assign as u32).map_or(-1, i64::from);
			}
			if assign < 0 || assign > i64::from(max_matrix_channel) {
				return Err(MlpError::Unsupported);
			}
			s.ch_assign[assign as usize] = ch;
		}
		gb.skip(8); // restart header checksum: FFmpeg only logs a mismatch

		s.param_presence_flags = 0xff;
		s.num_primitive_matrices = 0;
		s.blocksize = 8;
		s.lossless_check_data = 0;
		s.output_shift = [0; MAX_CHANNELS];
		s.quant_step_size = [0; MAX_CHANNELS];
		for cp in &mut s.channel_params[min_channel as usize..=max_channel.min(7) as usize] {
			cp.filter[FIR].order = 0;
			cp.filter[IIR].order = 0;
			cp.filter[FIR].shift = 0;
			cp.filter[IIR].shift = 0;
			// Default coding is 24-bit raw PCM.
			cp.huff_offset = 0;
			cp.sign_huff_offset = -(1 << 23);
			cp.codebook = 0;
			cp.huff_lsbs = 24;
		}
		if substr == max_decoded {
			self.nb_channels = s.mask.count_ones();
			if kind == Kind::Mlp && self.needs_reordering {
				if s.mask == LAYOUT_QUAD | CH_LFE || s.mask == LAYOUT_5POINT0_BACK {
					let i = s.ch_assign[4];
					s.ch_assign[4] = s.ch_assign[3];
					s.ch_assign[3] = s.ch_assign[2];
					s.ch_assign[2] = i;
				} else if s.mask == LAYOUT_5POINT1_BACK {
					s.ch_assign.swap(2, 4);
					s.ch_assign.swap(3, 5);
				}
			}
		}
		Ok(())
	}

	/// `read_filter_params`.
	fn read_filter_params(
		&mut self,
		gb: &mut BitReader,
		substr: usize,
		ch: usize,
		filter: usize,
	) -> Res<()> {
		let changed = &mut self.filter_changed[ch][filter];
		*changed += 1;
		if *changed > 2 {
			return Err(MlpError::Invalid);
		}
		let max_order = if filter == IIR { MAX_IIR_ORDER } else { MAX_FIR_ORDER };
		let order = gb.bits(4) as usize;
		if order > max_order {
			return Err(MlpError::Invalid);
		}
		let cp = &mut self.substream[substr].channel_params[ch];
		cp.filter[filter].order = order as u8;
		if order > 0 {
			cp.filter[filter].shift = gb.bits(4) as u8;
			let coeff_bits = gb.bits(5);
			let coeff_shift = gb.bits(3);
			if !(1..=16).contains(&coeff_bits) || coeff_bits + coeff_shift > 16 {
				return Err(MlpError::Invalid);
			}
			for c in &mut cp.coeff[filter][..order] {
				*c = gb.signed(coeff_bits) << coeff_shift;
			}
			if gb.bit() {
				if filter == FIR {
					return Err(MlpError::Invalid);
				}
				let state_bits = gb.bits(4);
				let state_shift = gb.bits(4);
				for st in &mut cp.filter[filter].state[..order] {
					*st = if state_bits != 0 { gb.signed(state_bits).wrapping_shl(state_shift) } else { 0 };
				}
			}
		}
		Ok(())
	}

	/// `read_matrix_params`.
	fn read_matrix_params(&mut self, gb: &mut BitReader, substr: usize) -> Res<()> {
		let max_primitive = if self.kind == Kind::Mlp { MAX_MATRICES_MLP } else { MAX_MATRICES_TRUEHD };
		self.matrix_changed += 1;
		if self.matrix_changed > 2 {
			return Err(MlpError::Invalid);
		}
		let s = &mut self.substream[substr];
		let fail = |s: &mut SubStream| {
			s.num_primitive_matrices = 0;
			s.matrix_out_ch = [0; MAX_MATRICES];
			Err(MlpError::Invalid)
		};
		let n = gb.bits(4);
		s.num_primitive_matrices = n as u8;
		if n > max_primitive {
			return fail(s);
		}
		for mat in 0..n as usize {
			s.matrix_out_ch[mat] = gb.bits(4) as u8;
			let frac_bits = gb.bits(4);
			s.lsb_bypass[mat] = gb.bit();
			if s.matrix_out_ch[mat] > s.max_matrix_channel || frac_bits > 14 {
				return fail(s);
			}
			let max_chan = usize::from(s.max_matrix_channel) + if s.noise_type { 0 } else { 2 };
			for ch in 0..=max_chan {
				let v = if gb.bit() { gb.signed(frac_bits + 2) } else { 0 };
				s.matrix_coeff[mat][ch] = v << (14 - frac_bits);
			}
			s.matrix_noise_shift[mat] = if s.noise_type { gb.bits(4) as u8 } else { 0 };
		}
		Ok(())
	}

	/// `read_channel_params`.
	fn read_channel_params(&mut self, gb: &mut BitReader, substr: usize, ch: usize) -> Res<()> {
		let flags = self.substream[substr].param_presence_flags;
		if flags & PARAM_FIR != 0 && gb.bit() {
			self.read_filter_params(gb, substr, ch, FIR)?;
		}
		if flags & PARAM_IIR != 0 && gb.bit() {
			self.read_filter_params(gb, substr, ch, IIR)?;
		}
		let cp = &mut self.substream[substr].channel_params[ch];
		let (fir, iir) = (cp.filter[FIR], cp.filter[IIR]);
		if fir.order + iir.order > 8 {
			return Err(MlpError::Invalid);
		}
		if fir.order != 0 && iir.order != 0 && fir.shift != iir.shift {
			return Err(MlpError::Invalid);
		}
		// Only the FIR precision is used when filtering.
		if fir.order == 0 && iir.order != 0 {
			cp.filter[FIR].shift = iir.shift;
		}
		if flags & PARAM_HUFFOFFSET != 0 && gb.bit() {
			cp.huff_offset = gb.signed(15) as i16;
		}
		cp.codebook = gb.bits(2) as u8;
		cp.huff_lsbs = gb.bits(5) as u8;
		if cp.codebook > 0 && cp.huff_lsbs > 24 {
			cp.huff_lsbs = 0;
			return Err(MlpError::Invalid);
		}
		Ok(())
	}

	/// `read_decoding_params`.
	fn read_decoding_params(&mut self, gb: &mut BitReader, substr: usize) -> Res<()> {
		let access_unit_size = self.access_unit_size;
		let mut recompute: u32 = 0;
		{
			let s = &mut self.substream[substr];
			if s.param_presence_flags & PARAM_PRESENCE != 0 && gb.bit() {
				s.param_presence_flags = gb.bits(8) as u8;
			}
			if s.param_presence_flags & PARAM_BLOCKSIZE != 0 && gb.bit() {
				s.blocksize = gb.bits(9) as u16;
				if s.blocksize < 8 || u32::from(s.blocksize) > access_unit_size {
					s.blocksize = 0;
					return Err(MlpError::Invalid);
				}
			}
		}
		if self.substream[substr].param_presence_flags & PARAM_MATRIX != 0 && gb.bit() {
			self.read_matrix_params(gb, substr)?;
		}
		let s = &mut self.substream[substr];
		if s.param_presence_flags & PARAM_OUTSHIFT != 0 && gb.bit() {
			for ch in 0..=usize::from(s.max_matrix_channel) {
				// Negative shifts are unsupported; FFmpeg clamps them.
				s.output_shift[ch] = (gb.signed(4) as i8).max(0);
			}
		}
		if s.param_presence_flags & PARAM_QUANTSTEP != 0 && gb.bit() {
			for ch in 0..=usize::from(s.max_channel) {
				s.quant_step_size[ch] = gb.bits(4) as u8;
				recompute |= 1 << ch;
			}
		}
		let (min, max) = (usize::from(s.min_channel), usize::from(s.max_channel));
		let mut ret = Ok(());
		for ch in min..=max.min(MAX_CHANNELS - 1) {
			if gb.bit() {
				recompute |= 1 << ch;
				ret = self.read_channel_params(gb, substr, ch);
				if ret.is_err() {
					break;
				}
			}
		}
		let s = &mut self.substream[substr];
		for ch in 0..=usize::from(s.max_channel).min(MAX_CHANNELS - 1) {
			if recompute & (1 << ch) != 0 {
				let cp = &s.channel_params[ch];
				if cp.codebook > 0 && cp.huff_lsbs < s.quant_step_size[ch] {
					if ret.is_ok() {
						ret = Err(MlpError::Invalid);
					}
					s.quant_step_size[ch] = 0;
				}
				s.channel_params[ch].sign_huff_offset = calculate_sign_huff(s, ch);
			}
		}
		ret
	}

	/// `read_huff_channels`.
	fn read_huff_channels(&mut self, gb: &mut BitReader, substr: usize, pos: usize) -> Res<()> {
		let s = &self.substream[substr];
		let row = pos + usize::from(s.blockpos);
		for mat in 0..usize::from(s.num_primitive_matrices) {
			if s.lsb_bypass[mat] {
				self.bypassed_lsbs[row][mat] = u8::from(gb.bit());
			}
		}
		let vlcs = vlcs();
		for ch in usize::from(s.min_channel)..=usize::from(s.max_channel) {
			let cp = &s.channel_params[ch];
			let quant_step_size = u32::from(s.quant_step_size[ch]);
			let lsb_bits = i32::from(cp.huff_lsbs) - quant_step_size as i32;
			let mut result: i32 = 0;
			if cp.codebook > 0 {
				result = vlcs[usize::from(cp.codebook) - 1].decode(gb).ok_or(MlpError::Invalid)? as i32;
			}
			if lsb_bits > 0 {
				result = (result << lsb_bits).wrapping_add(gb.bits(lsb_bits as u32) as i32);
			}
			result = result.wrapping_add(cp.sign_huff_offset);
			self.sample_buffer[row][ch] = result.wrapping_shl(quant_step_size);
		}
		Ok(())
	}

	/// `filter_channel` + `mlp_filter_channel`.
	fn filter_channel(&mut self, substr: usize, ch: usize) {
		let s = &mut self.substream[substr];
		let blocksize = usize::from(s.blocksize);
		let blockpos = usize::from(s.blockpos);
		let cp = &mut s.channel_params[ch];
		let mask = msb_mask(s.quant_step_size[ch]);
		let fir_order = usize::from(cp.filter[FIR].order);
		let iir_order = usize::from(cp.filter[IIR].order);
		let shift = u32::from(cp.filter[FIR].shift);
		// Histories grow downwards from index MAX_BLOCKSIZE, as in FFmpeg:
		// element `base + k` is the k-th most recent value.
		let mut firbuf = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
		let mut iirbuf = [0i32; MAX_BLOCKSIZE + MAX_FIR_ORDER];
		firbuf[MAX_BLOCKSIZE..].copy_from_slice(&cp.filter[FIR].state);
		iirbuf[MAX_BLOCKSIZE..MAX_BLOCKSIZE + MAX_IIR_ORDER]
			.copy_from_slice(&cp.filter[IIR].state[..MAX_IIR_ORDER]);
		let fircoeff = &cp.coeff[FIR];
		let iircoeff = &cp.coeff[IIR];
		let mut base = MAX_BLOCKSIZE;
		for row in &mut self.sample_buffer[blockpos..blockpos + blocksize] {
			let residual = row[ch];
			let mut accum: i64 = 0;
			for (h, c) in firbuf[base..base + fir_order].iter().zip(&fircoeff[..fir_order]) {
				accum += i64::from(*h) * i64::from(*c);
			}
			for (h, c) in iirbuf[base..base + iir_order].iter().zip(&iircoeff[..iir_order]) {
				accum += i64::from(*h) * i64::from(*c);
			}
			accum >>= shift;
			let result = (accum.wrapping_add(i64::from(residual)) & i64::from(mask)) as i32;
			base -= 1;
			firbuf[base] = result;
			iirbuf[base] = i64::from(result).wrapping_sub(accum) as i32;
			row[ch] = result;
		}
		cp.filter[FIR].state.copy_from_slice(&firbuf[base..base + MAX_FIR_ORDER]);
		cp.filter[IIR].state[..MAX_IIR_ORDER].copy_from_slice(&iirbuf[base..base + MAX_IIR_ORDER]);
	}

	/// `read_block_data`.
	fn read_block_data(&mut self, gb: &mut BitReader, substr: usize) -> Res<()> {
		let s = &self.substream[substr];
		if s.data_check_present {
			// Block size check info: FFmpeg only logs a mismatch.
			gb.skip(16);
		}
		let (blockpos, blocksize) = (usize::from(s.blockpos), usize::from(s.blocksize));
		if blockpos + blocksize > self.access_unit_size as usize {
			return Err(MlpError::Invalid);
		}
		for row in &mut self.bypassed_lsbs[blockpos..blockpos + blocksize] {
			*row = [0; MAX_CHANNELS];
		}
		for i in 0..blocksize {
			self.read_huff_channels(gb, substr, i)?;
		}
		let s = &self.substream[substr];
		for ch in usize::from(s.min_channel)..=usize::from(s.max_channel) {
			self.filter_channel(substr, ch);
		}
		let s = &mut self.substream[substr];
		s.blockpos += s.blocksize;
		if s.data_check_present {
			gb.skip(8);
		}
		Ok(())
	}

	/// `generate_2_noise_channels`.
	fn generate_2_noise_channels(&mut self, substr: usize) {
		let s = &mut self.substream[substr];
		let maxchan = usize::from(s.max_matrix_channel);
		let mut seed = s.noisegen_seed;
		for row in &mut self.sample_buffer[..usize::from(s.blockpos)] {
			let seed_shr7 = (seed >> 7) as u16;
			row[maxchan + 1] = i32::from((seed >> 15) as i8) << s.noise_shift;
			row[maxchan + 2] = i32::from(seed_shr7 as i8) << s.noise_shift;
			seed = (seed << 16) ^ u32::from(seed_shr7) ^ (u32::from(seed_shr7) << 5);
		}
		s.noisegen_seed = seed;
	}

	/// `fill_noise_buffer`.
	fn fill_noise_buffer(&mut self, substr: usize) {
		let s = &mut self.substream[substr];
		let mut seed = s.noisegen_seed;
		for v in &mut self.noise_buffer[..self.access_unit_size_pow2 as usize] {
			let seed_shr15 = (seed >> 15) as u8;
			*v = NOISE_TABLE[usize::from(seed_shr15)];
			seed = (seed << 8) ^ u32::from(seed_shr15) ^ (u32::from(seed_shr15) << 5);
		}
		s.noisegen_seed = seed;
	}

	/// `output_data`: rematrix and pack the final substream's samples.
	fn output_data(&mut self, substr: usize) -> Res<DecodedUnit> {
		let max_matrix_channel = usize::from(self.substream[substr].max_matrix_channel);
		if self.nb_channels as usize != max_matrix_channel + 1 {
			return Err(MlpError::Invalid);
		}
		let blockpos = usize::from(self.substream[substr].blockpos);
		if blockpos == 0 {
			return Err(MlpError::Invalid);
		}
		let mut maxchan = max_matrix_channel;
		if !self.substream[substr].noise_type {
			self.generate_2_noise_channels(substr);
			maxchan += 2;
		} else {
			self.fill_noise_buffer(substr);
		}
		let s = &self.substream[substr];
		let pow2_mask = self.access_unit_size_pow2 as usize - 1;
		let n = usize::from(s.num_primitive_matrices);
		for mat in 0..n {
			let dest = usize::from(s.matrix_out_ch[mat]);
			let coeffs = &s.matrix_coeff[mat][..=maxchan];
			let noise_shift = u32::from(s.matrix_noise_shift[mat]);
			let mask = i64::from(msb_mask(s.quant_step_size[dest]));
			let mut index = n - mat;
			let index2 = 2 * index + 1;
			for (row, lsbs) in self.sample_buffer[..blockpos].iter_mut().zip(&self.bypassed_lsbs) {
				let mut accum: i64 = 0;
				for (x, c) in row[..=maxchan].iter().zip(coeffs) {
					accum += i64::from(*x) * i64::from(*c);
				}
				if noise_shift != 0 {
					index &= pow2_mask;
					accum += i64::from(i32::from(self.noise_buffer[index]) << (noise_shift + 7));
					index += index2;
				}
				row[dest] = (((accum >> 14) & mask) as i32).wrapping_add(i32::from(lsbs[mat]));
			}
		}

		// `ff_mlp_pack_output`.
		let s = &mut self.substream[substr];
		let channels = max_matrix_channel + 1;
		let mut samples = Vec::with_capacity(blockpos * channels);
		let mut check = s.lossless_check_data;
		for row in &self.sample_buffer[..blockpos] {
			for &mat_ch in &s.ch_assign[..channels] {
				let mat_ch = usize::from(mat_ch);
				let sample = (row[mat_ch] as u32).wrapping_shl(s.output_shift[mat_ch] as u32) as i32;
				check ^= ((sample & 0xff_ffff) as u32) << mat_ch;
				samples.push(if self.is32 {
					sample.wrapping_mul(256)
				} else {
					i32::from((sample >> 8) as i16)
				});
			}
		}
		s.lossless_check_data = check;
		Ok(DecodedUnit { samples, channels, sample_rate: self.sample_rate, is32: self.is32 })
	}

	/// `read_access_unit`: decodes one access unit from the start of `buf`.
	/// Returns the bytes used and the samples (`None` while no major sync
	/// has been seen).
	pub fn decode_unit(&mut self, buf: &[u8]) -> (usize, Res<Option<DecodedUnit>>) {
		if buf.len() < 4 {
			return (buf.len(), Err(MlpError::Invalid));
		}
		let length = usize::from(u16::from_be_bytes([buf[0], buf[1]]) & 0xfff) * 2;
		if length < 4 || length > buf.len() {
			return (buf.len(), Err(MlpError::Invalid));
		}
		let res = self.access_unit(&buf[..length]);
		if res.as_ref().is_err_and(|e| e.0) {
			self.params_valid = false;
		}
		(length, res.map_err(|e| e.1))
	}

	/// The body of `read_access_unit`; an error's flag says whether FFmpeg
	/// would drop the stream parameters (`goto error`).
	fn access_unit(
		&mut self,
		buf: &[u8],
	) -> std::result::Result<Option<DecodedUnit>, (bool, MlpError)> {
		let length = buf.len();
		let body = &buf[4..];
		let mut header_size = 4;
		self.is_major_sync_unit = false;
		if BitReader::new(body).peek(31) == 0xf8726fba >> 1 {
			self.read_major_sync(body).map_err(|e| (true, e))?;
			self.is_major_sync_unit = true;
			header_size += self.major_sync_header_size;
		}
		if !self.params_valid {
			return Ok(None);
		}
		let mut gb = BitReader::new(&buf[header_size.min(length)..]);
		let mut substr_header_size = 0;
		let mut substream_start = 0;
		let mut parity_present = [false; MAX_SUBSTREAMS];
		let mut data_len = [0usize; MAX_SUBSTREAMS];
		for substr in 0..self.num_substreams as usize {
			let extraword_present = gb.bit();
			let nonrestart_substr = gb.bit();
			let checkdata_present = gb.bit();
			gb.skip(1);
			let mut end = gb.bits(12) as usize * 2;
			substr_header_size += 2;
			if extraword_present {
				if self.kind == Kind::Mlp {
					return Err((true, MlpError::Invalid));
				}
				gb.skip(16);
				substr_header_size += 2;
			}
			if length < header_size + substr_header_size {
				return Err((true, MlpError::Invalid));
			}
			if nonrestart_substr == self.is_major_sync_unit {
				return Err((true, MlpError::Invalid));
			}
			if end + header_size + substr_header_size > length {
				end = length - header_size - substr_header_size;
			}
			if end < substream_start {
				return Err((true, MlpError::Invalid));
			}
			if substr > self.max_decoded_substream {
				continue;
			}
			parity_present[substr] = checkdata_present;
			data_len[substr] = end - substream_start;
			substream_start = end;
		}
		let parity_bits = header::parity(&buf[..4])
			^ header::parity(&buf[header_size..header_size + substr_header_size]);
		if ((parity_bits >> 4) ^ parity_bits) & 0xf != 0xf {
			return Err((true, MlpError::Invalid));
		}

		let mut at = header_size + substr_header_size;
		for substr in 0..=self.max_decoded_substream {
			let data = &buf[at..at + data_len[substr]];
			at += data_len[substr];
			self.decode_substream(data, substr, parity_present[substr]).map_err(|e| (false, e))?;
		}
		let out = self.output_data(self.max_decoded_substream).map_err(|e| (false, e))?;
		for s in &mut self.substream[..=self.max_decoded_substream] {
			if s.end_of_stream {
				s.lossless_check_data = 0xffff_ffff;
				s.end_of_stream = false;
				self.params_valid = false;
			}
		}
		Ok(Some(out))
	}

	/// One substream's blocks. Errors that FFmpeg handles with
	/// `goto next_substr` skip the rest of the substream and return `Ok`.
	fn decode_substream(&mut self, data: &[u8], substr: usize, parity_present: bool) -> Res<()> {
		let mut gb = BitReader::new(data);
		let len_bits = data.len() * 8;
		self.matrix_changed = 0;
		self.filter_changed = [[0; 2]; MAX_CHANNELS];
		self.substream[substr].blockpos = 0;
		loop {
			if gb.bit() {
				if gb.bit() {
					if self.read_restart_header(&mut gb, substr).is_err() {
						return Ok(());
					}
					self.substream[substr].restart_seen = true;
				}
				if !self.substream[substr].restart_seen {
					return Ok(());
				}
				if self.read_decoding_params(&mut gb, substr).is_err() {
					return Ok(());
				}
			}
			if !self.substream[substr].restart_seen {
				return Ok(());
			}
			if self.overlaps(substr) {
				return Ok(());
			}
			self.read_block_data(&mut gb, substr)?;
			if gb.pos() >= len_bits {
				return Err(MlpError::Invalid);
			}
			if gb.bit() {
				break;
			}
		}
		gb.skip((16 - gb.pos() % 16) % 16);
		if len_bits.saturating_sub(gb.pos()) >= 32 {
			if gb.bits(16) != 0xd234 {
				return Err(MlpError::Invalid);
			}
			let shorten_by = gb.bits(16);
			let s = &mut self.substream[substr];
			if self.kind == Kind::TrueHd && shorten_by & 0x2000 != 0 {
				s.blockpos -= (shorten_by as u16 & 0x1fff).min(s.blockpos);
			} else if self.kind == Kind::Mlp && shorten_by != 0xd234 {
				return Err(MlpError::Invalid);
			}
			s.end_of_stream = true;
		}
		if parity_present {
			if len_bits.checked_sub(gb.pos()) != Some(16) {
				return Err(MlpError::Invalid);
			}
			// Parity and checksum: FFmpeg only logs mismatches.
			gb.skip(16);
		}
		if len_bits != gb.pos() {
			return Err(MlpError::Invalid);
		}
		Ok(())
	}

	/// FFmpeg's two "channels overlap, skipping" checks.
	fn overlaps(&self, substr: usize) -> bool {
		let s = &self.substream[substr];
		let info = self.substream_info;
		let odd_layout = (self.nb_channels == 6 && (info >> 2) & 3 != 3)
			|| (self.nb_channels == 8 && !matches!((info >> 4) & 7, 7 | 6 | 3));
		if odd_layout
			&& substr > 0
			&& substr < self.max_decoded_substream
			&& s.min_channel <= self.substream[substr - 1].max_channel
		{
			return true;
		}
		substr != self.max_decoded_substream
			&& s.coded_channels & self.substream[self.max_decoded_substream].coded_channels != 0
	}
}

/// `-(1 << bits)` (`MSB_MASK`).
fn msb_mask(bits: u8) -> i32 {
	(-1i32).wrapping_shl(u32::from(bits))
}

/// `calculate_sign_huff`.
fn calculate_sign_huff(s: &SubStream, ch: usize) -> i32 {
	let cp = &s.channel_params[ch];
	let lsb_bits = i32::from(cp.huff_lsbs) - i32::from(s.quant_step_size[ch]);
	let sign_shift = lsb_bits + if cp.codebook != 0 { 2 - i32::from(cp.codebook) } else { -1 };
	let mut v = i32::from(cp.huff_offset);
	if cp.codebook > 0 {
		v = v.wrapping_sub(7i32.wrapping_shl(lsb_bits as u32));
	}
	if sign_shift >= 0 {
		v = v.wrapping_sub(1i32.wrapping_shl(sign_shift as u32));
	}
	v
}

/// TrueHD `ch_assign` value to an index in FFmpeg's native order for
/// `mask`: the `index`-th channel of `mask` in TrueHD order, then its
/// position among `mask`'s bits.
fn thd_assign_index(mask: u64, index: u32) -> Option<u32> {
	if mask.count_ones() <= index {
		return None;
	}
	let ch = THD_CHANNEL_ORDER.iter().filter(|&&c| mask & c != 0).nth(index as usize)?;
	Some((mask & (ch - 1)).count_ones())
}
