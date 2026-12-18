//! WMA v1/v2 superframe decoding: a port of FFmpeg's `wma.c` and
//! `wmadec.c`. Floating point like FFmpeg's, so output matches it to
//! rounding (FFmpeg's own output varies with its SIMD paths).

// Index loops and operand order follow FFmpeg so the float rounding
// matches.
#![allow(clippy::needless_range_loop, clippy::misrefactored_assign_op)]

use std::sync::OnceLock;

use super::tables::*;
use crate::codecs::bitstream::{BitReader, Code, Vlc};
use crate::codecs::dsp::fft::Complex;
use crate::codecs::dsp::mdct::Imdct;

const BLOCK_MIN_BITS: u32 = 7;
const BLOCK_MAX_BITS: u32 = 11;
const BLOCK_MAX_SIZE: usize = 1 << BLOCK_MAX_BITS;
const BLOCK_NB_SIZES: usize = (BLOCK_MAX_BITS - BLOCK_MIN_BITS + 1) as usize;
const HIGH_BAND_MAX_SIZE: usize = 16;
const NB_LSP_COEFS: usize = 10;
const MAX_CODED_SUPERFRAME_SIZE: usize = 32768;
pub const MAX_CHANNELS: usize = 2;
const NOISE_TAB_SIZE: usize = 8192;
const LSP_POW_BITS: u32 = 7;
/// `MIN_CACHE_BITS` of FFmpeg's bit reader.
const MIN_CACHE_BITS: u32 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WmaError {
	Invalid,
	Unsupported,
}

type Res<T> = std::result::Result<T, WmaError>;

/// Run/level VLC table with its derived run and level lists
/// (`init_coef_vlc`).
struct CoefTable {
	vlc: Vlc,
	run: Vec<u16>,
	level: Vec<f32>,
}

struct Vlcs {
	coef: Vec<CoefTable>,
	hgain: Vlc,
	exp: Vlc,
}

fn vlcs() -> &'static Vlcs {
	static V: OnceLock<Vlcs> = OnceLock::new();
	V.get_or_init(|| {
		let sets: [(&[u32], &[u8], &[u16]); 6] = [
			(&COEF0_CODES, &COEF0_BITS, &LEVELS0),
			(&COEF1_CODES, &COEF1_BITS, &LEVELS1),
			(&COEF2_CODES, &COEF2_BITS, &LEVELS2),
			(&COEF3_CODES, &COEF3_BITS, &LEVELS3),
			(&COEF4_CODES, &COEF4_BITS, &LEVELS4),
			(&COEF5_CODES, &COEF5_BITS, &LEVELS5),
		];
		let coef = sets
			.iter()
			.map(|&(codes, bits, levels)| {
				let n = codes.len();
				let list: Vec<Code> = codes
					.iter()
					.zip(bits)
					.enumerate()
					.map(|(i, (&code, &len))| Code { code, len, symbol: i as u32 })
					.collect();
				let vlc = Vlc::new(&list, 9).expect("valid WMA coefficient table");
				let (mut run, mut level) = (vec![0u16; n], vec![0f32; n]);
				let (mut i, mut lvl, mut k) = (2, 1, 0);
				while i < n {
					let l = usize::from(levels[k]);
					k += 1;
					for j in 0..l {
						if i >= n {
							break;
						}
						run[i] = j as u16;
						level[i] = lvl as f32;
						i += 1;
					}
					lvl += 1;
				}
				CoefTable { vlc, run, level }
			})
			.collect();
		// Codes assigned in table order (`ff_vlc_init_from_lengths`).
		let mut acc: u64 = 0;
		let hgain_codes: Vec<Code> = HGAIN_HUFFTAB
			.iter()
			.map(|&(sym, len)| {
				let shift = 32 - u32::from(len);
				let c = Code { code: (acc >> shift) as u32, len, symbol: u32::from(sym) };
				acc += 1u64 << shift;
				c
			})
			.collect();
		let hgain = Vlc::new(&hgain_codes, 9).expect("valid WMA high-band gain table");
		let exp_codes: Vec<Code> = AAC_SCALEFACTOR_CODE
			.iter()
			.zip(&AAC_SCALEFACTOR_BITS)
			.enumerate()
			.map(|(i, (&code, &len))| Code { code, len, symbol: i as u32 })
			.collect();
		let exp = Vlc::new(&exp_codes, 8).expect("valid scale factor table");
		Vlcs { coef, hgain, exp }
	})
}

/// `ff_wma_get_frame_len_bits` for versions 1 and 2.
fn frame_len_bits(sample_rate: u32, version: u32) -> u32 {
	if sample_rate <= 16000 {
		9
	} else if sample_rate <= 22050 || (sample_rate <= 32000 && version == 1) {
		10
	} else {
		11
	}
}

/// `ff_exp10`.
fn exp10(x: f64) -> f64 {
	(std::f64::consts::LOG2_10 * x).exp2()
}

/// `WMACodecContext` (decoder side).
pub struct WmaCore {
	version: u32,
	channels: usize,
	use_bit_reservoir: bool,
	use_variable_block_len: bool,
	use_exp_vlc: bool,
	use_noise_coding: bool,
	byte_offset_bits: u32,
	exponent_sizes: [usize; BLOCK_NB_SIZES],
	/// `exponent_bands[BLOCK_NB_SIZES][25]`, flat: FFmpeg's exponent
	/// reader may walk past one row into the next.
	exponent_bands: [u16; BLOCK_NB_SIZES * 25],
	high_band_start: [i32; BLOCK_NB_SIZES],
	coefs_start: i32,
	coefs_end: [i32; BLOCK_NB_SIZES],
	exponent_high_sizes: [usize; BLOCK_NB_SIZES],
	exponent_high_bands: [[i32; HIGH_BAND_MAX_SIZE]; BLOCK_NB_SIZES],
	high_band_coded: [[bool; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
	high_band_values: [[i32; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
	/// Indices into the shared coefficient tables.
	coef_table: [usize; 2],
	frame_len: usize,
	frame_len_bits: u32,
	nb_block_sizes: usize,
	reset_block_lengths: bool,
	block_len_bits: u32,
	next_block_len_bits: u32,
	prev_block_len_bits: u32,
	block_len: usize,
	block_pos: usize,
	ms_stereo: bool,
	channel_coded: [bool; MAX_CHANNELS],
	exponents_bsize: [u32; MAX_CHANNELS],
	exponents: Box<[[f32; BLOCK_MAX_SIZE]; MAX_CHANNELS]>,
	max_exponent: [f32; MAX_CHANNELS],
	coefs1: Box<[[f32; BLOCK_MAX_SIZE]; MAX_CHANNELS]>,
	coefs: Box<[[f32; BLOCK_MAX_SIZE]; MAX_CHANNELS]>,
	output: Box<[f32; BLOCK_MAX_SIZE * 2]>,
	imdct: Vec<Imdct>,
	imdct_scratch: Vec<f32>,
	imdct_buf: Vec<Complex>,
	windows: Vec<Vec<f32>>,
	frame_out: Box<[[f32; BLOCK_MAX_SIZE * 2]; MAX_CHANNELS]>,
	last_superframe: Vec<u8>,
	last_bitoffset: usize,
	last_superframe_len: i64,
	exponents_initialized: [bool; MAX_CHANNELS],
	noise_table: Vec<f32>,
	noise_index: usize,
	noise_mult: f32,
	lsp_cos_table: Vec<f32>,
	lsp_pow_e_table: [f32; 256],
	lsp_pow_m_table1: [f32; 1 << LSP_POW_BITS],
	lsp_pow_m_table2: [f32; 1 << LSP_POW_BITS],
	/// Output samples still to drop (`skip_samples`: the first two frames
	/// are decoder delay).
	skip: usize,
	eof_done: bool,
}

impl std::fmt::Debug for WmaCore {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("WmaCore").field("version", &self.version).finish_non_exhaustive()
	}
}

impl Clone for WmaCore {
	fn clone(&self) -> Self {
		Self {
			version: self.version,
			channels: self.channels,
			use_bit_reservoir: self.use_bit_reservoir,
			use_variable_block_len: self.use_variable_block_len,
			use_exp_vlc: self.use_exp_vlc,
			use_noise_coding: self.use_noise_coding,
			byte_offset_bits: self.byte_offset_bits,
			exponent_sizes: self.exponent_sizes,
			exponent_bands: self.exponent_bands,
			high_band_start: self.high_band_start,
			coefs_start: self.coefs_start,
			coefs_end: self.coefs_end,
			exponent_high_sizes: self.exponent_high_sizes,
			exponent_high_bands: self.exponent_high_bands,
			high_band_coded: self.high_band_coded,
			high_band_values: self.high_band_values,
			coef_table: self.coef_table,
			frame_len: self.frame_len,
			frame_len_bits: self.frame_len_bits,
			nb_block_sizes: self.nb_block_sizes,
			reset_block_lengths: self.reset_block_lengths,
			block_len_bits: self.block_len_bits,
			next_block_len_bits: self.next_block_len_bits,
			prev_block_len_bits: self.prev_block_len_bits,
			block_len: self.block_len,
			block_pos: self.block_pos,
			ms_stereo: self.ms_stereo,
			channel_coded: self.channel_coded,
			exponents_bsize: self.exponents_bsize,
			exponents: self.exponents.clone(),
			max_exponent: self.max_exponent,
			coefs1: self.coefs1.clone(),
			coefs: self.coefs.clone(),
			output: self.output.clone(),
			imdct: self.imdct.clone(),
			imdct_scratch: self.imdct_scratch.clone(),
			imdct_buf: self.imdct_buf.clone(),
			windows: self.windows.clone(),
			frame_out: self.frame_out.clone(),
			last_superframe: self.last_superframe.clone(),
			last_bitoffset: self.last_bitoffset,
			last_superframe_len: self.last_superframe_len,
			exponents_initialized: self.exponents_initialized,
			noise_table: self.noise_table.clone(),
			noise_index: self.noise_index,
			noise_mult: self.noise_mult,
			lsp_cos_table: self.lsp_cos_table.clone(),
			lsp_pow_e_table: self.lsp_pow_e_table,
			lsp_pow_m_table1: self.lsp_pow_m_table1,
			lsp_pow_m_table2: self.lsp_pow_m_table2,
			skip: self.skip,
			eof_done: self.eof_done,
		}
	}
}

/// Decoded samples: one plane per channel.
pub type Planes = Vec<Vec<f32>>;

impl WmaCore {
	/// `wma_decode_init` + `ff_wma_init`. `version` is 1 (`wmav1`) or 2.
	pub fn new(
		version: u32,
		sample_rate: u32,
		channels: usize,
		bit_rate: u32,
		extradata: &[u8],
	) -> Res<Self> {
		if sample_rate == 0
			|| sample_rate > 50000
			|| channels == 0
			|| channels > MAX_CHANNELS
			|| bit_rate == 0
		{
			return Err(WmaError::Unsupported);
		}
		let le16 = |at: usize| u32::from(u16::from_le_bytes([extradata[at], extradata[at + 1]]));
		let mut flags2 = 0;
		if version == 1 && extradata.len() >= 4 {
			flags2 = le16(2);
		} else if version == 2 && extradata.len() >= 6 {
			flags2 = le16(4);
		}
		let use_exp_vlc = flags2 & 1 != 0;
		let use_bit_reservoir = flags2 & 2 != 0;
		let mut use_variable_block_len = flags2 & 4 != 0;
		if version == 2 && extradata.len() >= 8 && le16(4) == 0xd && use_variable_block_len {
			use_variable_block_len = false; // FFmpeg issue 1503
		}

		let flb = frame_len_bits(sample_rate, version);
		let frame_len = 1usize << flb;
		let nb_block_sizes = if use_variable_block_len {
			let mut nb = ((flags2 >> 3) & 3) as usize + 1;
			if bit_rate / channels as u32 >= 32000 {
				nb += 2;
			}
			nb.min((flb - BLOCK_MIN_BITS) as usize) + 1
		} else {
			1
		};

		let mut use_noise_coding = true;
		let mut high_freq = (f64::from(sample_rate) * 0.5) as f32;
		let mut sample_rate1 = sample_rate;
		if version == 2 {
			sample_rate1 = match sample_rate {
				r if r >= 44100 => 44100,
				r if r >= 22050 => 22050,
				r if r >= 16000 => 16000,
				r if r >= 11025 => 11025,
				r if r >= 8000 => 8000,
				r => r,
			};
		}
		let bps = bit_rate as f32 / (channels as u32 * sample_rate) as f32;
		let byte_offset_bits =
			((f64::from(bps * frame_len as f32) / 8.0 + 0.5) as i32).max(1).ilog2() + 2;
		if byte_offset_bits + 3 > MIN_CACHE_BITS {
			return Err(WmaError::Unsupported);
		}
		let bps1 = if channels == 2 { (f64::from(bps) * 1.6) as f32 } else { bps };
		let scale = |hf: f32, k: f64| (f64::from(hf) * k) as f32;
		match sample_rate1 {
			44100 => {
				if f64::from(bps1) >= 0.61 {
					use_noise_coding = false;
				} else {
					high_freq = scale(high_freq, 0.4);
				}
			}
			22050 => {
				if f64::from(bps1) >= 1.16 {
					use_noise_coding = false;
				} else if f64::from(bps1) >= 0.72 {
					high_freq = scale(high_freq, 0.7);
				} else {
					high_freq = scale(high_freq, 0.6);
				}
			}
			16000 => {
				high_freq = scale(high_freq, if f64::from(bps) > 0.5 { 0.5 } else { 0.3 });
			}
			11025 => high_freq = scale(high_freq, 0.7),
			8000 => {
				if f64::from(bps) <= 0.625 {
					high_freq = scale(high_freq, 0.5);
				} else if f64::from(bps) > 0.75 {
					use_noise_coding = false;
				} else {
					high_freq = scale(high_freq, 0.65);
				}
			}
			_ => {
				let k = if f64::from(bps) >= 0.8 {
					0.75
				} else if f64::from(bps) >= 0.6 {
					0.6
				} else {
					0.5
				};
				high_freq = scale(high_freq, k);
			}
		}

		// Scale factor bands per block size.
		let mut exponent_sizes = [0usize; BLOCK_NB_SIZES];
		let mut exponent_bands = [0u16; BLOCK_NB_SIZES * 25];
		let mut high_band_start = [0i32; BLOCK_NB_SIZES];
		let mut coefs_end = [0i32; BLOCK_NB_SIZES];
		let mut exponent_high_sizes = [0usize; BLOCK_NB_SIZES];
		let mut exponent_high_bands = [[0i32; HIGH_BAND_MAX_SIZE]; BLOCK_NB_SIZES];
		let coefs_start = if version == 1 { 3 } else { 0 };
		let rate = sample_rate as i64;
		for k in 0..nb_block_sizes {
			let block_len = (frame_len >> k) as i64;
			if version == 1 {
				// FFmpeg writes row 0 for every block size.
				let mut lpos = 0;
				let mut i = 0;
				while i < 25 {
					let a = i64::from(CRITICAL_FREQS[i]);
					let pos = ((block_len * 2 * a + (rate >> 1)) / rate).min(block_len);
					exponent_bands[i] = (pos - lpos) as u16;
					if pos >= block_len {
						i += 1;
						break;
					}
					lpos = pos;
					i += 1;
				}
				exponent_sizes[0] = i;
			} else {
				let a = flb as i64 - BLOCK_MIN_BITS as i64 - k as i64;
				let table = if (0..3).contains(&a) {
					if sample_rate >= 44100 {
						Some(&EXPONENT_BAND_44100[a as usize])
					} else if sample_rate >= 32000 {
						Some(&EXPONENT_BAND_32000[a as usize])
					} else if sample_rate >= 22050 {
						Some(&EXPONENT_BAND_22050[a as usize])
					} else {
						None
					}
				} else {
					None
				};
				if let Some(t) = table {
					let n = usize::from(t[0]);
					for i in 0..n {
						exponent_bands[k * 25 + i] = u16::from(t[1 + i]);
					}
					exponent_sizes[k] = n;
				} else {
					let (mut j, mut lpos) = (0, 0);
					for &f in &CRITICAL_FREQS {
						let a = i64::from(f);
						let mut pos = (block_len * 2 * a + (rate << 1)) / (4 * rate);
						pos <<= 2;
						pos = pos.min(block_len);
						if pos > lpos {
							exponent_bands[k * 25 + j] = (pos - lpos) as u16;
							j += 1;
						}
						if pos >= block_len {
							break;
						}
						lpos = pos;
					}
					exponent_sizes[k] = j;
				}
			}
			coefs_end[k] = ((frame_len - (frame_len * 9) / 100) >> k) as i32;
			high_band_start[k] =
				(f64::from((block_len * 2) as f32 * high_freq / sample_rate as f32) + 0.5) as i32;
			let (mut j, mut pos) = (0, 0i32);
			for i in 0..exponent_sizes[k] {
				let mut start = pos;
				pos += i32::from(exponent_bands[k * 25 + i]);
				let mut end = pos;
				start = start.max(high_band_start[k]);
				end = end.min(coefs_end[k]);
				if end > start && j < HIGH_BAND_MAX_SIZE {
					exponent_high_bands[k][j] = end - start;
					j += 1;
				}
			}
			exponent_high_sizes[k] = j;
		}

		let windows: Vec<Vec<f32>> = (0..nb_block_sizes)
			.map(|i| {
				let n = 1usize << (flb as usize - i);
				(0..n)
					.map(|j| ((j as f64 + 0.5) * (std::f64::consts::PI / (2.0 * n as f64))).sin() as f32)
					.collect()
			})
			.collect();
		let imdct =
			(0..nb_block_sizes).map(|i| Imdct::new(2 << (flb as usize - i), -1.0 / 32768.0)).collect();

		let noise_mult: f32 = if use_exp_vlc { 0.02 } else { 0.04 };
		let mut noise_table = vec![0f32; NOISE_TAB_SIZE];
		if use_noise_coding {
			let norm = ((1.0 / (1u64 << 31) as f64) * 3f64.sqrt() * f64::from(noise_mult)) as f32;
			let mut seed: u32 = 1;
			for v in &mut noise_table {
				seed = seed.wrapping_mul(314159).wrapping_add(1);
				*v = (seed as i32) as f32 * norm;
			}
		}

		let coef_vlc_table = if sample_rate >= 32000 {
			if f64::from(bps1) < 0.72 {
				0
			} else if f64::from(bps1) < 1.16 {
				1
			} else {
				2
			}
		} else {
			2
		};

		let mut core = Self {
			version,
			channels,
			use_bit_reservoir,
			use_variable_block_len,
			use_exp_vlc,
			use_noise_coding,
			byte_offset_bits,
			exponent_sizes,
			exponent_bands,
			high_band_start,
			coefs_start,
			coefs_end,
			exponent_high_sizes,
			exponent_high_bands,
			high_band_coded: [[false; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
			high_band_values: [[0; HIGH_BAND_MAX_SIZE]; MAX_CHANNELS],
			coef_table: [coef_vlc_table * 2, coef_vlc_table * 2 + 1],
			frame_len,
			frame_len_bits: flb,
			nb_block_sizes,
			reset_block_lengths: true,
			block_len_bits: flb,
			next_block_len_bits: flb,
			prev_block_len_bits: flb,
			block_len: 0,
			block_pos: 0,
			ms_stereo: false,
			channel_coded: [false; MAX_CHANNELS],
			exponents_bsize: [0; MAX_CHANNELS],
			exponents: Box::new([[0.0; BLOCK_MAX_SIZE]; MAX_CHANNELS]),
			max_exponent: [1.0; MAX_CHANNELS],
			coefs1: Box::new([[0.0; BLOCK_MAX_SIZE]; MAX_CHANNELS]),
			coefs: Box::new([[0.0; BLOCK_MAX_SIZE]; MAX_CHANNELS]),
			output: Box::new([0.0; BLOCK_MAX_SIZE * 2]),
			imdct,
			imdct_scratch: vec![0.0; BLOCK_MAX_SIZE * 2],
			imdct_buf: vec![Complex::default(); BLOCK_MAX_SIZE],
			windows,
			frame_out: Box::new([[0.0; BLOCK_MAX_SIZE * 2]; MAX_CHANNELS]),
			last_superframe: Vec::with_capacity(MAX_CODED_SUPERFRAME_SIZE),
			last_bitoffset: 0,
			last_superframe_len: 0,
			exponents_initialized: [false; MAX_CHANNELS],
			noise_table,
			noise_index: 0,
			noise_mult,
			lsp_cos_table: Vec::new(),
			lsp_pow_e_table: [0.0; 256],
			lsp_pow_m_table1: [0.0; 1 << LSP_POW_BITS],
			lsp_pow_m_table2: [0.0; 1 << LSP_POW_BITS],
			skip: frame_len * 2,
			eof_done: false,
		};
		if !use_exp_vlc {
			core.lsp_to_curve_init();
		}
		Ok(core)
	}

	/// `wma_lsp_to_curve_init`.
	fn lsp_to_curve_init(&mut self) {
		let wdel = (std::f64::consts::PI / self.frame_len as f64) as f32;
		self.lsp_cos_table =
			(0..self.frame_len).map(|i| 2.0 * (f64::from(wdel * i as f32)).cos() as f32).collect();
		for (i, v) in self.lsp_pow_e_table.iter_mut().enumerate() {
			let e = i as i32 - 126;
			*v = (e as f32 * -0.25).exp2();
		}
		let mut b: f32 = 1.0;
		for i in (0..1usize << LSP_POW_BITS).rev() {
			let m = (1 << LSP_POW_BITS) + i;
			let mut a = (m as f64 * (0.5 / f64::from(1 << LSP_POW_BITS))) as f32;
			a = (1.0 / f64::from(a).sqrt().sqrt()) as f32;
			self.lsp_pow_m_table1[i] = 2.0 * a - b;
			self.lsp_pow_m_table2[i] = b - a;
			b = a;
		}
	}

	/// `pow_m1_4`: x^-0.25 from exponent and interpolated mantissa tables.
	fn pow_m1_4(&self, x: f32) -> f32 {
		let v = x.to_bits();
		let e = (v >> 23) as usize & 0xff;
		let m = ((v >> (23 - LSP_POW_BITS)) & ((1 << LSP_POW_BITS) - 1)) as usize;
		let t = f32::from_bits(((v << LSP_POW_BITS) & ((1 << 23) - 1)) | (127 << 23));
		let a = self.lsp_pow_m_table1[m];
		let b = self.lsp_pow_m_table2[m];
		self.lsp_pow_e_table[e] * (a + b * t)
	}

	/// `decode_exp_lsp` + `wma_lsp_to_curve`.
	fn decode_exp_lsp(&mut self, gb: &mut BitReader, ch: usize) {
		let mut lsp = [0f32; NB_LSP_COEFS];
		for (i, c) in lsp.iter_mut().enumerate() {
			let val = if i == 0 || i >= 8 { gb.bits(3) } else { gb.bits(4) };
			*c = LSP_CODEBOOK[i][val as usize];
		}
		let mut val_max: f32 = 0.0;
		for i in 0..self.block_len {
			let (mut p, mut q): (f32, f32) = (0.5, 0.5);
			let w = self.lsp_cos_table[i];
			let mut j = 1;
			while j < NB_LSP_COEFS {
				q *= w - lsp[j - 1];
				p *= w - lsp[j];
				j += 2;
			}
			p *= p * (2.0 - w);
			q *= q * (2.0 + w);
			let v = self.pow_m1_4(p + q);
			if v > val_max {
				val_max = v;
			}
			self.exponents[ch][i] = v;
		}
		self.max_exponent[ch] = val_max;
	}

	/// `decode_exp_vlc`.
	fn decode_exp_vlc(&mut self, gb: &mut BitReader, ch: usize) -> Res<()> {
		let mut band = (self.frame_len_bits - self.block_len_bits) as usize * 25;
		let mut q = 0usize;
		let q_end = self.block_len;
		let mut max_scale: f32 = 0.0;
		let fill = |exps: &mut [f32; BLOCK_MAX_SIZE], q: &mut usize, n: u16, v: f32| {
			// FFmpeg's unrolled loop stores four values for an empty band.
			let count = if n == 0 { 4 } else { usize::from(n) };
			for _ in 0..count {
				if let Some(slot) = exps.get_mut(*q) {
					*slot = v;
				}
				*q += 1;
			}
		};
		let band_len = |bands: &[u16], at: usize| bands.get(at).copied().unwrap_or(0);
		let mut last_exp: i32;
		if self.version == 1 {
			last_exp = gb.bits(5) as i32 + 10;
			let v = POW_TAB[(last_exp + 60) as usize];
			max_scale = v;
			let n = band_len(&self.exponent_bands, band);
			band += 1;
			fill(&mut self.exponents[ch], &mut q, n, v);
		} else {
			last_exp = 36;
		}
		let vlc = &vlcs().exp;
		while q < q_end {
			let code = vlc.decode(gb).map_or(-1, |c| c as i32);
			last_exp += code - 60;
			if (last_exp + 60) as u32 as usize >= POW_TAB.len() {
				return Err(WmaError::Invalid);
			}
			let v = POW_TAB[(last_exp + 60) as usize];
			if v > max_scale {
				max_scale = v;
			}
			let n = band_len(&self.exponent_bands, band);
			band += 1;
			fill(&mut self.exponents[ch], &mut q, n, v);
		}
		self.max_exponent[ch] = max_scale;
		Ok(())
	}

	/// `ff_wma_run_level_decode` (version 0 escapes).
	fn run_level_decode(
		&mut self,
		gb: &mut BitReader,
		ch: usize,
		tindex: usize,
		num_coefs: i32,
		coef_nb_bits: u32,
	) -> Res<()> {
		let table = &vlcs().coef[self.coef_table[tindex]];
		let mask = self.block_len - 1;
		let ptr = &mut self.coefs1[ch];
		let mut offset: i32 = 0;
		while offset < num_coefs {
			// An invalid code reads as 0, the escape, as in FFmpeg.
			let code = table.vlc.decode(gb).map_or(0, |c| c as usize);
			if code > 1 {
				offset += i32::from(table.run[code]);
				let level = table.level[code];
				ptr[offset as usize & mask] = if gb.bit() { level } else { -level };
			} else if code == 1 {
				break;
			} else {
				let level = gb.bits(coef_nb_bits) as i32;
				offset += gb.bits(self.frame_len_bits) as i32;
				let v = if gb.bit() { level } else { -level };
				ptr[offset as usize & mask] = v as f32;
			}
			offset += 1;
		}
		if offset > num_coefs {
			return Err(WmaError::Invalid);
		}
		Ok(())
	}

	/// `wma_window`: window the IMDCT output and overlap-add it at `at`
	/// in `frame_out[ch]`.
	fn window(&mut self, ch: usize, at: usize) {
		let out = &mut self.frame_out[ch][at..];
		let input = &self.output[..];
		let bl = self.block_len;
		let flb = self.frame_len_bits;
		if self.block_len_bits <= self.prev_block_len_bits {
			let w = &self.windows[(flb - self.block_len_bits) as usize];
			for i in 0..bl {
				out[i] += input[i] * w[i];
			}
		} else {
			let pbl = 1usize << self.prev_block_len_bits;
			let n = (bl - pbl) / 2;
			let w = &self.windows[(flb - self.prev_block_len_bits) as usize];
			for i in 0..pbl {
				out[n + i] += input[n + i] * w[i];
			}
			out[n + pbl..n + pbl + n].copy_from_slice(&input[n + pbl..n + pbl + n]);
		}
		let out = &mut out[bl..];
		let input = &input[bl..];
		if self.block_len_bits <= self.next_block_len_bits {
			let w = &self.windows[(flb - self.block_len_bits) as usize];
			for i in 0..bl {
				out[i] = input[i] * w[bl - 1 - i];
			}
		} else {
			let nbl = 1usize << self.next_block_len_bits;
			let n = (bl - nbl) / 2;
			let w = &self.windows[(flb - self.next_block_len_bits) as usize];
			out[..n].copy_from_slice(&input[..n]);
			for i in 0..nbl {
				out[n + i] = input[n + i] * w[nbl - 1 - i];
			}
			out[n + nbl..n + nbl + n].fill(0.0);
		}
	}

	/// `wma_decode_block`: `Ok(true)` after the frame's last block.
	fn decode_block(&mut self, gb: &mut BitReader, limit: usize) -> Res<bool> {
		let channels = self.channels;
		let flb = self.frame_len_bits;
		if self.use_variable_block_len {
			let nb = self.nb_block_sizes;
			let n = (nb - 1).max(1).ilog2() + 1;
			let read = |gb: &mut BitReader| -> Res<u32> {
				let v = gb.bits(n);
				if v as usize >= nb { Err(WmaError::Invalid) } else { Ok(flb - v) }
			};
			if self.reset_block_lengths {
				self.reset_block_lengths = false;
				self.prev_block_len_bits = read(gb)?;
				self.block_len_bits = read(gb)?;
			} else {
				self.prev_block_len_bits = self.block_len_bits;
				self.block_len_bits = self.next_block_len_bits;
			}
			self.next_block_len_bits = read(gb)?;
		} else {
			self.next_block_len_bits = flb;
			self.prev_block_len_bits = flb;
			self.block_len_bits = flb;
		}
		if (flb - self.block_len_bits) as usize >= self.nb_block_sizes {
			return Err(WmaError::Invalid);
		}
		self.block_len = 1 << self.block_len_bits;
		if self.block_pos + self.block_len > self.frame_len {
			return Err(WmaError::Invalid);
		}
		if channels == 2 {
			self.ms_stereo = gb.bit();
		}
		let mut any = false;
		for ch in 0..channels {
			self.channel_coded[ch] = gb.bit();
			any |= self.channel_coded[ch];
		}
		let bsize = flb - self.block_len_bits;
		let bs = bsize as usize;
		if any {
			self.decode_block_coefs(gb, limit, bsize)?;
		}

		let n4 = self.block_len / 2;
		for ch in 0..channels {
			if self.channel_coded[ch] {
				let (output, coefs) = (&mut self.output, &self.coefs[ch]);
				self.imdct[bs].inverse(
					&coefs[..self.block_len],
					&mut output[..2 * self.block_len],
					&mut self.imdct_scratch,
					&mut self.imdct_buf,
				);
			} else if !(self.ms_stereo && ch == 1) {
				self.output.fill(0.0);
			}
			let at = self.frame_len / 2 + self.block_pos - n4;
			self.window(ch, at);
		}
		self.block_pos += self.block_len;
		Ok(self.block_pos >= self.frame_len)
	}

	/// The coded part of `wma_decode_block`, from the total gain to the
	/// mid/side butterflies.
	fn decode_block_coefs(&mut self, gb: &mut BitReader, limit: usize, bsize: u32) -> Res<()> {
		let channels = self.channels;
		let bs = bsize as usize;
		let mut total_gain: i32 = 1;
		loop {
			if limit.saturating_sub(gb.pos()) < 7 {
				return Err(WmaError::Invalid);
			}
			let a = gb.bits(7) as i32;
			total_gain += a;
			if a != 127 {
				break;
			}
		}
		let coef_nb_bits = match total_gain {
			g if g < 15 => 13,
			g if g < 32 => 12,
			g if g < 40 => 11,
			g if g < 45 => 10,
			_ => 9,
		};
		let n = self.coefs_end[bs] - self.coefs_start;
		let mut nb_coefs = [n; MAX_CHANNELS];

		if self.use_noise_coding {
			let nh = self.exponent_high_sizes[bs];
			for ch in 0..channels {
				if self.channel_coded[ch] {
					for i in 0..nh {
						let a = gb.bit();
						self.high_band_coded[ch][i] = a;
						if a {
							nb_coefs[ch] -= self.exponent_high_bands[bs][i];
						}
					}
				}
			}
			let hgain = &vlcs().hgain;
			for ch in 0..channels {
				if self.channel_coded[ch] {
					let mut val: Option<i32> = None;
					for i in 0..nh {
						if self.high_band_coded[ch][i] {
							let v = match val {
								None => gb.bits(7) as i32 - 19,
								Some(v) => v.wrapping_add(hgain.decode(gb).map_or(-1, |s| s as i32 - 18)),
							};
							val = Some(v);
							self.high_band_values[ch][i] = v;
						}
					}
				}
			}
		}

		// Exponents may be reused by short blocks.
		if self.block_len_bits == self.frame_len_bits || gb.bit() {
			for ch in 0..channels {
				if self.channel_coded[ch] {
					if self.use_exp_vlc {
						self.decode_exp_vlc(gb, ch)?;
					} else {
						self.decode_exp_lsp(gb, ch);
					}
					self.exponents_bsize[ch] = bsize;
					self.exponents_initialized[ch] = true;
				}
			}
		}
		for ch in 0..channels {
			if self.channel_coded[ch] && !self.exponents_initialized[ch] {
				return Err(WmaError::Invalid);
			}
		}

		for ch in 0..channels {
			if self.channel_coded[ch] {
				// Special tables for the side channel.
				let tindex = usize::from(ch == 1 && self.ms_stereo);
				self.coefs1[ch][..self.block_len].fill(0.0);
				self.run_level_decode(gb, ch, tindex, nb_coefs[ch], coef_nb_bits)?;
			}
			if self.version == 1 && channels >= 2 {
				gb.align();
			}
		}

		let n4 = self.block_len / 2;
		let mut mdct_norm = (1.0 / f64::from(n4 as f32)) as f32;
		if self.version == 1 {
			mdct_norm = (f64::from(mdct_norm) * (n4 as f64).sqrt()) as f32;
		}

		for ch in 0..channels {
			if self.channel_coded[ch] {
				self.compute_coefs(ch, bsize, total_gain, mdct_norm, nb_coefs[ch]);
			}
		}

		if self.ms_stereo && self.channel_coded[1] {
			if !self.channel_coded[0] {
				self.coefs[0][..self.block_len].fill(0.0);
				self.channel_coded[0] = true;
			}
			let (c0, c1) = self.coefs.split_at_mut(1);
			for (a, b) in c0[0][..self.block_len].iter_mut().zip(&mut c1[0][..self.block_len]) {
				let t = *a - *b;
				*a += *b;
				*b = t;
			}
		}
		Ok(())
	}

	/// Dequantised MDCT coefficients for one channel, with noise
	/// substitution.
	fn compute_coefs(
		&mut self,
		ch: usize,
		bsize: u32,
		total_gain: i32,
		mdct_norm: f32,
		nb_coefs: i32,
	) {
		let bs = bsize as usize;
		let esize = self.exponents_bsize[ch];
		let exps = &self.exponents[ch];
		// `exponents[i << bsize >> esize]` relative to a base index.
		let ex = |base: isize, i: isize| -> f32 {
			let at = base + ((i << bsize) >> esize);
			exps.get(at.max(0) as usize).copied().unwrap_or(0.0)
		};
		let mut mult = (exp10(f64::from(total_gain) * 0.05) / f64::from(self.max_exponent[ch])) as f32;
		mult *= mdct_norm;
		let coefs1 = &self.coefs1[ch];
		let coefs = &mut self.coefs[ch];
		let mut c = 0usize;
		let block_len = self.block_len as i32;
		if self.use_noise_coding {
			let noise = &self.noise_table;
			let mut ni = self.noise_index;
			let mut next_noise = || {
				let v = noise[ni];
				ni = (ni + 1) & (NOISE_TAB_SIZE - 1);
				v
			};
			let mult1 = mult;
			for i in 0..self.coefs_start {
				coefs[c] = next_noise() * ex(0, i as isize) * mult1;
				c += 1;
			}
			let n1 = self.exponent_high_sizes[bs];
			let mut exp_power = [0f32; HIGH_BAND_MAX_SIZE];
			let mut last_high_band = 0;
			let mut base = ((self.high_band_start[bs] as isize) << bsize) >> esize;
			for j in 0..n1 {
				let n = self.exponent_high_bands[bs][j] as isize;
				if self.high_band_coded[ch][j] {
					let mut e2: f32 = 0.0;
					for i in 0..n {
						let v = ex(base, i);
						e2 += v * v;
					}
					exp_power[j] = e2 / n as f32;
					last_high_band = j;
				}
				base += (n << bsize) >> esize;
			}
			let mut base = ((self.coefs_start as isize) << bsize) >> esize;
			let mut src = 0usize;
			for j in -1..n1 as isize {
				let n = if j < 0 {
					(self.high_band_start[bs] - self.coefs_start) as isize
				} else {
					self.exponent_high_bands[bs][j as usize] as isize
				};
				if j >= 0 && self.high_band_coded[ch][j as usize] {
					let j = j as usize;
					let mut m = (f64::from(exp_power[j] / exp_power[last_high_band])).sqrt() as f32;
					m = (f64::from(m) * exp10(f64::from(self.high_band_values[ch][j]) * 0.05)) as f32;
					m /= self.max_exponent[ch] * self.noise_mult;
					m *= mdct_norm;
					for i in 0..n {
						let nz = next_noise();
						if let Some(slot) = coefs.get_mut(c) {
							*slot = nz * ex(base, i) * m;
						}
						c += 1;
					}
				} else {
					for i in 0..n {
						let nz = next_noise();
						let q = coefs1.get(src).copied().unwrap_or(0.0);
						src += 1;
						if let Some(slot) = coefs.get_mut(c) {
							*slot = (q + nz) * ex(base, i) * mult;
						}
						c += 1;
					}
				}
				base += (n << bsize) >> esize;
			}
			let n = block_len - self.coefs_end[bs];
			let m = mult * ex(base, -1);
			for _ in 0..n {
				if let Some(slot) = coefs.get_mut(c) {
					*slot = next_noise() * m;
				}
				c += 1;
			}
			self.noise_index = ni;
		} else {
			for _ in 0..self.coefs_start {
				coefs[c] = 0.0;
				c += 1;
			}
			for i in 0..nb_coefs.max(0) as usize {
				if let Some(slot) = coefs.get_mut(c) {
					*slot = coefs1[i] * ex(0, i as isize) * mult;
				}
				c += 1;
			}
			for _ in 0..(block_len - self.coefs_end[bs]).max(0) {
				if let Some(slot) = coefs.get_mut(c) {
					*slot = 0.0;
				}
				c += 1;
			}
		}
	}

	/// `wma_decode_frame`: appends `frame_len` samples per channel.
	fn decode_frame(&mut self, gb: &mut BitReader, limit: usize, out: &mut Planes) -> Res<()> {
		self.block_pos = 0;
		while !self.decode_block(gb, limit)? {}
		let fl = self.frame_len;
		for (ch, plane) in out.iter_mut().enumerate() {
			plane.extend_from_slice(&self.frame_out[ch][..fl]);
			self.frame_out[ch].copy_within(fl..2 * fl, 0);
		}
		Ok(())
	}

	/// `wma_decode_superframe` for one `block_align`-sized packet.
	/// Returns the decoded planes (possibly empty).
	pub fn decode_superframe(&mut self, buf: &[u8]) -> Res<Planes> {
		self.eof_done = false;
		let mut out: Planes = vec![Vec::new(); self.channels];
		let res = self.superframe(buf, &mut out);
		if res.is_err() {
			// The bit reservoir is reset after an error.
			self.last_superframe_len = 0;
		}
		res?;
		Ok(self.apply_skip(out))
	}

	fn superframe(&mut self, buf: &[u8], out: &mut Planes) -> Res<()> {
		let buf_size = buf.len();
		let mut gb = BitReader::new(buf);
		if !self.use_bit_reservoir {
			return self.decode_frame(&mut gb, buf_size * 8, out);
		}
		gb.skip(4); // superframe index
		let nb_frames = gb.bits(4) as i32 - i32::from(self.last_superframe_len <= 0);
		if nb_frames <= 0 {
			if nb_frames < 0 || gb.bits_left() <= 8 {
				return Err(WmaError::Invalid);
			}
			// The whole packet continues the previous frame.
			if self.last_superframe_len + buf_size as i64 - 1 > MAX_CODED_SUPERFRAME_SIZE as i64 {
				return Err(WmaError::Invalid);
			}
			self.last_superframe.resize(self.last_superframe_len.max(0) as usize, 0);
			for _ in 0..buf_size - 1 {
				self.last_superframe.push(gb.bits(8) as u8);
			}
			// FFmpeg adds bits here although the length is in bytes.
			self.last_superframe_len += 8 * buf_size as i64 - 8;
			return Ok(());
		}
		let mut nb_frames = nb_frames;
		let bit_offset = gb.bits(self.byte_offset_bits + 3) as usize;
		if bit_offset > gb.bits_left() {
			return Err(WmaError::Invalid);
		}
		if self.last_superframe_len > 0 {
			// The first frame started in the previous superframe.
			let len = self.last_superframe_len as usize;
			if len + bit_offset.div_ceil(8) > MAX_CODED_SUPERFRAME_SIZE {
				return Err(WmaError::Invalid);
			}
			let mut sf = std::mem::take(&mut self.last_superframe);
			sf.resize(len, 0);
			let mut rem = bit_offset;
			while rem > 7 {
				sf.push(gb.bits(8) as u8);
				rem -= 8;
			}
			if rem > 0 {
				sf.push((gb.bits(rem as u32) << (8 - rem)) as u8);
			}
			let res = {
				let mut fgb = BitReader::new(&sf);
				fgb.skip(self.last_bitoffset);
				self.decode_frame(&mut fgb, len * 8 + bit_offset, out)
			};
			self.last_superframe = sf;
			res?;
			nb_frames -= 1;
		}
		let start = bit_offset + 4 + 4 + self.byte_offset_bits as usize + 3;
		if start >= MAX_CODED_SUPERFRAME_SIZE * 8 || start > buf_size * 8 {
			return Err(WmaError::Invalid);
		}
		let tail = &buf[start >> 3..];
		let mut gb = BitReader::new(tail);
		gb.skip(start & 7);
		self.reset_block_lengths = true;
		for _ in 0..nb_frames {
			self.decode_frame(&mut gb, tail.len() * 8, out)?;
		}
		// Keep the rest of the packet for the next superframe.
		let pos = gb.pos() + (start & !7);
		self.last_bitoffset = pos & 7;
		let pos = pos >> 3;
		let len = buf_size as i64 - pos as i64;
		if !(0..=MAX_CODED_SUPERFRAME_SIZE as i64).contains(&len) {
			return Err(WmaError::Invalid);
		}
		self.last_superframe_len = len;
		self.last_superframe.clear();
		self.last_superframe.extend_from_slice(&buf[pos..]);
		Ok(())
	}

	fn apply_skip(&mut self, mut out: Planes) -> Planes {
		let n = out.first().map_or(0, Vec::len);
		let drop = self.skip.min(n);
		if drop > 0 {
			for p in &mut out {
				p.drain(..drop);
			}
			self.skip -= drop;
		}
		out
	}

	/// End of stream: the last half-overlapped frame (FFmpeg's empty-packet
	/// drain), once.
	pub fn drain(&mut self) -> Option<Planes> {
		if self.eof_done {
			return None;
		}
		self.eof_done = true;
		self.last_superframe_len = 0;
		let fl = self.frame_len;
		let out: Planes = (0..self.channels).map(|ch| self.frame_out[ch][..fl].to_vec()).collect();
		let out = self.apply_skip(out);
		(!out[0].is_empty()).then_some(out)
	}

	/// `flush`: forget the bit reservoir (after a seek).
	pub fn reset(&mut self) {
		self.last_bitoffset = 0;
		self.last_superframe_len = 0;
		self.eof_done = false;
		self.skip = self.frame_len * 2;
	}
}
