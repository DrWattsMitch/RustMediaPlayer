//! DTS Coherent Acoustics core decoding: FFmpeg's `dca_core.c` primary
//! channel set with its fixed-point synthesis (`ff_dca_core_filter_fixed`,
//! `dcadct.c`, `synth_filter.c`), the path FFmpeg takes with
//! `-flags +bitexact` and for DTS-HD lossless. All arithmetic is integer,
//! so the output is bit-exact with FFmpeg's on every platform.
//!
//! Not decoded, as with FFmpeg's `-core_only 1`: the core substream
//! extensions (XCH 6.1, X96, XXCH, XBR) and the DTS-HD extension
//! substream (XLL lossless, LBR). Their presence does not stop the core
//! from decoding.

// The decoder mirrors the specification's per-channel, per-band arrays.
#![allow(clippy::needless_range_loop)]

use std::sync::OnceLock;

use super::tables::*;
use crate::codecs::bitstream::BitReader;
use crate::codecs::bitstream::{Code, Vlc};

pub const SUBBANDS: usize = 32;
/// Primary channels of the core (audio modes 0-9).
pub const MAX_CHANNELS: usize = 5;
const SUBFRAMES: usize = 16;
const SUBBAND_SAMPLES: usize = 8;
const PCMBLOCK_SAMPLES: usize = 32;
const LFE_HISTORY: usize = 8;
const ABITS_MAX: i32 = 26;
/// `lfe_present` value for 128x interpolation (2 is 64x).
const LFE_FLAG_128: u8 = 1;
const ADPCM_COEFFS: usize = 4;
const CODE_BOOKS: usize = 10;

/// Speaker positions (FFmpeg's `DCA_SPEAKER_*`).
pub mod speaker {
	pub const C: usize = 0;
	pub const L: usize = 1;
	pub const R: usize = 2;
	pub const LS: usize = 3;
	pub const RS: usize = 4;
	pub const LFE: usize = 5;
	pub const CS: usize = 6;
}

/// Primary channel → speaker, per audio mode.
const PRM_CH_TO_SPKR: [[usize; 5]; 10] = {
	use speaker::*;
	[
		[C, 0, 0, 0, 0],
		[L, R, 0, 0, 0],
		[L, R, 0, 0, 0],
		[L, R, 0, 0, 0],
		[L, R, 0, 0, 0],
		[C, L, R, 0, 0],
		[L, R, CS, 0, 0],
		[C, L, R, CS, 0],
		[L, R, LS, RS, 0],
		[C, L, R, LS, RS],
	]
};

const AMODE_STEREO_SUMDIFF: u8 = 3;
const AMODE_2F2R: u8 = 8;

const BLOCK_CODE_NBITS: [u32; 7] = [7, 10, 12, 13, 15, 17, 19];

/// Output order (FFmpeg's native WAV order for the core speakers): L, R,
/// C, LFE, Cs (back centre), Ls, Rs (side).
const OUTPUT_ORDER: [usize; 7] =
	[speaker::L, speaker::R, speaker::C, speaker::LFE, speaker::CS, speaker::LS, speaker::RS];

#[inline]
fn norm(a: i64, bits: u32) -> i32 {
	((a + (1i64 << (bits - 1))) >> bits) as i32
}

#[inline]
fn mul(a: i32, b: i32, bits: u32) -> i32 {
	norm(i64::from(a) * i64::from(b), bits)
}

#[inline]
fn clip23(a: i32) -> i32 {
	a.clamp(-(1 << 23), (1 << 23) - 1)
}

struct Vlcs {
	/// `[book][select]`
	quant_index: Vec<Vec<Vlc>>,
	bit_allocation: Vec<Vlc>,
	scale_factor: Vec<Vlc>,
	transition_mode: Vec<Vlc>,
}

fn vlcs() -> &'static Vlcs {
	static V: OnceLock<Vlcs> = OnceLock::new();
	V.get_or_init(|| {
		let mut at = 0;
		let mut next = |n: usize, offset: i32, bits: u32| {
			let mut acc: u64 = 0;
			let mut codes = Vec::with_capacity(n);
			for &(sym, len) in &VLC_SRC[at..at + n] {
				let shift = 32 - u32::from(len);
				codes.push(Code {
					code: (acc >> shift) as u32,
					len,
					symbol: (i32::from(sym) + offset) as u32,
				});
				acc += 1u64 << shift;
			}
			at += n;
			Vlc::new(&codes, bits).expect("valid DTS huffman table")
		};
		let mut quant_index = Vec::with_capacity(CODE_BOOKS);
		for book in 0..CODE_BOOKS {
			let group = (0..usize::from(QUANT_INDEX_GROUP_SIZE[book]))
				.map(|sel| {
					next(
						usize::from(BITALLOC_SIZES[book]),
						i32::from(BITALLOC_OFFSETS[book]),
						u32::from(BITALLOC_MAXBITS[book][sel]),
					)
				})
				.collect();
			quant_index.push(group);
		}
		let bit_allocation = (0..5).map(|i| next(12, 1, u32::from(BITALLOC_12_VLC_BITS[i]))).collect();
		let scale_factor = (0..5).map(|_| next(129, -64, 9)).collect();
		let transition_mode = (0..4).map(|_| next(4, 0, 3)).collect();
		Vlcs { quant_index, bit_allocation, scale_factor, transition_mode }
	})
}

fn read_vlc(gb: &mut BitReader, vlc: &Vlc) -> Option<i32> {
	vlc.decode(gb).map(|s| s as i32)
}

/// Why a frame could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreError {
	Header,
	/// Audio modes above 9 (user-defined layouts) and LFE interpolation
	/// by 128, which FFmpeg's fixed-point path does not support either.
	Unsupported,
	Invalid,
}

/// Fields of the frame header the decoder uses.
struct Frame {
	crc_present: bool,
	npcmblocks: usize,
	audio_mode: u8,
	sample_rate: u32,
	bit_rate: u32,
	drc_present: bool,
	sync_ssf: bool,
	lfe_present: u8,
	predictor_history: bool,
	filter_perfect: bool,
	sumdiff_front: bool,
	sumdiff_surround: bool,
}

/// One decoded core frame: samples per speaker, already in output order.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
	pub sample_rate: u32,
	/// 24-bit samples, one plane per output channel.
	pub planes: Vec<Vec<i32>>,
}

/// Per-primary-channel side information for the current frame.
#[derive(Clone)]
struct Channel {
	nsubbands: usize,
	subband_vq_start: usize,
	joint_intensity_index: usize,
	transition_mode_sel: usize,
	scale_factor_sel: usize,
	bit_allocation_sel: usize,
	quant_index_sel: [u8; CODE_BOOKS],
	scale_factor_adj: [i32; CODE_BOOKS],
	prediction_mode: [bool; SUBBANDS],
	prediction_vq_index: [u16; SUBBANDS],
	bit_allocation: [i32; SUBBANDS],
	transition_mode: [[u8; SUBBANDS]; SUBFRAMES],
	scale_factors: [[i32; 2]; SUBBANDS],
	joint_scale_sel: usize,
	joint_scale_factors: [i32; SUBBANDS],
}

impl Default for Channel {
	fn default() -> Self {
		Self {
			nsubbands: 0,
			subband_vq_start: 0,
			joint_intensity_index: 0,
			transition_mode_sel: 0,
			scale_factor_sel: 0,
			bit_allocation_sel: 0,
			quant_index_sel: [0; CODE_BOOKS],
			scale_factor_adj: [0; CODE_BOOKS],
			prediction_mode: [false; SUBBANDS],
			prediction_vq_index: [0; SUBBANDS],
			bit_allocation: [0; SUBBANDS],
			transition_mode: [[0; SUBBANDS]; SUBFRAMES],
			scale_factors: [[0; 2]; SUBBANDS],
			joint_scale_sel: 0,
			joint_scale_factors: [0; SUBBANDS],
		}
	}
}

/// QMF synthesis history of one channel.
#[derive(Clone)]
struct Synth {
	hist1: Box<[i32; 512]>,
	hist2: [i32; 32],
	offset: usize,
}

impl Default for Synth {
	fn default() -> Self {
		Self { hist1: Box::new([0; 512]), hist2: [0; 32], offset: 0 }
	}
}

/// Decoder state carried between frames: ADPCM and LFE history, the
/// subband samples of bands that go inactive, and filter bank history.
#[derive(Clone)]
pub struct CoreDecoder {
	channels: Vec<Channel>,
	/// `[channel][band]`: `ADPCM_COEFFS` history samples then the frame's
	/// `npcmblocks` subband samples.
	subband_samples: Vec<Vec<Vec<i32>>>,
	/// `LFE_HISTORY` history samples then the frame's LFE samples.
	lfe_samples: Vec<i32>,
	synth: Vec<Synth>,
	/// Block count the sample buffers are laid out for.
	npcmblocks: usize,
	nsubsubframes: [usize; SUBFRAMES],
}

impl Default for CoreDecoder {
	fn default() -> Self {
		Self::new()
	}
}

impl CoreDecoder {
	pub fn new() -> Self {
		Self {
			channels: vec![Channel::default(); MAX_CHANNELS],
			subband_samples: vec![vec![Vec::new(); SUBBANDS]; MAX_CHANNELS],
			lfe_samples: vec![0; LFE_HISTORY],
			synth: vec![Synth::default(); MAX_CHANNELS],
			npcmblocks: 0,
			nsubsubframes: [0; SUBFRAMES],
		}
	}

	/// Forgets all history (after a seek).
	pub fn reset(&mut self) {
		*self = Self::new();
	}

	/// Decodes one core frame from big-endian 16-bit data (converted from
	/// any other packing by the caller).
	pub fn decode(&mut self, data: &[u8]) -> Result<DecodedFrame, CoreError> {
		let mut gb = BitReader::new(data);
		let frame = parse_frame_header(&mut gb)?;
		self.alloc(&frame);
		self.parse_frame_data(&mut gb, &frame)?;
		self.filter(&frame)
	}

	/// Lays the sample buffers out for the frame's block count. FFmpeg
	/// reallocates (losing history) only when the buffer grows; a change
	/// of block count mid-stream is rare enough that clearing is fine.
	fn alloc(&mut self, frame: &Frame) {
		if self.npcmblocks != frame.npcmblocks {
			for ch in &mut self.subband_samples {
				for band in ch.iter_mut() {
					*band = vec![0; ADPCM_COEFFS + frame.npcmblocks];
				}
			}
			self.lfe_samples = vec![0; LFE_HISTORY + frame.npcmblocks / 2];
			self.npcmblocks = frame.npcmblocks;
		}
		if !frame.predictor_history {
			for ch in &mut self.subband_samples {
				for band in ch.iter_mut() {
					band[..ADPCM_COEFFS].fill(0);
				}
			}
		}
	}

	fn nchannels(frame: &Frame) -> usize {
		usize::from(super::header::AMODE_CHANNELS[usize::from(frame.audio_mode)])
	}

	// 5.3.2 - Primary audio coding header
	fn parse_coding_header(&mut self, gb: &mut BitReader, frame: &Frame) -> Result<usize, CoreError> {
		let nsubframes = gb.bits(4) as usize + 1;
		let nchannels = gb.bits(3) as usize + 1;
		if nchannels != Self::nchannels(frame) {
			return Err(CoreError::Invalid);
		}
		let chans = &mut self.channels[..nchannels];
		for c in chans.iter_mut() {
			c.nsubbands = gb.bits(5) as usize + 2;
			if c.nsubbands > SUBBANDS {
				return Err(CoreError::Invalid);
			}
		}
		for c in chans.iter_mut() {
			c.subband_vq_start = gb.bits(5) as usize + 1;
		}
		for c in chans.iter_mut() {
			let n = gb.bits(3) as usize;
			if n > nchannels {
				return Err(CoreError::Invalid);
			}
			c.joint_intensity_index = n;
		}
		for c in chans.iter_mut() {
			c.transition_mode_sel = gb.bits(2) as usize;
		}
		for c in chans.iter_mut() {
			c.scale_factor_sel = gb.bits(3) as usize;
			if c.scale_factor_sel == 7 {
				return Err(CoreError::Invalid);
			}
		}
		for c in chans.iter_mut() {
			c.bit_allocation_sel = gb.bits(3) as usize;
			if c.bit_allocation_sel == 7 {
				return Err(CoreError::Invalid);
			}
		}
		for n in 0..CODE_BOOKS {
			for c in chans.iter_mut() {
				c.quant_index_sel[n] = gb.bits(u32::from(QUANT_INDEX_SEL_NBITS[n])) as u8;
			}
		}
		for n in 0..CODE_BOOKS {
			for c in chans.iter_mut() {
				if c.quant_index_sel[n] < QUANT_INDEX_GROUP_SIZE[n] {
					c.scale_factor_adj[n] = SCALE_FACTOR_ADJ[gb.bits(2) as usize];
				}
			}
		}
		if frame.crc_present {
			gb.skip(16);
		}
		if gb.overrun() {
			return Err(CoreError::Invalid);
		}
		Ok(nsubframes)
	}

	// 5.4.1 - Primary audio coding side information
	fn parse_subframe_header(
		&mut self,
		gb: &mut BitReader,
		frame: &Frame,
		sf: usize,
	) -> Result<(), CoreError> {
		let v = vlcs();
		let nchannels = Self::nchannels(frame);
		self.nsubsubframes[sf] = gb.bits(2) as usize + 1;
		gb.skip(3);
		let nssf = self.nsubsubframes[sf];
		let chans = &mut self.channels[..nchannels];
		for c in chans.iter_mut() {
			for band in 0..c.nsubbands {
				c.prediction_mode[band] = gb.bit();
			}
		}
		for c in chans.iter_mut() {
			for band in 0..c.nsubbands {
				if c.prediction_mode[band] {
					c.prediction_vq_index[band] = gb.bits(12) as u16;
				}
			}
		}
		for c in chans.iter_mut() {
			let sel = c.bit_allocation_sel;
			for band in 0..c.subband_vq_start.min(SUBBANDS) {
				let abits = if sel < 5 {
					read_vlc(gb, &v.bit_allocation[sel]).ok_or(CoreError::Invalid)?
				} else {
					gb.bits(sel as u32 - 1) as i32
				};
				if abits > ABITS_MAX {
					return Err(CoreError::Invalid);
				}
				c.bit_allocation[band] = abits;
			}
		}
		for c in chans.iter_mut() {
			c.transition_mode[sf] = [0; SUBBANDS];
			if nssf > 1 {
				let sel = c.transition_mode_sel;
				for band in 0..c.subband_vq_start.min(SUBBANDS) {
					if c.bit_allocation[band] != 0 {
						c.transition_mode[sf][band] =
							read_vlc(gb, &v.transition_mode[sel]).ok_or(CoreError::Invalid)? as u8;
					}
				}
			}
		}
		for c in chans.iter_mut() {
			let sel = c.scale_factor_sel;
			let mut scale_index = 0;
			let vq_start = c.subband_vq_start.min(SUBBANDS);
			for band in 0..vq_start {
				if c.bit_allocation[band] != 0 {
					c.scale_factors[band][0] = parse_scale(gb, &mut scale_index, sel, v)?;
					if c.transition_mode[sf][band] != 0 {
						c.scale_factors[band][1] = parse_scale(gb, &mut scale_index, sel, v)?;
					}
				} else {
					c.scale_factors[band][0] = 0;
				}
			}
			for band in vq_start..c.nsubbands {
				c.scale_factors[band][0] = parse_scale(gb, &mut scale_index, sel, v)?;
			}
		}
		for c in chans.iter_mut() {
			if c.joint_intensity_index != 0 {
				c.joint_scale_sel = gb.bits(3) as usize;
				if c.joint_scale_sel == 7 {
					return Err(CoreError::Invalid);
				}
			}
		}
		for ch in 0..nchannels {
			let Some(src_ch) = self.channels[ch].joint_intensity_index.checked_sub(1) else {
				continue;
			};
			let src_bands = self.channels[src_ch].nsubbands;
			let c = &mut self.channels[ch];
			for band in c.nsubbands..src_bands {
				c.joint_scale_factors[band] = parse_joint_scale(gb, c.joint_scale_sel, v)?;
			}
		}
		if frame.drc_present {
			gb.skip(8);
		}
		if frame.crc_present {
			gb.skip(16);
		}
		if gb.overrun() {
			return Err(CoreError::Invalid);
		}
		Ok(())
	}

	// 5.5 - Primary audio data arrays
	fn parse_subframe_audio(
		&mut self,
		gb: &mut BitReader,
		frame: &Frame,
		sf: usize,
		sub_pos: &mut usize,
		lfe_pos: &mut usize,
	) -> Result<(), CoreError> {
		let nchannels = Self::nchannels(frame);
		let nssf = self.nsubsubframes[sf];
		let nsamples = nssf * SUBBAND_SAMPLES;
		if *sub_pos + nsamples > frame.npcmblocks {
			return Err(CoreError::Invalid);
		}
		if gb.overrun() {
			return Err(CoreError::Invalid);
		}

		// VQ encoded high-frequency subbands.
		for ch in 0..nchannels {
			let c = &self.channels[ch];
			let mut vq_index = [0usize; SUBBANDS];
			for band in c.subband_vq_start..c.nsubbands {
				vq_index[band] = gb.bits(10) as usize;
			}
			for band in c.subband_vq_start..c.nsubbands {
				let coeff = &HIGH_FREQ_VQ[vq_index[band]];
				let scale = c.scale_factors[band][0];
				let dst = &mut self.subband_samples[ch][band][ADPCM_COEFFS + *sub_pos..];
				for j in 0..nsamples {
					dst[j] = clip23((i32::from(coeff[j]).wrapping_mul(scale) + (1 << 3)) >> 4);
				}
			}
		}

		// Low frequency effects.
		if frame.lfe_present != 0 {
			let nlfesamples = 2 * usize::from(frame.lfe_present) * nssf;
			let mut audio = [0i32; 16];
			for a in audio.iter_mut().take(nlfesamples) {
				*a = gb.signed(8);
			}
			let index = gb.bits(8) as usize;
			let scale = *SCALE_FACTOR_QUANT7.get(index).ok_or(CoreError::Invalid)?;
			// The quantiser step size, 0.035.
			let scale = mul(4_697_620, scale, 23);
			if *lfe_pos + nlfesamples > self.lfe_samples.len() {
				return Err(CoreError::Invalid);
			}
			for n in 0..nlfesamples {
				self.lfe_samples[*lfe_pos + n] = clip23(audio[n].wrapping_mul(scale) >> 4);
			}
			*lfe_pos += nlfesamples;
		}

		// Audio data.
		let v = vlcs();
		let mut ofs = *sub_pos;
		let mut audio = [0i32; SUBBAND_SAMPLES];
		for ssf in 0..nssf {
			for ch in 0..nchannels {
				if gb.overrun() {
					return Err(CoreError::Invalid);
				}
				for band in 0..self.channels[ch].subband_vq_start.min(SUBBANDS) {
					let c = &self.channels[ch];
					let abits = c.bit_allocation[band];
					let huffman = extract_audio(gb, &mut audio, abits, c, v)?;
					let step_size = if frame.bit_rate == 3 {
						LOSSLESS_QUANT[abits as usize]
					} else {
						LOSSY_QUANT[abits as usize]
					};
					let trans_ssf = usize::from(c.transition_mode[sf][band]);
					let mut scale = if trans_ssf == 0 || ssf < trans_ssf {
						c.scale_factors[band][0]
					} else {
						c.scale_factors[band][1]
					};
					if huffman {
						let adj = i64::from(c.scale_factor_adj[abits as usize - 1]);
						scale = clip23(((adj * i64::from(scale)) >> 22) as i32);
					}
					let dst = &mut self.subband_samples[ch][band]
						[ADPCM_COEFFS + ofs..ADPCM_COEFFS + ofs + SUBBAND_SAMPLES];
					dequantize(dst, &audio, step_size, scale);
				}
			}
			// DSYNC
			if (ssf == nssf - 1 || frame.sync_ssf) && gb.bits(16) != 0xFFFF {
				return Err(CoreError::Invalid);
			}
			ofs += SUBBAND_SAMPLES;
		}

		// Inverse ADPCM.
		for ch in 0..nchannels {
			let c = &self.channels[ch];
			for band in 0..c.nsubbands {
				if !c.prediction_mode[band] {
					continue;
				}
				let coeff = &ADPCM_VB[usize::from(c.prediction_vq_index[band])];
				let s = &mut self.subband_samples[ch][band];
				for j in *sub_pos..*sub_pos + nsamples {
					// s[j..j + 4] are the four samples before sample j.
					let mut pred = 0i64;
					for i in 0..ADPCM_COEFFS {
						pred += i64::from(s[j + ADPCM_COEFFS - 1 - i]) * i64::from(coeff[i]);
					}
					let x = clip23(norm(pred, 13));
					let at = j + ADPCM_COEFFS;
					s[at] = clip23(s[at].wrapping_add(x));
				}
			}
		}

		// Joint subband coding.
		for ch in 0..nchannels {
			let Some(src_ch) = self.channels[ch].joint_intensity_index.checked_sub(1) else {
				continue;
			};
			if src_ch == ch {
				continue;
			}
			let (start, end) = (self.channels[ch].nsubbands, self.channels[src_ch].nsubbands);
			for band in start..end {
				let scale = self.channels[ch].joint_scale_factors[band];
				for j in *sub_pos..*sub_pos + nsamples {
					let src = self.subband_samples[src_ch][band][ADPCM_COEFFS + j];
					self.subband_samples[ch][band][ADPCM_COEFFS + j] = clip23(mul(src, scale, 17));
				}
			}
		}

		*sub_pos = ofs;
		Ok(())
	}

	fn parse_frame_data(&mut self, gb: &mut BitReader, frame: &Frame) -> Result<(), CoreError> {
		let nsubframes = self.parse_coding_header(gb, frame)?;
		let (mut sub_pos, mut lfe_pos) = (0, LFE_HISTORY);
		for sf in 0..nsubframes {
			self.parse_subframe_header(gb, frame, sf)?;
			self.parse_subframe_audio(gb, frame, sf, &mut sub_pos, &mut lfe_pos)?;
		}
		let nchannels = Self::nchannels(frame);
		for ch in 0..nchannels {
			let c = &self.channels[ch];
			let mut nsubbands = c.nsubbands;
			if c.joint_intensity_index != 0 {
				nsubbands = nsubbands.max(self.channels[c.joint_intensity_index - 1].nsubbands);
			}
			let n = frame.npcmblocks;
			for (band, s) in self.subband_samples[ch].iter_mut().enumerate() {
				if band < nsubbands {
					// History for the next frame's ADPCM.
					s.copy_within(n..n + ADPCM_COEFFS, 0);
				} else {
					s.fill(0);
				}
			}
		}
		Ok(())
	}

	/// QMF synthesis, LFE interpolation and sum/difference decoding.
	fn filter(&mut self, frame: &Frame) -> Result<DecodedFrame, CoreError> {
		if frame.lfe_present == LFE_FLAG_128 {
			// FFmpeg's fixed-point path refuses 128x LFE interpolation too.
			return Err(CoreError::Unsupported);
		}
		let window: &[i32; 512] =
			if frame.filter_perfect { &FIR_32BANDS_PERFECT } else { &FIR_32BANDS_NONPERFECT };
		let nsamples = frame.npcmblocks * PCMBLOCK_SAMPLES;
		let mut out: [Option<Vec<i32>>; 7] = Default::default();
		let nchannels = Self::nchannels(frame);
		for ch in 0..nchannels {
			let spkr = PRM_CH_TO_SPKR[usize::from(frame.audio_mode)][ch];
			let mut pcm = vec![0i32; nsamples];
			let bands = &self.subband_samples[ch];
			let synth = &mut self.synth[ch];
			let mut input = [0i32; 32];
			for (j, block) in pcm.chunks_exact_mut(32).enumerate() {
				for (i, x) in input.iter_mut().enumerate() {
					*x = bands[i][ADPCM_COEFFS + j];
				}
				synth_filter(synth, window, block, &input);
			}
			out[spkr] = Some(pcm);
		}
		if frame.lfe_present != 0 {
			let nlfe = frame.npcmblocks >> 1;
			let mut pcm = vec![0i32; nsamples];
			for i in 0..nlfe {
				let base = LFE_HISTORY + i;
				let block = &mut pcm[i * 64..i * 64 + 64];
				for j in 0..32 {
					let (mut a, mut b) = (0i64, 0i64);
					for k in 0..8 {
						let s = i64::from(self.lfe_samples[base - k]);
						a += i64::from(LFE_FIR_64[j * 8 + k]) * s;
						b += i64::from(LFE_FIR_64[255 - j * 8 - k]) * s;
					}
					block[j] = clip23(norm(a, 23));
					block[32 + j] = clip23(norm(b, 23));
				}
			}
			for n in (0..LFE_HISTORY).rev() {
				self.lfe_samples[n] = self.lfe_samples[nlfe + n];
			}
			out[speaker::LFE] = Some(pcm);
		}

		// Sum/difference decoding (FFmpeg's `butterflies_fixed`).
		let butterfly = |out: &mut [Option<Vec<i32>>; 7], a: usize, b: usize| {
			let (Some(mut x), Some(mut y)) = (out[a].take(), out[b].take()) else { return };
			for (p, q) in x.iter_mut().zip(y.iter_mut()) {
				let t = p.wrapping_sub(*q);
				*p = p.wrapping_add(*q);
				*q = t;
			}
			out[a] = Some(x);
			out[b] = Some(y);
		};
		if (frame.sumdiff_front && frame.audio_mode > 0) || frame.audio_mode == AMODE_STEREO_SUMDIFF {
			butterfly(&mut out, speaker::L, speaker::R);
		}
		if frame.sumdiff_surround && frame.audio_mode >= AMODE_2F2R {
			butterfly(&mut out, speaker::LS, speaker::RS);
		}

		let planes = OUTPUT_ORDER
			.iter()
			.filter_map(|&s| out[s].take())
			.map(|mut p| {
				for v in &mut p {
					*v = clip23(*v);
				}
				p
			})
			.collect();
		Ok(DecodedFrame { sample_rate: frame.sample_rate, planes })
	}
}

// 5.3.1 - Bit stream header
fn parse_frame_header(gb: &mut BitReader) -> Result<Frame, CoreError> {
	if gb.bits(32) != super::header::SYNC_CORE_BE {
		return Err(CoreError::Header);
	}
	let normal_frame = gb.bit();
	let deficit = gb.bits(5) + 1;
	if deficit != 32 {
		return Err(if normal_frame { CoreError::Header } else { CoreError::Unsupported });
	}
	let crc_present = gb.bit();
	let npcmblocks = gb.bits(7) as usize + 1;
	if npcmblocks & 7 != 0 {
		return Err(CoreError::Header);
	}
	let frame_size = gb.bits(14) + 1;
	if frame_size < 96 {
		return Err(CoreError::Header);
	}
	let audio_mode = gb.bits(6) as u8;
	if audio_mode >= 10 {
		return Err(CoreError::Unsupported);
	}
	let sample_rate = super::header::SAMPLE_RATES[gb.bits(4) as usize];
	if sample_rate == 0 {
		return Err(CoreError::Header);
	}
	let bit_rate = BIT_RATES[gb.bits(5) as usize];
	if gb.bit() {
		return Err(CoreError::Header);
	}
	let drc_present = gb.bit();
	let _ts_present = gb.bit();
	let _aux_present = gb.bit();
	gb.skip(1); // HDCD
	gb.skip(3); // extension audio type
	gb.skip(1); // extension audio present
	let sync_ssf = gb.bit();
	let lfe_present = gb.bits(2) as u8;
	if lfe_present == 3 {
		return Err(CoreError::Header);
	}
	let predictor_history = gb.bit();
	if crc_present {
		gb.skip(16);
	}
	let filter_perfect = gb.bit();
	gb.skip(4 + 2); // encoder revision, copy history
	let pcmr_code = gb.bits(3) as usize;
	if super::header::BITS_PER_SAMPLE[pcmr_code] == 0 {
		return Err(CoreError::Header);
	}
	let sumdiff_front = gb.bit();
	let sumdiff_surround = gb.bit();
	gb.skip(4); // dialog normalisation
	if gb.overrun() {
		return Err(CoreError::Header);
	}
	Ok(Frame {
		crc_present,
		npcmblocks,
		audio_mode,
		sample_rate,
		bit_rate,
		drc_present,
		sync_ssf,
		lfe_present,
		predictor_history,
		filter_perfect,
		sumdiff_front,
		sumdiff_surround,
	})
}

fn parse_scale(
	gb: &mut BitReader,
	scale_index: &mut i32,
	sel: usize,
	v: &Vlcs,
) -> Result<i32, CoreError> {
	let table: &[i32] = if sel > 5 { &SCALE_FACTOR_QUANT7 } else { &SCALE_FACTOR_QUANT6 };
	if sel < 5 {
		*scale_index += read_vlc(gb, &v.scale_factor[sel]).ok_or(CoreError::Invalid)?;
	} else {
		*scale_index = gb.bits(sel as u32 + 1) as i32;
	}
	usize::try_from(*scale_index).ok().and_then(|i| table.get(i)).copied().ok_or(CoreError::Invalid)
}

fn parse_joint_scale(gb: &mut BitReader, sel: usize, v: &Vlcs) -> Result<i32, CoreError> {
	let index = if sel < 5 {
		read_vlc(gb, &v.scale_factor[sel]).ok_or(CoreError::Invalid)?
	} else {
		gb.bits(sel as u32 + 1) as i32
	} + 64;
	usize::try_from(index)
		.ok()
		.and_then(|i| JOINT_SCALE_FACTORS.get(i))
		.copied()
		.ok_or(CoreError::Invalid)
}

/// Reads one band's 8 quantised samples. `true` if they were Huffman
/// coded (the scale factor is then adjusted).
fn extract_audio(
	gb: &mut BitReader,
	audio: &mut [i32; SUBBAND_SAMPLES],
	abits: i32,
	c: &Channel,
	v: &Vlcs,
) -> Result<bool, CoreError> {
	if abits <= 0 {
		*audio = [0; SUBBAND_SAMPLES];
		return Ok(false);
	}
	let book = abits as usize - 1;
	if book < CODE_BOOKS {
		let sel = usize::from(c.quant_index_sel[book]);
		if sel < usize::from(QUANT_INDEX_GROUP_SIZE[book]) {
			let vlc = &v.quant_index[book][sel];
			for a in audio.iter_mut() {
				*a = read_vlc(gb, vlc).ok_or(CoreError::Invalid)?;
			}
			return Ok(true);
		}
		if abits <= 7 {
			let nbits = BLOCK_CODE_NBITS[book];
			let code1 = gb.bits(nbits) as i32;
			let code2 = gb.bits(nbits) as i32;
			let levels = QUANT_LEVELS[abits as usize];
			if decode_block_codes(code1, code2, levels, audio) != 0 {
				return Err(CoreError::Invalid);
			}
			return Ok(false);
		}
	}
	let n = abits as u32 - 3;
	for a in audio.iter_mut() {
		*a = gb.signed(n);
	}
	Ok(false)
}

fn decode_block_codes(mut code1: i32, mut code2: i32, levels: i32, audio: &mut [i32; 8]) -> i32 {
	let offset = (levels - 1) / 2;
	for a in audio.iter_mut().take(4) {
		let div = code1 / levels;
		*a = code1 - div * levels - offset;
		code1 = div;
	}
	for a in audio.iter_mut().skip(4) {
		let div = code2 / levels;
		*a = code2 - div * levels - offset;
		code2 = div;
	}
	code1 | code2
}

/// FFmpeg's `ff_dca_core_dequantize` (non-residual).
fn dequantize(output: &mut [i32], input: &[i32; 8], step_size: i32, scale: i32) {
	let mut step_scale = i64::from(step_size) * i64::from(scale);
	let mut shift = 0u32;
	if step_scale > (1 << 23) {
		shift = (63 - (step_scale >> 23).leading_zeros()) + 1;
		step_scale >>= shift;
	}
	// FFmpeg's `norm__` leaves the value unshifted when `bits <= 0`.
	let bits = 22 - shift as i32;
	for (o, &x) in output.iter_mut().zip(input) {
		// `input * step_scale` is an int64 product in FFmpeg.
		let p = i64::from(x).wrapping_mul(step_scale);
		*o = clip23(if bits > 0 { norm(p, bits as u32) } else { p as i32 });
	}
}

/// One block of 32 subband samples to 32 PCM samples
/// (`synth_filter_fixed`).
fn synth_filter(s: &mut Synth, window: &[i32; 512], out: &mut [i32], input: &[i32; 32]) {
	let off = s.offset;
	let mut half = [0i32; 32];
	imdct_half_32(&mut half, input);
	s.hist1[off..off + 32].copy_from_slice(&half);
	let buf = &s.hist1[..];
	// `buf[off + k]` for k < 512 - off, else `buf[off + k - 512]`.
	let at = |k: usize| -> i64 { i64::from(buf[(off + k) & 511]) };
	for i in 0..16 {
		let mut a = i64::from(s.hist2[i]) << 21;
		let mut b = i64::from(s.hist2[i + 16]) << 21;
		let mut c = 0i64;
		let mut d = 0i64;
		for j in (0..512).step_by(64) {
			a += i64::from(window[i + j]) * at(i + j);
			b += i64::from(window[i + j + 16]) * at(15 - i + j);
			c += i64::from(window[i + j + 32]) * at(16 + i + j);
			d += i64::from(window[i + j + 48]) * at(31 - i + j);
		}
		out[i] = clip23(norm(a, 21));
		out[i + 16] = clip23(norm(b, 21));
		s.hist2[i] = norm(c, 21);
		s.hist2[i + 16] = norm(d, 21);
	}
	s.offset = (off.wrapping_sub(32)) & 511;
}

fn sum_a(input: &[i32], output: &mut [i32], len: usize) {
	for i in 0..len {
		output[i] = input[2 * i].wrapping_add(input[2 * i + 1]);
	}
}

fn sum_b(input: &[i32], output: &mut [i32], len: usize) {
	output[0] = input[0];
	for i in 1..len {
		output[i] = input[2 * i].wrapping_add(input[2 * i - 1]);
	}
}

fn sum_c(input: &[i32], output: &mut [i32], len: usize) {
	for i in 0..len {
		output[i] = input[2 * i];
	}
}

fn sum_d(input: &[i32], output: &mut [i32], len: usize) {
	output[0] = input[1];
	for i in 1..len {
		output[i] = input[2 * i - 1].wrapping_add(input[2 * i + 1]);
	}
}

fn dct_a(input: &[i32], output: &mut [i32]) {
	const COS_MOD: [[i32; 8]; 8] = [
		[8348215, 8027397, 7398092, 6484482, 5321677, 3954362, 2435084, 822227],
		[8027397, 5321677, 822227, -3954362, -7398092, -8348215, -6484482, -2435084],
		[7398092, 822227, -6484482, -8027397, -2435084, 5321677, 8348215, 3954362],
		[6484482, -3954362, -8027397, 822227, 8348215, 2435084, -7398092, -5321677],
		[5321677, -7398092, -2435084, 8348215, -822227, -8027397, 3954362, 6484482],
		[3954362, -8348215, 5321677, 2435084, -8027397, 6484482, 822227, -7398092],
		[2435084, -6484482, 8348215, -7398092, 3954362, 822227, -5321677, 8027397],
		[822227, -2435084, 3954362, -5321677, 6484482, -7398092, 8027397, -8348215],
	];
	for i in 0..8 {
		let mut res = 0i64;
		for j in 0..8 {
			res += i64::from(COS_MOD[i][j]) * i64::from(input[j]);
		}
		output[i] = norm(res, 23);
	}
}

fn dct_b(input: &[i32], output: &mut [i32]) {
	const COS_MOD: [[i32; 7]; 8] = [
		[8227423, 7750063, 6974873, 5931642, 4660461, 3210181, 1636536],
		[6974873, 3210181, -1636536, -5931642, -8227423, -7750063, -4660461],
		[4660461, -3210181, -8227423, -5931642, 1636536, 7750063, 6974873],
		[1636536, -7750063, -4660461, 5931642, 6974873, -3210181, -8227423],
		[-1636536, -7750063, 4660461, 5931642, -6974873, -3210181, 8227423],
		[-4660461, -3210181, 8227423, -5931642, -1636536, 7750063, -6974873],
		[-6974873, 3210181, 1636536, -5931642, 8227423, -7750063, 4660461],
		[-8227423, 7750063, -6974873, 5931642, -4660461, 3210181, -1636536],
	];
	for i in 0..8 {
		let mut res = i64::from(input[0]) << 23;
		for j in 0..7 {
			res += i64::from(COS_MOD[i][j]) * i64::from(input[1 + j]);
		}
		output[i] = norm(res, 23);
	}
}

fn mod_a(input: &[i32], output: &mut [i32]) {
	const COS_MOD: [i32; 16] = [
		4199362, 4240198, 4323885, 4454708, 4639772, 4890013, 5221943, 5660703, -6245623, -7040975,
		-8158494, -9809974, -12450076, -17261920, -28585092, -85479984,
	];
	for i in 0..8 {
		output[i] = mul(COS_MOD[i], input[i].wrapping_add(input[8 + i]), 23);
	}
	for (i, k) in (8..16).zip((0..8).rev()) {
		output[i] = mul(COS_MOD[i], input[k].wrapping_sub(input[8 + k]), 23);
	}
}

fn mod_b(input: &mut [i32], output: &mut [i32]) {
	const COS_MOD: [i32; 8] =
		[4214598, 4383036, 4755871, 5425934, 6611520, 8897610, 14448934, 42791536];
	for i in 0..8 {
		input[8 + i] = mul(COS_MOD[i], input[8 + i], 23);
	}
	for i in 0..8 {
		output[i] = input[i].wrapping_add(input[8 + i]);
	}
	for (i, k) in (8..16).zip((0..8).rev()) {
		output[i] = input[k].wrapping_sub(input[8 + k]);
	}
}

fn mod_c(input: &[i32], output: &mut [i32]) {
	const COS_MOD: [i32; 32] = [
		1048892, 1051425, 1056522, 1064244, 1074689, 1087987, 1104313, 1123884, 1146975, 1173922,
		1205139, 1241133, 1282529, 1330095, 1384791, 1447815, -1520688, -1605358, -1704360, -1821051,
		-1959964, -2127368, -2332183, -2587535, -2913561, -3342802, -3931480, -4785806, -6133390,
		-8566050, -14253820, -42727120,
	];
	for i in 0..16 {
		output[i] = mul(COS_MOD[i], input[i].wrapping_add(input[16 + i]), 23);
	}
	for (i, k) in (16..32).zip((0..16).rev()) {
		output[i] = mul(COS_MOD[i], input[k].wrapping_sub(input[16 + k]), 23);
	}
}

fn clp_v(v: &mut [i32]) {
	for x in v {
		*x = clip23(*x);
	}
}

/// FFmpeg's fixed-point `imdct_half_32` (`dcadct.c`).
fn imdct_half_32(output: &mut [i32; 32], input: &[i32; 32]) {
	let mut buf_a = [0i32; 32];
	let mut buf_b = [0i32; 32];
	let mag = input.iter().fold(0i32, |m, x| m.wrapping_add(x.wrapping_abs()));
	let shift = if mag > 0x40_0000 { 2 } else { 0 };
	let round = if shift > 0 { 1 << (shift - 1) } else { 0 };
	for i in 0..32 {
		buf_a[i] = input[i].wrapping_add(round) >> shift;
	}

	sum_a(&buf_a, &mut buf_b[0..], 16);
	sum_b(&buf_a, &mut buf_b[16..], 16);
	clp_v(&mut buf_b);

	sum_a(&buf_b[0..], &mut buf_a[0..], 8);
	sum_b(&buf_b[0..], &mut buf_a[8..], 8);
	sum_c(&buf_b[16..], &mut buf_a[16..], 8);
	sum_d(&buf_b[16..], &mut buf_a[24..], 8);
	clp_v(&mut buf_a);

	dct_a(&buf_a[0..], &mut buf_b[0..]);
	dct_b(&buf_a[8..], &mut buf_b[8..]);
	dct_b(&buf_a[16..], &mut buf_b[16..]);
	dct_b(&buf_a[24..], &mut buf_b[24..]);
	clp_v(&mut buf_b);

	mod_a(&buf_b[0..], &mut buf_a[0..]);
	{
		let (lo, hi) = buf_b.split_at_mut(16);
		let _ = lo;
		mod_b(hi, &mut buf_a[16..]);
	}
	clp_v(&mut buf_a);

	mod_c(&buf_a, &mut buf_b);

	for x in &mut buf_b {
		*x = clip23(x.wrapping_shl(shift));
	}
	for (i, k) in (0..16).zip((16..32).rev()) {
		output[i] = clip23(buf_b[i].wrapping_sub(buf_b[k]));
		output[16 + i] = clip23(buf_b[i].wrapping_add(buf_b[k]));
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn huffman_tables_build() {
		let v = vlcs();
		assert_eq!(v.quant_index.iter().map(Vec::len).sum::<usize>(), 48);
		assert_eq!(v.scale_factor.len(), 5);
	}

	#[test]
	fn block_codes_round_trip() {
		// Levels 3: offsets -1..1, code = sum (x+1) * 3^n, so digits
		// 1, 2, 0, 1 (base 3, least significant first) are 34.
		let mut audio = [0; 8];
		assert_eq!(decode_block_codes(34, 80, 3, &mut audio), 0);
		assert_eq!(&audio[..4], &[0, 1, -1, 0]);
		assert_eq!(&audio[4..], &[1, 1, 1, 1]);
	}

	#[test]
	fn garbage_is_rejected_without_panicking() {
		let mut dec = CoreDecoder::new();
		let mut data = vec![0x7F, 0xFE, 0x80, 0x01, 0xFC, 0x7F, 0xFF, 0x3F, 0xFF];
		data.extend((0..4000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8));
		for i in 9..data.len() {
			let _ = dec.decode(&data);
			data[i] ^= 0x55;
		}
	}
}
