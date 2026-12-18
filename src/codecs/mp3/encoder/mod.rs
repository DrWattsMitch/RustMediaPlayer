//! MPEG-1 Layer III (MP3) encoder: `-c:a mp3` / `libmp3lame`.
//!
//! The pipeline is ISO/IEC 11172-3's encoder (Annex C), the structure
//! LAME and shine also follow:
//!
//! 1. [`filterbank`]: 32-band polyphase analysis, then an 18-line MDCT per
//!    subband (long blocks), each the exact transpose of RMP's decoder.
//! 2. [`psy`]: allowed noise per scalefactor band (spreading, tonality,
//!    threshold in quiet), and a lowpass by bit rate as in LAME.
//! 3. Joint stereo: a frame is coded mid/side when the channels are
//!    strongly correlated.
//! 4. [`quantize`]: the inner (rate) and outer (noise) loops, exhaustive
//!    Huffman table and region selection.
//! 5. The bit reservoir: granules that need more than the average borrow
//!    bytes left unused by earlier frames (`main_data_begin`, up to 511
//!    bytes), with the share driven by perceptual entropy.
//!
//! Constant bit rate, 32, 44.1 and 48 kHz, mono or stereo. Not implemented
//! (quality tunings rather than format features): short blocks (so sharp
//! transients can pre-echo at low rates), intensity stereo, scalefactor
//! reuse (`scfsi`), VBR, and the MPEG-2/2.5 low sample rates.
//!
//! Gapless: the filterbank transposes reproduce input sample `n` as output
//! sample `n`, but a correct first granule needs [`ENCODER_DELAY`] samples
//! of silence before the signal (the decoder starts with an empty IMDCT
//! overlap). The stream's `encoder_delay` says so, and the MP3 muxer turns
//! it into a LAME tag (delay - 529, as LAME counts) that RMP, FFmpeg and
//! other players use to trim the output.

#![allow(clippy::needless_range_loop)]

mod filterbank;
mod huffman;
mod psy;
mod quantize;

use std::collections::VecDeque;

use filterbank::{Filterbank, change_sign, unalias};
use huffman::Tables;
use psy::{BANDS, Psy, perceptual_entropy};
use quantize::{Coding, Quantizer, SF_BANDS};

use crate::codecs::bitstream::BitWriter;
use crate::codecs::mp3::layer3::GRANULE_SIZE;
use crate::codecs::mp3::tables::{LINBITS, SCF_LONG};
use crate::codecs::pcm::convert::for_each_sample;
use crate::core::{
	self, AudioState, Channels, CodecPrivate, CodecState, EncodeOut, Frame, Packet, Parameters,
	SampleFormat, SampleLayout, State, StreamId, Time, TimeBase,
};
use crate::message::{Message, Result};

/// Samples of silence coded before the input (one frame).
pub const ENCODER_DELAY: u32 = 1152;
/// Samples per frame (two granules).
const FRAME: usize = 2 * GRANULE_SIZE;
/// MPEG-1 Layer III bit rates by index (kb/s).
const BITRATES: [u32; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
pub const DEFAULT_BITRATE: u32 = 128_000;
/// Largest `main_data_begin` (9 bits).
const MAX_RESERVOIR: u64 = 511;
/// Largest `part2_3_length` (12 bits).
const MAX_GRANULE_BITS: u32 = 4095;

/// Scalefactor band boundaries for long blocks.
#[derive(Debug, Clone)]
pub struct Bands {
	start: [usize; BANDS + 1],
}

impl Bands {
	pub fn new(sample_rate: u32) -> Self {
		let row = match sample_rate {
			48_000 => 6,
			32_000 => 7,
			_ => 5,
		};
		let mut start = [0usize; BANDS + 1];
		for b in 0..BANDS {
			start[b + 1] = start[b] + usize::from(SCF_LONG[row][b]);
		}
		debug_assert_eq!(start[BANDS], GRANULE_SIZE);
		Self { start }
	}

	/// Lines of band `b`.
	pub fn range(&self, b: usize) -> (usize, usize) {
		(self.start[b], self.start[b + 1])
	}

	/// First line of band `b` (576 past the last band).
	fn start(&self, b: usize) -> usize {
		self.start[b.min(BANDS)]
	}
}

/// Lowpass by bit rate, after LAME's CBR table (stereo kb/s → Hz); mono
/// streams use the entry for twice their rate.
fn lowpass_hz(kbps_per_stereo: u32) -> f32 {
	const TABLE: [(u32, f32); 14] = [
		(32, 5500.0),
		(40, 7000.0),
		(48, 7500.0),
		(56, 10000.0),
		(64, 11000.0),
		(80, 13500.0),
		(96, 15100.0),
		(112, 15600.0),
		(128, 17000.0),
		(160, 17500.0),
		(192, 18600.0),
		(224, 19400.0),
		(256, 19700.0),
		(320, 20500.0),
	];
	let mut prev = TABLE[0];
	for &(k, hz) in &TABLE {
		if kbps_per_stereo <= k {
			if k == prev.0 {
				return hz;
			}
			let t = (kbps_per_stereo - prev.0) as f32 / (k - prev.0) as f32;
			return prev.1 + t * (hz - prev.1);
		}
		prev = (k, hz);
	}
	20500.0
}

/// The analysis side of one channel: input samples to MDCT coefficients.
#[derive(Debug, Clone)]
struct Analysis {
	/// Input (16-bit scale), starting at absolute sample `base`.
	pcm: Vec<f32>,
	base: usize,
	/// Subband samples of the next granule to transform, frequency-inverted.
	current: Option<Box<[f32; GRANULE_SIZE]>>,
	/// Index of that granule.
	granule: usize,
}

impl Analysis {
	fn new() -> Self {
		Self { pcm: vec![0.0; ENCODER_DELAY as usize], base: 0, current: None, granule: 0 }
	}

	/// Samples needed to transform granule `g` (its subbands and the next
	/// granule's).
	fn needed(g: usize) -> usize {
		(g + 1) * GRANULE_SIZE + 17 * 32 + filterbank::TAPS
	}

	fn available(&self) -> usize {
		self.base + self.pcm.len()
	}

	fn subbands(&self, fb: &Filterbank, g: usize) -> Box<[f32; GRANULE_SIZE]> {
		let mut out = Box::new([0f32; GRANULE_SIZE]);
		let mut slot = [0f32; 32];
		for t in 0..18 {
			let at = g * GRANULE_SIZE + t * 32 - self.base;
			fb.analyse_slot(&self.pcm[at..], &mut slot);
			for k in 0..32 {
				out[k * 18 + t] = slot[k];
			}
		}
		change_sign(&mut out[..]);
		out
	}

	/// MDCT coefficients (decoder scale) of the next granule, if enough
	/// input has arrived.
	fn next(&mut self, fb: &Filterbank) -> Option<[f32; GRANULE_SIZE]> {
		let g = self.granule;
		if self.available() < Self::needed(g) {
			return None;
		}
		let cur = match self.current.take() {
			Some(c) => c,
			None => self.subbands(fb, g),
		};
		let next = self.subbands(fb, g + 1);
		let mut xr = [0f32; GRANULE_SIZE];
		for k in 0..32 {
			let r = k * 18..k * 18 + 18;
			fb.mdct(&cur[r.clone()], &next[r.clone()], &mut xr[r]);
		}
		unalias(&mut xr);
		self.current = Some(next);
		self.granule = g + 1;
		// Granule g + 2's slots start at (g + 2) * 576.
		let keep_from = (g + 2) * GRANULE_SIZE;
		if keep_from > self.base {
			let drop = (keep_from - self.base).min(self.pcm.len());
			self.pcm.drain(..drop);
			self.base += drop;
		}
		Some(xr)
	}
}

/// A frame waiting for its main-data slot to be filled by later frames'
/// reservoir use.
#[derive(Debug, Clone)]
struct PendingFrame {
	/// Header and side information.
	head: Vec<u8>,
	/// Position of its main-data slot in the main-data stream.
	slot: u64,
	slot_len: usize,
	index: u64,
}

/// Encoder state for one stream.
#[derive(Debug, Clone)]
pub struct Mp3EncoderState {
	channels: usize,
	sample_rate: u32,
	bitrate_index: u8,
	pub bitrate: u32,
	rate_index: u8,
	lowpass_line: usize,
	bands: Bands,
	psy: Psy,
	analysis: Vec<Analysis>,
	/// Padding accumulator (44.1 kHz frames alternate sizes).
	padding: u32,
	/// Running mean of the perceptual entropy per channel-granule.
	pe_mean: f32,
	/// The main-data stream from absolute position `main_base`.
	main: Vec<u8>,
	main_base: u64,
	/// End of the main data written so far.
	main_end: u64,
	/// Start of the next frame's slot.
	next_slot: u64,
	pending: VecDeque<PendingFrame>,
	frames_coded: u64,
	pub samples_in: u64,
}

impl Mp3EncoderState {
	pub fn new(sample_rate: u32, channels: u8, bitrate: u32) -> Result<Self> {
		let rate_index = match sample_rate {
			44_100 => 0,
			48_000 => 1,
			32_000 => 2,
			_ => {
				return Err(Message::Codec(
					"mp3 encoder: the input must be 32, 44.1 or 48 kHz (use -ar 44100)",
				));
			}
		};
		if !(1..=2).contains(&channels) {
			return Err(Message::Codec("mp3 encoder: codes 1 or 2 channels (use -ac 2)"));
		}
		// Nearest allowed rate.
		let kbps = bitrate / 1000;
		let (bitrate_index, &kbps) = BITRATES
			.iter()
			.enumerate()
			.skip(1)
			.min_by_key(|(_, b)| b.abs_diff(kbps))
			.expect("bit rate table");
		let stereo_kbps = if channels == 1 { kbps * 2 } else { kbps };
		let cutoff = lowpass_hz(stereo_kbps).min(sample_rate as f32 * 0.5);
		let lowpass_line = ((cutoff / (sample_rate as f32 / 1152.0)) as usize).min(GRANULE_SIZE);
		Ok(Self {
			channels: usize::from(channels),
			sample_rate,
			bitrate_index: bitrate_index as u8,
			bitrate: kbps * 1000,
			rate_index,
			lowpass_line,
			bands: Bands::new(sample_rate),
			psy: Psy::new(&Bands::new(sample_rate), sample_rate, measure_full_scale(sample_rate)),
			analysis: vec![Analysis::new(); usize::from(channels)],
			padding: 0,
			pe_mean: 0.0,
			main: Vec::new(),
			main_base: 0,
			main_end: 0,
			next_slot: 0,
			pending: VecDeque::new(),
			frames_coded: 0,
			samples_in: 0,
		})
	}

	fn side_info_len(&self) -> usize {
		if self.channels == 1 { 17 } else { 32 }
	}

	/// Appends interleaved samples in 16-bit scale.
	pub fn push(&mut self, interleaved: &[f32]) {
		let n = interleaved.len() / self.channels;
		for (ch, a) in self.analysis.iter_mut().enumerate() {
			a.pcm.extend(interleaved.chunks_exact(self.channels).map(|s| s[ch]));
		}
		self.samples_in += n as u64;
	}

	fn can_code_frame(&self) -> bool {
		let g = 2 * self.frames_coded as usize + 1;
		self.analysis.iter().all(|a| a.available() >= Analysis::needed(g))
	}

	/// Codes every complete frame; returns finished frames and their index.
	pub fn encode_ready(&mut self) -> Vec<(Vec<u8>, u64)> {
		let mut out = Vec::new();
		while self.can_code_frame() {
			self.code_frame();
			out.extend(self.take_finished(false));
		}
		out
	}

	/// Codes the rest of the input (padded with silence) and returns every
	/// remaining frame.
	pub fn flush(&mut self) -> Vec<(Vec<u8>, u64)> {
		let total = self.samples_in + u64::from(ENCODER_DELAY);
		let frames = total.div_ceil(FRAME as u64);
		let mut out = Vec::new();
		while self.frames_coded < frames {
			let need = Analysis::needed(2 * self.frames_coded as usize + 1);
			for a in &mut self.analysis {
				let missing = need.saturating_sub(a.available());
				a.pcm.extend(std::iter::repeat_n(0.0, missing));
			}
			self.code_frame();
			out.extend(self.take_finished(false));
		}
		out.extend(self.take_finished(true));
		out
	}

	fn frame_bytes(&mut self) -> (usize, bool) {
		let num = 144 * self.bitrate;
		let mut bytes = num / self.sample_rate;
		self.padding += num % self.sample_rate;
		let pad = self.padding >= self.sample_rate;
		if pad {
			self.padding -= self.sample_rate;
			bytes += 1;
		}
		(bytes as usize, pad)
	}

	fn code_frame(&mut self) {
		let fb = Filterbank::get();
		let (frame_bytes, pad) = self.frame_bytes();
		let bands = &self.bands;
		let psy = &self.psy;
		let nch = self.channels;

		// Coefficients in the standard domain (the decoder's are half).
		let mut xr = vec![[0f32; GRANULE_SIZE]; 2 * nch];
		for gr in 0..2 {
			for ch in 0..nch {
				let mut c = self.analysis[ch].next(fb).unwrap_or([0.0; GRANULE_SIZE]);
				for (i, v) in c.iter_mut().enumerate() {
					*v = if i < self.lowpass_line { *v * 2.0 } else { 0.0 };
				}
				xr[gr * nch + ch] = c;
			}
		}
		let mut thr = vec![[0f32; BANDS]; 2 * nch];
		for (t, x) in thr.iter_mut().zip(&xr) {
			*t = psy.analyse(bands, x).0;
		}

		// Mid/side when the channels are strongly correlated.
		let ms = nch == 2 && {
			let (mut em, mut es) = (0f64, 0f64);
			for gr in 0..2 {
				for (l, r) in xr[gr * 2].iter().zip(&xr[gr * 2 + 1]) {
					em += f64::from(l + r).powi(2);
					es += f64::from(l - r).powi(2);
				}
			}
			em.min(es) < 0.35 * em.max(es)
		};
		if ms {
			use std::f32::consts::FRAC_1_SQRT_2;
			for gr in 0..2 {
				let (l, r) = xr.split_at_mut(gr * 2 + 1);
				for (a, b) in l[gr * 2].iter_mut().zip(r[0].iter_mut()) {
					(*a, *b) = ((*a + *b) * FRAC_1_SQRT_2, (*a - *b) * FRAC_1_SQRT_2);
				}
				for b in 0..BANDS {
					let t = thr[gr * 2][b].min(thr[gr * 2 + 1][b]);
					thr[gr * 2][b] = t;
					thr[gr * 2 + 1][b] = t;
				}
			}
		}

		// Bit budget: this frame's slot plus the reservoir.
		let slot_len = frame_bytes - 4 - self.side_info_len();
		let slot = self.next_slot;
		if slot - self.main_end > MAX_RESERVOIR {
			// Bytes nobody can reach any more stay zero (ancillary data).
			self.main_end = slot - MAX_RESERVOIR;
		}
		let reservoir = slot - self.main_end;
		let mut avail = ((reservoir as usize + slot_len) * 8) as i64;
		let n = 2 * nch;
		let mean = (slot_len * 8 / n) as i64;
		// Bits that must be spent for the reservoir not to overflow.
		let mut must_use = ((reservoir as i64 + slot_len as i64 - MAX_RESERVOIR as i64) * 8).max(0);
		let mut codings = Vec::with_capacity(n);
		for (i, (x, t)) in xr.iter().zip(&thr).enumerate() {
			let left = (n - i) as i64;
			let pe = perceptual_entropy(bands, &psy.analyse(bands, x).1, t);
			self.pe_mean = if self.pe_mean == 0.0 { pe.max(1.0) } else { 0.95 * self.pe_mean + 0.05 * pe };
			let ratio = f64::from((pe / self.pe_mean.max(1.0)).clamp(0.5, 2.5));
			// What the rest of the frame doesn't need at its average.
			let surplus = (avail - (left - 1) * mean).max(0);
			let mut target = ((mean as f64 * ratio) as i64).clamp(mean * 3 / 5, mean + surplus * 3 / 5);
			target = target.max(must_use / left);
			let cap = (avail - (left - 1) * (mean / 4)).max(0);
			let max_bits = target.min(cap).min(i64::from(MAX_GRANULE_BITS)).max(0) as u32;
			let coding = if x.iter().all(|&v| v == 0.0) {
				Coding::silent()
			} else {
				Quantizer::new(bands, x).code(t, max_bits)
			};
			let used = i64::from(coding.part2_3());
			avail -= used;
			must_use = (must_use - used).max(0);
			codings.push(coding);
		}

		// Main data continues where the previous frame's ended.
		let mut w = BitWriter::with_capacity(slot_len + reservoir as usize);
		for (c, x) in codings.iter().zip(&xr) {
			write_main_data(&mut w, bands, c, x);
		}
		let data = w.finish();
		debug_assert!(data.len() <= reservoir as usize + slot_len);
		let start = self.main_end;
		let end_needed = (slot + slot_len as u64).max(start + data.len() as u64);
		let len = (end_needed - self.main_base) as usize;
		if self.main.len() < len {
			self.main.resize(len, 0);
		}
		let at = (start - self.main_base) as usize;
		self.main[at..at + data.len()].copy_from_slice(&data);
		self.main_end = start + data.len() as u64;

		// Header and side info.
		let mut h = BitWriter::with_capacity(36);
		h.put(0xFFFB, 16); // sync, MPEG-1, Layer III, no CRC
		h.put(u32::from(self.bitrate_index), 4);
		h.put(u32::from(self.rate_index), 2);
		h.bit(pad);
		h.bit(false); // private
		h.put(if nch == 1 { 3 } else { 1 }, 2); // mono / joint stereo
		h.put(if ms { 2 } else { 0 }, 2);
		h.bit(false); // copyright
		h.bit(true); // original
		h.put(0, 2); // emphasis
		h.put(reservoir as u32, 9);
		h.put(0, if nch == 1 { 5 } else { 3 }); // private bits
		h.put(0, 4 * nch as u32); // scfsi
		for c in &codings {
			let l = &c.layout;
			h.put(c.part2_3(), 12);
			h.put(u32::from(l.big_values), 9);
			h.put(u32::from(c.global_gain), 8);
			h.put(u32::from(c.scalefac_compress), 4);
			h.bit(false); // window switching
			for t in l.table_select {
				h.put(u32::from(t), 5);
			}
			h.put(u32::from(l.region0_count), 4);
			h.put(u32::from(l.region1_count), 3);
			h.bit(c.preflag);
			h.bit(false); // scalefac_scale
			h.bit(l.count1_table);
		}
		let head = h.finish();
		debug_assert_eq!(head.len(), 4 + self.side_info_len());
		self.pending.push_back(PendingFrame { head, slot, slot_len, index: self.frames_coded });
		self.next_slot = slot + slot_len as u64;
		self.frames_coded += 1;
	}

	/// Frames whose slot no later frame can write into (all, at the end).
	fn take_finished(&mut self, all: bool) -> Vec<(Vec<u8>, u64)> {
		let mut out = Vec::new();
		while let Some(f) = self.pending.front() {
			if !all && f.slot + f.slot_len as u64 > self.main_end {
				break;
			}
			let f = self.pending.pop_front().expect("front");
			let at = (f.slot - self.main_base) as usize;
			if self.main.len() < at + f.slot_len {
				self.main.resize(at + f.slot_len, 0);
			}
			let mut bytes = f.head;
			bytes.extend_from_slice(&self.main[at..at + f.slot_len]);
			out.push((bytes, f.index));
			let drop = at + f.slot_len;
			self.main.drain(..drop);
			self.main_base += drop as u64;
		}
		out
	}
}

/// Energy of a full-scale sine over one granule, after the encoder's own
/// analysis (calibrates the threshold in quiet).
fn measure_full_scale(sample_rate: u32) -> f32 {
	let fb = Filterbank::get();
	let mut a = Analysis::new();
	let w = 2.0 * std::f32::consts::PI * 1000.0 / sample_rate as f32;
	a.pcm.extend((0..8 * GRANULE_SIZE).map(|i| 32767.0 * (i as f32 * w).sin()));
	let mut energy = 0f32;
	for g in 0..5 {
		if let Some(xr) = a.next(fb) {
			if g >= 3 {
				energy = energy.max(xr.iter().map(|v| (2.0 * v) * (2.0 * v)).sum());
			}
		}
	}
	energy
}

/// Scalefactors and Huffman data of one channel-granule.
fn write_main_data(w: &mut BitWriter, bands: &Bands, c: &Coding, xr: &[f32; GRANULE_SIZE]) {
	let start = w.bits();
	let (slen1, slen2) = quantize::SLEN[usize::from(c.scalefac_compress)];
	for b in 0..SF_BANDS {
		w.put(u32::from(c.sf[b]), u32::from(if b < 11 { slen1 } else { slen2 }));
	}
	let tables = Tables::get();
	let l = &c.layout;
	let big = usize::from(l.big_values) * 2;
	let r0_end = bands.start(usize::from(l.region0_count) + 1);
	let r1_end = bands.start(usize::from(l.region0_count) + usize::from(l.region1_count) + 2);
	let sign = |k: usize| u32::from(xr[k] < 0.0);
	for k in (0..big).step_by(2) {
		let region = if k < r0_end {
			0
		} else if k < r1_end {
			1
		} else {
			2
		};
		let t = usize::from(l.table_select[region]);
		let Some(table) = tables.pairs[t].as_ref() else {
			debug_assert!(c.ix[k] == 0 && c.ix[k + 1] == 0);
			continue;
		};
		let linbits = u32::from(LINBITS[t]);
		let (x, y) = (c.ix[k], c.ix[k + 1]);
		let clip = |v: i32| if linbits > 0 { v.min(15) } else { v } as usize;
		let (code, len) = table.codes[clip(x)][clip(y)];
		w.put(code, u32::from(len));
		for (v, i) in [(x, k), (y, k + 1)] {
			if linbits > 0 && v >= 15 {
				w.put((v - 15) as u32, linbits);
			}
			if v != 0 {
				w.put(sign(i), 1);
			}
		}
	}
	let quads = &tables.quads[usize::from(l.count1_table)];
	for q in 0..usize::from(l.count1) {
		let k = big + 4 * q;
		let v = &c.ix[k..k + 4];
		let index = (v[0] << 3 | v[1] << 2 | v[2] << 1 | v[3]) as usize;
		let (code, len) = quads[index];
		w.put(code, u32::from(len));
		for (i, &vi) in v.iter().enumerate() {
			if vi != 0 {
				w.put(sign(k + i), 1);
			}
		}
	}
	debug_assert_eq!((w.bits() - start) as u32, c.part2_3());
}

/// MP3 encoder (`-c:a mp3` / `libmp3lame`).
#[derive(Debug, Clone, Copy)]
pub struct Mp3Encoder {
	stream_id: StreamId,
	bitrate: Option<u32>,
}

impl Mp3Encoder {
	pub fn new(stream_id: StreamId) -> Self {
		Self { stream_id, bitrate: None }
	}

	/// `-b:a` (default 128 kb/s; rounded to the nearest MPEG-1 rate).
	pub fn with_bitrate(mut self, bitrate: Option<u32>) -> Self {
		self.bitrate = bitrate.filter(|&b| b > 0);
		self
	}

	fn new_state(&self, parameters: &Parameters) -> Result<Mp3EncoderState> {
		Mp3EncoderState::new(
			parameters.sample_rate.unwrap_or(0),
			parameters.channels.unwrap_or(0),
			self.bitrate.unwrap_or(DEFAULT_BITRATE),
		)
	}

	/// Bit rate the encoder will use (after rounding).
	pub fn bitrate_for(&self, parameters: &Parameters) -> u32 {
		self.new_state(parameters).map_or(0, |s| s.bitrate)
	}

	fn state<'a>(&self, state: &'a mut State) -> Result<&'a mut Mp3EncoderState> {
		let State::Audio(audio) = state else {
			return Err(Message::Codec("mp3 encoder requires an audio state"));
		};
		match &mut audio.private {
			CodecPrivate::Mp3Encoder(enc) => Ok(enc),
			_ => Err(Message::Codec(
				"mp3 encoder: unsupported parameters (32, 44.1 or 48 kHz; 1 or 2 channels)",
			)),
		}
	}

	fn packet(&self, data: Vec<u8>, index: u64, enc: &Mp3EncoderState) -> Packet {
		let tb = TimeBase::new(1, enc.sample_rate);
		let n = FRAME as u64;
		let start = index * n;
		// The last packet ends with the input (plus the priming).
		let total = enc.samples_in + u64::from(ENCODER_DELAY);
		let duration = total.saturating_sub(start).clamp(1, n);
		let mut packet = Packet::new(self.stream_id, data);
		packet.pts = Some(Time::new(start, tb));
		packet.dts = packet.pts;
		packet.duration = Some(Time::new(duration, tb));
		packet.keyframe = true;
		packet
	}
}

impl core::Encoder for Mp3Encoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		let enc = self.new_state(parameters).ok();
		State::Audio(AudioState {
			sample_rate: parameters.sample_rate.unwrap_or(44_100),
			channels: Channels::from_count(parameters.channels.unwrap_or(2)),
			format: SampleFormat::F32,
			layout: SampleLayout::Interleaved,
			frame_size: FRAME,
			codec_state: CodecState { extradata: Vec::new(), pts: None, dts: None, last_pts: None },
			samples_consumed: 0,
			samples_produced: 0,
			buffer: Vec::new(),
			private: enc.map_or(CodecPrivate::None, |e| CodecPrivate::Mp3Encoder(Box::new(e))),
		})
	}

	fn encode(&self, state: &mut State, frame: Frame) -> Result<EncodeOut> {
		let Frame::Audio(frame) = frame else {
			return Err(Message::Codec("mp3 encoder requires audio frames"));
		};
		let enc = self.state(state)?;
		if usize::from(frame.channels.count()) != enc.channels {
			return Err(Message::Codec("mp3 encoder: frame channel count does not match the stream"));
		}
		if frame.sample_rate != enc.sample_rate {
			return Err(Message::Codec("mp3 encoder: frame sample rate does not match the stream"));
		}
		let mut samples = Vec::with_capacity(frame.nb_samples * enc.channels);
		for_each_sample(&frame, |s| samples.push((s.to_float() * 32768.0) as f32))?;
		let count = (samples.len() / enc.channels) as u64;
		enc.push(&samples);
		let ready = enc.encode_ready();
		let packets = ready.into_iter().map(|(d, i)| self.packet(d, i, enc)).collect();
		if let State::Audio(audio) = state {
			audio.samples_consumed += count;
		}
		Ok(EncodeOut { value: packets })
	}

	fn flush(&self, state: &mut State) -> Result<EncodeOut> {
		let enc = self.state(state)?;
		let ready = enc.flush();
		let packets = ready.into_iter().map(|(d, i)| self.packet(d, i, enc)).collect();
		Ok(EncodeOut { value: packets })
	}
}

#[cfg(test)]
mod tests;
