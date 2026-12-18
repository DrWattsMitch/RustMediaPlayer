//! Vorbis I encoder: `-c:a vorbis` / `libvorbis`.
//!
//! The structure is FFmpeg's native encoder (`libavcodec/vorbisenc.c`):
//! one long-block mode (2048 samples), a floor 1 curve per channel, a
//! type 2 residue with cascaded lattice VQ books, and square-polar channel
//! coupling for stereo. The setup header is generated, not copied: posts,
//! partitions and codebooks are RMP's own (see [`books`]).
//!
//! Per block:
//!
//! 1. MDCT of the windowed block, the transpose of the decoder's inverse.
//! 2. Floor: the allowed quantisation step at each post, from the
//!    smoothed spectrum with masking spread across Bark bands, a
//!    signal-to-noise target set by the quality, and the threshold in
//!    quiet; coded as floor 1 corrections, posts within one step of their
//!    prediction left implicit.
//! 3. Residue: spectrum / floor, rounded (with a small dead zone), coupled
//!    losslessly (libvorbis' `_vp_couple`), and coded per 32-value
//!    partition with the cheapest class that holds its largest value.
//!
//! Rate: `-q:a` (0-10, default 3) is the quality, as in libvorbis; `-b:a`
//! turns on an average-bit-rate loop that moves the noise target. Not
//! implemented (quality tunings): short blocks for transients, noise
//! normalisation and point stereo, trained codebooks.
//!
//! Timing: the first packet primes the decoder and outputs nothing, the
//! next ones 1024 samples each, aligned with the input (no delay); the last
//! packet's duration is trimmed to the input length (Ogg end granule).

#![allow(clippy::needless_range_loop)]

mod books;

use books::{Book, Writer};

use super::CHANNEL_ORDER;
use super::floor::{Floor, FloorData, render_point};
use super::setup::{Identification, Setup};
use crate::codecs::dsp::fft::Complex;
use crate::codecs::dsp::mdct::Mdct;
use crate::codecs::pcm::convert::for_each_sample;
use crate::core::{
	self, AudioState, Channels, CodecPrivate, CodecState, EncodeOut, Frame, Packet, Parameters,
	SampleFormat, SampleLayout, State, StreamId, Time, TimeBase,
};
use crate::message::{Message, Result};

const BLOCK: usize = 2048;
const HALF: usize = BLOCK / 2;
/// Floor 1 multiplier 2: Y values 0..128.
const RANGE: i32 = 128;
/// Inner post positions; with 0 and 1024 they make the floor's 34 posts.
const POSTS: [i32; 32] = [
	1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224,
	256, 320, 384, 448, 512, 640, 768,
];
const PARTITION: usize = 32;
/// Residue classes: largest value each holds.
const CLASS_MAX: [i32; 7] = [0, 1, 2, 4, 8, 127, 1912];
pub const DEFAULT_QUALITY: f32 = 3.0;

/// Book indices in the setup header.
const BOOK_FLOOR: usize = 0;
const BOOK_CLASS: usize = 1;
const BOOK_1: usize = 2;
const BOOK_2: usize = 3;
const BOOK_4: usize = 4;
const BOOK_8: usize = 5;
const BOOK_17: usize = 6;
const BOOK_255: usize = 7;

/// Books of each class's cascade passes.
const CASCADE: [&[usize]; 7] = [
	&[],
	&[BOOK_1],
	&[BOOK_2],
	&[BOOK_4],
	&[BOOK_8],
	&[BOOK_17, BOOK_8],
	&[BOOK_255, BOOK_17, BOOK_8],
];

fn make_books() -> Vec<Book> {
	let lap = |l: f64| move |v: i32| (-l * f64::from(v.abs())).exp();
	vec![
		// Floor corrections: mostly none (posts within a step of their
		// prediction), then geometric in size.
		Book::scalar(
			&(0..RANGE).map(|v| if v == 0 { 3.0 } else { 0.75f64.powi((v + 1) / 2) }).collect::<Vec<_>>(),
		),
		{
			let prior = [0.30, 0.25, 0.15, 0.12, 0.10, 0.06, 0.02];
			let w: Vec<f64> = (0..49).map(|e| prior[e / 7] * prior[e % 7]).collect();
			Book::scalar(&w).with_dimensions(2)
		},
		Book::lattice(4, -1, 1, 3, lap(1.6)),
		Book::lattice(4, -2, 1, 5, lap(0.9)),
		Book::lattice(2, -4, 1, 9, lap(0.6)),
		Book::lattice(2, -8, 1, 17, lap(0.3)),
		Book::lattice(2, -119, 17, 15, |v| lap(0.5)(v / 17)),
		Book::lattice(2, -1785, 255, 15, |v| lap(0.7)(v / 255)),
	]
}

impl Book {
	/// A scalar book whose entries the decoder reads as `dimensions`-word
	/// class numbers (no lookup table).
	fn with_dimensions(mut self, dimensions: usize) -> Self {
		self.dimensions = dimensions;
		self
	}
}

/// Floor posts in coding order: 0, 1024, then the inner posts by
/// recursive bisection (each coded between already-coded neighbours).
fn post_order() -> Vec<i32> {
	fn bisect(sorted: &[i32], out: &mut Vec<i32>) {
		if sorted.is_empty() {
			return;
		}
		let mid = sorted.len() / 2;
		out.push(sorted[mid]);
		bisect(&sorted[..mid], out);
		bisect(&sorted[mid + 1..], out);
	}
	let mut out = vec![0, HALF as i32];
	bisect(&POSTS, &mut out);
	out
}

/// Terhardt's threshold in quiet (dB SPL).
fn ath_db(f_hz: f32) -> f32 {
	let f = (f_hz / 1000.0).clamp(0.02, 20.0);
	(3.64 * f.powf(-0.8) - 6.5 * (-0.6 * (f - 3.3) * (f - 3.3)).exp() + 0.001 * f.powi(4)).min(96.0)
}

fn bark(f_hz: f32) -> f32 {
	13.0 * (0.00076 * f_hz).atan() + 3.5 * (f_hz / 7500.0).powi(2).atan()
}

/// Lowpass by bit rate per channel, after libvorbis' quality table.
fn lowpass_hz(quality: f32) -> f32 {
	(14_000.0 + 800.0 * quality).min(20_000.0)
}

/// Header packets and fixed analysis tables.
#[derive(Debug, Clone)]
struct Config {
	channels: usize,
	sample_rate: u32,
	books: Vec<Book>,
	/// Post positions (coding order), and their low / high neighbours.
	x: Vec<i32>,
	low: Vec<usize>,
	high: Vec<usize>,
	/// Lines each post's level is measured over.
	regions: Vec<(usize, usize)>,
	/// Bark position and threshold-in-quiet step of each post.
	post_bark: Vec<f32>,
	post_ath: Vec<f32>,
	residue_end: usize,
	lowpass_line: usize,
	headers: [Vec<u8>; 3],
	/// The decoder's view of the floor, for the exact curve.
	floor: Option<Floor>,
	window: Vec<f32>,
	mdct: Mdct,
}

impl Config {
	fn new(sample_rate: u32, channels: usize, quality: f32, nominal: i32) -> Self {
		let books = make_books();
		let x = post_order();
		let n = x.len();
		let (mut low, mut high) = (vec![0; n], vec![1; n]);
		for i in 2..n {
			let (mut lx, mut hx) = (-1, i32::MAX);
			for j in 0..i {
				if x[j] < x[i] && x[j] > lx {
					lx = x[j];
					low[i] = j;
				}
				if x[j] > x[i] && x[j] < hx {
					hx = x[j];
					high[i] = j;
				}
			}
		}
		let mut sorted: Vec<i32> = x.clone();
		sorted.sort_unstable();
		let line_hz = sample_rate as f32 / BLOCK as f32;
		let mut regions = vec![(0, 0); n];
		let mut post_bark = vec![0f32; n];
		let mut post_ath_db = vec![0f32; n];
		for (i, &xi) in x.iter().enumerate() {
			let k = sorted.iter().position(|&s| s == xi).expect("post");
			let lo = if k == 0 { 0 } else { ((sorted[k - 1] + xi) / 2) as usize };
			let hi = if k + 1 == n { HALF } else { ((xi + sorted[k + 1]) / 2 + 1) as usize }.min(HALF);
			regions[i] = (lo, hi.max(lo + 1));
			post_bark[i] = bark((xi as f32 + 0.5) * line_hz);
			post_ath_db[i] = (lo..hi.max(lo + 1)).map(|l| ath_db((l as f32 + 0.5) * line_hz)).fold(f32::MAX, f32::min);
		}
		let window = window();
		let mdct = Mdct::new(BLOCK, 4.0 / BLOCK as f32);
		// Calibration: a full-scale sine's line amplitude.
		let full_scale = {
			let w = 2.0 * std::f32::consts::PI * 1000.0 / sample_rate as f32;
			let block: Vec<f32> = (0..BLOCK).map(|i| (i as f32 * w).sin() * window[i]).collect();
			let mut out = vec![0f32; HALF];
			let (mut scratch, mut buf) = (vec![0f32; HALF], vec![Complex::default(); BLOCK / 4]);
			mdct.forward(&block, &mut out, &mut scratch, &mut buf);
			out.iter().fold(0f32, |m, v| m.max(v.abs()))
		};
		let post_ath = post_ath_db.iter().map(|&db| full_scale * 10f32.powf((db - 96.0) / 20.0) * 2.0).collect();
		let cutoff = lowpass_hz(quality).min(sample_rate as f32 * 0.5);
		let lowpass_line = ((cutoff / line_hz) as usize).min(HALF);
		let residue_end = (lowpass_line * channels).div_ceil(PARTITION) * PARTITION;

		let mut cfg = Self {
			channels,
			sample_rate,
			books,
			x,
			low,
			high,
			regions,
			post_bark,
			post_ath,
			residue_end,
			lowpass_line,
			headers: Default::default(),
			floor: None,
			window,
			mdct,
		};
		cfg.headers = [cfg.identification(nominal), comment_header(), cfg.setup()];
		let id = Identification::parse(&cfg.headers[0]).expect("own identification header");
		let setup = Setup::parse(&cfg.headers[2], &id).expect("own setup header");
		cfg.floor = setup.floors.first().cloned();
		cfg
	}

	fn identification(&self, nominal: i32) -> Vec<u8> {
		let mut h = b"\x01vorbis".to_vec();
		h.extend_from_slice(&0u32.to_le_bytes());
		h.push(self.channels as u8);
		h.extend_from_slice(&self.sample_rate.to_le_bytes());
		h.extend_from_slice(&0i32.to_le_bytes());
		h.extend_from_slice(&nominal.to_le_bytes());
		h.extend_from_slice(&0i32.to_le_bytes());
		h.push(0xB8); // block sizes 256 and 2048
		h.push(1); // framing
		h
	}

	fn setup(&self) -> Vec<u8> {
		let mut w = Writer::new();
		w.bytes(b"\x05vorbis");
		w.put(self.books.len() as u32 - 1, 8);
		for b in &self.books {
			b.header(&mut w);
		}
		w.put(0, 6); // one time-domain transform
		w.put(0, 16);
		// Floor 1: 8 partitions of class 0 (4 posts, one book).
		w.put(0, 6);
		w.put(1, 16);
		w.put(8, 5);
		for _ in 0..8 {
			w.put(0, 4);
		}
		w.put(3, 3); // dimensions - 1
		w.put(0, 2); // no subclasses
		w.put(BOOK_FLOOR as u32 + 1, 8);
		w.put(1, 2); // multiplier 2
		w.put(10, 4); // range bits
		for &x in &self.x[2..] {
			w.put(x as u32, 10);
		}
		// Residue 2.
		w.put(0, 6);
		w.put(2, 16);
		w.put(0, 24);
		w.put(self.residue_end as u32, 24);
		w.put(PARTITION as u32 - 1, 24);
		w.put(CASCADE.len() as u32 - 1, 6);
		w.put(BOOK_CLASS as u32, 8);
		for books in CASCADE {
			let bits = (1u32 << books.len()) - 1;
			w.put(bits & 7, 3);
			w.flag(bits > 7);
			if bits > 7 {
				w.put(bits >> 3, 5);
			}
		}
		for books in CASCADE {
			for &b in books {
				w.put(b as u32, 8);
			}
		}
		// Mapping 0: one submap; square-polar coupling for stereo.
		w.put(0, 6);
		w.put(0, 16);
		w.flag(false);
		if self.channels == 2 {
			w.flag(true);
			w.put(0, 8);
			w.put(0, 1);
			w.put(1, 1);
		} else {
			w.flag(false);
		}
		w.put(0, 2);
		w.put(0, 8);
		w.put(0, 8);
		w.put(0, 8);
		// One long-block mode.
		w.put(0, 6);
		w.flag(true);
		w.put(0, 16);
		w.put(0, 16);
		w.put(0, 8);
		w.flag(true); // framing
		w.out
	}

	/// The extradata containers carry (Xiph lacing, Matroska's layout).
	fn extradata(&self) -> Vec<u8> {
		let mut out = vec![2u8];
		for h in &self.headers[..2] {
			let mut n = h.len();
			while n >= 255 {
				out.push(255);
				n -= 255;
			}
			out.push(n as u8);
		}
		for h in &self.headers {
			out.extend_from_slice(h);
		}
		out
	}
}

fn comment_header() -> Vec<u8> {
	let mut h = b"\x03vorbis".to_vec();
	let vendor = b"RMP";
	h.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
	h.extend_from_slice(vendor);
	h.extend_from_slice(&0u32.to_le_bytes());
	h.push(1);
	h
}

/// The long-long window: the decoder's slope rising, then falling.
fn window() -> Vec<f32> {
	(0..BLOCK)
		.map(|i| {
			let j = if i < HALF { i } else { BLOCK - 1 - i };
			let x = (j as f64 + 0.5) / HALF as f64 * std::f64::consts::FRAC_PI_2;
			(std::f64::consts::FRAC_PI_2 * x.sin().powi(2)).sin() as f32
		})
		.collect()
}

/// The floor 1 index nearest to amplitude `a` (Y × multiplier).
fn floor_y(a: f32) -> i32 {
	// INVERSE_DB[i] = 1.0649863e-7 · r^i with r^255 = 1 / 1.0649863e-7.
	const LN_MIN: f32 = -16.055_129;
	let idx = (a.max(1e-12).ln() - LN_MIN) / (-LN_MIN / 255.0);
	((idx / 2.0).round() as i32).clamp(0, RANGE - 1)
}

/// The decoder's coupling, inverted: `(magnitude, angle)` of `(a, b)`
/// (libvorbis `_vp_couple`; lossless on integers).
fn couple(a: i32, b: i32) -> (i32, i32) {
	if a.abs() > b.abs() {
		(a, if a > 0 { a - b } else { b - a })
	} else {
		(b, if b > 0 { a - b } else { b - a })
	}
}

/// Encoder state for one stream.
#[derive(Debug, Clone)]
pub struct VorbisEncoderState {
	cfg: Box<Config>,
	/// Input per coded channel, starting at sample `base` of the block
	/// grid (1024 samples of silence come first).
	pcm: Vec<Vec<f32>>,
	base: usize,
	blocks: u64,
	pub samples_in: u64,
	quality: f32,
	/// Average bit rate target (bits per packet), with the running error.
	abr: Option<(f64, f64)>,
	offset_db: f32,
	pub bitrate: u32,
}

impl VorbisEncoderState {
	pub fn new(sample_rate: u32, channels: u8, quality: Option<f32>, bitrate: Option<u32>) -> Result<Self> {
		if !(1..=8).contains(&channels) {
			return Err(Message::Codec("vorbis encoder: codes 1 to 8 channels"));
		}
		if !(8_000..=192_000).contains(&sample_rate) {
			return Err(Message::Codec("vorbis encoder: sample rate out of range"));
		}
		let ch = usize::from(channels);
		let quality = quality.unwrap_or_else(|| match bitrate {
			// Rough libvorbis mapping at 44.1 kHz: q3 ≈ 56 kb/s per channel.
			Some(b) => ((b as f32 / ch as f32 / 1000.0 - 32.0) / 8.0).clamp(-1.0, 10.0),
			None => DEFAULT_QUALITY,
		});
		let nominal = bitrate.map_or_else(|| (ch as f32 * (32.0 + 8.0 * quality) * 1000.0) as i32, |b| b as i32);
		let cfg = Box::new(Config::new(sample_rate, ch, quality, nominal));
		let per_packet = |b: u32| f64::from(b) * HALF as f64 / f64::from(sample_rate);
		Ok(Self {
			cfg,
			pcm: vec![vec![0.0; HALF]; ch],
			base: 0,
			blocks: 0,
			samples_in: 0,
			quality,
			abr: bitrate.map(|b| (per_packet(b), 0.0)),
			offset_db: 0.0,
			bitrate: nominal.max(0) as u32,
		})
	}

	pub fn extradata(&self) -> Vec<u8> {
		self.cfg.extradata()
	}

	/// Appends interleaved samples (FFmpeg channel order, full scale 1.0).
	pub fn push(&mut self, interleaved: &[f32]) {
		let ch = self.cfg.channels;
		let order = CHANNEL_ORDER[ch - 1];
		for frame in interleaved.chunks_exact(ch) {
			for (i, &s) in frame.iter().enumerate() {
				self.pcm[order[i]].push(s);
			}
		}
		self.samples_in += (interleaved.len() / ch) as u64;
	}

	fn available(&self) -> usize {
		self.base + self.pcm[0].len()
	}

	/// Codes every complete block; returns `(packet, index)`.
	pub fn encode_ready(&mut self) -> Vec<(Vec<u8>, u64)> {
		let mut out = Vec::new();
		while self.available() >= self.blocks as usize * HALF + BLOCK {
			out.push((self.code_block(), self.blocks - 1));
		}
		out
	}

	/// Codes the remaining input, padded with silence.
	pub fn flush(&mut self) -> Vec<(Vec<u8>, u64)> {
		// Packet k ends at input sample k·1024: k = ⌈N / 1024⌉ is the last.
		let last = self.samples_in.div_ceil(HALF as u64).max(1);
		let mut out = Vec::new();
		while self.blocks <= last {
			let need = self.blocks as usize * HALF + BLOCK;
			for c in &mut self.pcm {
				let missing = need.saturating_sub(self.base + c.len());
				c.extend(std::iter::repeat_n(0.0, missing));
			}
			out.extend(self.encode_ready());
		}
		out
	}

	fn code_block(&mut self) -> Vec<u8> {
		let cfg = &*self.cfg;
		let ch = cfg.channels;
		let start = self.blocks as usize * HALF - self.base;
		let (mut scratch, mut buf) = (vec![0f32; HALF], vec![Complex::default(); BLOCK / 4]);
		let mut w = Writer::new();
		w.flag(false); // audio packet
		w.flag(true); // previous window long
		w.flag(true); // next window long

		// Signal-to-noise targets for noise-like and tonal regions.
		let snr_db = (1.5 * self.quality - 9.0 + self.offset_db, 4.0 + 2.0 * self.quality + self.offset_db);
		let mut residues: Vec<Vec<i32>> = Vec::with_capacity(ch);
		let mut used = vec![false; ch];
		for c in 0..ch {
			let block: Vec<f32> =
				self.pcm[c][start..start + BLOCK].iter().zip(&cfg.window).map(|(s, w)| s * w).collect();
			let mut spec = vec![0f32; HALF];
			cfg.mdct.forward(&block, &mut spec, &mut scratch, &mut buf);
			spec[cfg.lowpass_line..].fill(0.0);
			let (q, nonzero) = code_floor(cfg, &spec, snr_db, &mut w);
			used[c] = nonzero;
			residues.push(q);
		}
		if ch == 2 {
			for k in 0..HALF {
				let (m, a) = couple(residues[0][k], residues[1][k]);
				residues[0][k] = m;
				residues[1][k] = a;
			}
		}
		if used.iter().any(|&u| u) {
			code_residue(cfg, &residues, &mut w);
		}

		self.blocks += 1;
		// Keep from the next block's start.
		let keep = self.blocks as usize * HALF;
		if keep > self.base {
			let drop = keep - self.base;
			for c in &mut self.pcm {
				c.drain(..drop.min(c.len()));
			}
			self.base = keep;
		}
		if let Some((target, err)) = &mut self.abr {
			*err += w.bits() as f64 - *target;
			// Integral control: half a second's surplus moves the noise
			// target by 6 dB.
			let packets_per_second = f64::from(cfg.sample_rate) / HALF as f64;
			let e = *err / (*target * packets_per_second);
			self.offset_db = (-12.0 * e).clamp(-40.0, 20.0) as f32;
		}
		w.out
	}
}

/// Codes one channel's floor; returns the quantised residue and whether
/// the floor is used.
fn code_floor(cfg: &Config, spec: &[f32], snr_db: (f32, f32), w: &mut Writer) -> (Vec<i32>, bool) {
	let n = cfg.x.len();
	// Level around each post, then masking spread across Bark.
	let level: Vec<f32> = cfg
		.regions
		.iter()
		.map(|&(lo, hi)| (spec[lo..hi].iter().map(|v| v * v).sum::<f32>() / (hi - lo) as f32).sqrt())
		.collect();
	// Noise masks itself (~6 dB down), tones need far more headroom: the
	// signal-to-noise target moves with each region's tonality, from its
	// spectral flatness.
	let gain: Vec<f32> = cfg
		.regions
		.iter()
		.map(|&(lo, hi)| {
			let lines = &spec[lo..hi];
			let tonality = if lines.len() < 3 {
				0.5
			} else {
				let e = lines.iter().map(|v| v * v).sum::<f32>() / lines.len() as f32 + 1e-20;
				let log_mean = lines.iter().map(|v| (v * v + e * 1e-6).ln()).sum::<f32>() / lines.len() as f32;
				let sfm_db = 10.0 / std::f32::consts::LN_10 * (log_mean - e.ln());
				((-sfm_db - 6.0) / 15.0).clamp(0.0, 1.0)
			};
			let (noise, tone) = snr_db;
			10f32.powf(-(noise + tonality * (tone - noise)) / 20.0)
		})
		.collect();
	let mut y = vec![0i32; n];
	for i in 0..n {
		let mut mask = 0f32;
		for j in 0..n {
			let dz = cfg.post_bark[i] - cfg.post_bark[j];
			// Lower bands mask upwards at 10 dB/Bark, higher ones downwards
			// at 25 dB/Bark.
			let db = if dz >= 0.0 { -10.0 * dz } else { 25.0 * dz };
			mask = mask.max(level[j] * 10f32.powf(db / 20.0));
		}
		y[i] = floor_y((mask * gain[i]).max(cfg.post_ath[i]));
	}
	if level.iter().all(|&l| l < 1e-9) {
		w.flag(false);
		return (vec![0; HALF], false);
	}

	// Floor 1 coding (§7.2.3 inverted): corrections against predictions
	// from the already-reconstructed neighbours.
	let mut fin = vec![0i32; n];
	let mut used = vec![false; n];
	let mut vals = vec![0u32; n];
	fin[0] = y[0];
	fin[1] = y[1];
	used[0] = true;
	used[1] = true;
	for i in 2..n {
		let (lo, hi) = (cfg.low[i], cfg.high[i]);
		let predicted = render_point(cfg.x[lo], fin[lo], cfg.x[hi], fin[hi], cfg.x[i]);
		let d = y[i] - predicted;
		if d.abs() <= 1 {
			fin[i] = predicted;
			continue;
		}
		let (high_room, low_room) = (RANGE - predicted, predicted);
		let room = high_room.min(low_room);
		// Within the room both ways: zig-zag; beyond it, the offset into
		// the larger side (§7.2.4).
		let val = if d > 0 && d < room {
			2 * d
		} else if d < 0 && -d <= room {
			-2 * d - 1
		} else if d > 0 {
			// Only reachable when the high side has more room.
			d + low_room
		} else {
			-d + high_room - 1
		};
		vals[i] = val as u32;
		fin[i] = y[i];
		used[lo] = true;
		used[hi] = true;
		used[i] = true;
	}
	w.flag(true);
	w.put(fin[0] as u32, 7);
	w.put(fin[1] as u32, 7);
	let book = &cfg.books[BOOK_FLOOR];
	for &v in &vals[2..] {
		book.write(w, v as usize);
	}

	let mut curve = vec![1f32; HALF];
	let floor = cfg.floor.as_ref().expect("floor configured");
	floor.apply(&FloorData::One { y: fin, used }, true, &mut curve);
	let q = spec
		.iter()
		.zip(&curve)
		.map(|(&s, &c)| {
			let r = s / c.max(1e-30);
			let m = (r.abs() + 0.4).floor().min(CLASS_MAX[6] as f32) as i32;
			if r < 0.0 { -m } else { m }
		})
		.collect();
	(q, true)
}

/// Splits `v` (|v| ≤ 1912) into the values of a class's cascade passes.
fn cascade_split(class: usize, v: i32) -> [i32; 3] {
	let split = |v: i32, step: i32| {
		let c = ((v as f32 / step as f32).round() as i32).clamp(-7, 7) * step;
		(c, v - c)
	};
	match class {
		5 => {
			let (c, f) = split(v, 17);
			[c, f, 0]
		}
		6 => {
			let (c2, r) = split(v, 255);
			let (c1, f) = split(r, 17);
			[c2, c1, f]
		}
		_ => [v, 0, 0],
	}
}

/// Codes the (coupled) residues as one type 2 vector.
fn code_residue(cfg: &Config, residues: &[Vec<i32>], w: &mut Writer) {
	let ch = residues.len();
	let flat: Vec<i32> = (0..cfg.residue_end).map(|i| residues[i % ch][i / ch]).collect();
	let partitions = cfg.residue_end / PARTITION;
	let classes: Vec<usize> = flat
		.chunks_exact(PARTITION)
		.map(|p| {
			let max = p.iter().map(|v| v.abs()).max().unwrap_or(0);
			CLASS_MAX.iter().position(|&m| max <= m).unwrap_or(CLASS_MAX.len() - 1)
		})
		.collect();
	let classbook = &cfg.books[BOOK_CLASS];
	for pass in 0..3 {
		for group in (0..partitions).step_by(2) {
			if pass == 0 {
				let a = classes[group];
				let b = classes.get(group + 1).copied().unwrap_or(0);
				classbook.write(w, a * CASCADE.len() + b);
			}
			for p in group..(group + 2).min(partitions) {
				let class = classes[p];
				let Some(&book_index) = CASCADE[class].get(pass) else { continue };
				let book = &cfg.books[book_index];
				let values = &flat[p * PARTITION..(p + 1) * PARTITION];
				let mut v = [0i32; 4];
				for chunk in values.chunks_exact(book.dimensions) {
					for (o, &x) in v.iter_mut().zip(chunk) {
						*o = cascade_split(class, x)[pass];
					}
					book.write(w, book.entry_of(&v[..book.dimensions]));
				}
			}
		}
	}
}

/// Vorbis encoder (`-c:a vorbis` / `libvorbis`).
#[derive(Debug, Clone, Copy)]
pub struct VorbisEncoder {
	stream_id: StreamId,
	quality: Option<f32>,
	bitrate: Option<u32>,
}

impl VorbisEncoder {
	pub fn new(stream_id: StreamId) -> Self {
		Self { stream_id, quality: None, bitrate: None }
	}

	/// `-q:a` (0-10).
	pub fn with_quality(mut self, quality: Option<f32>) -> Self {
		self.quality = quality;
		self
	}

	/// `-b:a`: average bit rate.
	pub fn with_bitrate(mut self, bitrate: Option<u32>) -> Self {
		self.bitrate = bitrate.filter(|&b| b > 0);
		self
	}

	fn new_state(&self, parameters: &Parameters) -> Result<VorbisEncoderState> {
		VorbisEncoderState::new(
			parameters.sample_rate.unwrap_or(0),
			parameters.channels.unwrap_or(0),
			self.quality,
			self.bitrate,
		)
	}

	pub fn extradata(&self, parameters: &Parameters) -> Result<Vec<u8>> {
		Ok(self.new_state(parameters)?.extradata())
	}

	pub fn bitrate_for(&self, parameters: &Parameters) -> u32 {
		self.new_state(parameters).map_or(0, |s| s.bitrate)
	}

	fn state<'a>(&self, state: &'a mut State) -> Result<&'a mut VorbisEncoderState> {
		let State::Audio(audio) = state else {
			return Err(Message::Codec("vorbis encoder requires an audio state"));
		};
		match &mut audio.private {
			CodecPrivate::VorbisEncoder(enc) => Ok(enc),
			_ => Err(Message::Codec("vorbis encoder: unsupported parameters")),
		}
	}

	fn packet(&self, data: Vec<u8>, index: u64, enc: &VorbisEncoderState) -> Packet {
		let tb = TimeBase::new(1, enc.cfg.sample_rate);
		let mut packet = Packet::new(self.stream_id, data);
		packet.keyframe = true;
		if index == 0 {
			// Primes the decoder: no output (FFmpeg gives it a negative pts).
			packet.duration = Some(Time::new(0, tb));
			return packet;
		}
		let start = (index - 1) * HALF as u64;
		let duration = enc.samples_in.saturating_sub(start).clamp(1, HALF as u64);
		packet.pts = Some(Time::new(start, tb));
		packet.dts = packet.pts;
		packet.duration = Some(Time::new(duration, tb));
		packet
	}
}

impl core::Encoder for VorbisEncoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		let enc = self.new_state(parameters).ok();
		State::Audio(AudioState {
			sample_rate: parameters.sample_rate.unwrap_or(44_100),
			channels: Channels::from_count(parameters.channels.unwrap_or(2)),
			format: SampleFormat::F32,
			layout: SampleLayout::Interleaved,
			frame_size: HALF,
			codec_state: CodecState {
				extradata: enc.as_ref().map(VorbisEncoderState::extradata).unwrap_or_default(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			samples_consumed: 0,
			samples_produced: 0,
			buffer: Vec::new(),
			private: enc.map_or(CodecPrivate::None, |e| CodecPrivate::VorbisEncoder(Box::new(e))),
		})
	}

	fn encode(&self, state: &mut State, frame: Frame) -> Result<EncodeOut> {
		let Frame::Audio(frame) = frame else {
			return Err(Message::Codec("vorbis encoder requires audio frames"));
		};
		let enc = self.state(state)?;
		if usize::from(frame.channels.count()) != enc.cfg.channels {
			return Err(Message::Codec("vorbis encoder: frame channel count does not match the stream"));
		}
		let mut samples = Vec::with_capacity(frame.nb_samples * enc.cfg.channels);
		for_each_sample(&frame, |s| samples.push(s.to_float() as f32))?;
		let count = (samples.len() / enc.cfg.channels) as u64;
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
