//! EBU R128 / ITU-R BS.1770-4 loudness meter, as `libebur128` (which
//! FFmpeg's `loudnorm` and `ebur128` filters embed) measures it.
//!
//! - Each channel is K-weighted (a high-shelf pre-filter and the RLB
//!   high-pass, as one 4th-order IIR whose coefficients are derived for the
//!   actual sample rate), squared and weighted: 1.0 for left, right and
//!   centre, 1.41 (+1.5 dB) for surrounds, 0 for LFE, with libebur128's
//!   default channel order (L R C LFE Ls Rs; 4.0 is L R Ls Rs, 5.0 L R C
//!   Ls Rs). Dual mono counts a mono channel twice (+3 dB).
//! - The weighted power is summed per 100 ms. Momentary loudness is the
//!   last 400 ms, short-term the last 3 s; loudness is
//!   `-0.691 + 10·log10(power)` LUFS.
//! - Integrated loudness gates 400 ms blocks (every 100 ms) absolutely at
//!   -70 LUFS and relatively 10 LU below the mean of what passes.
//! - Loudness range (LRA) takes 3 s blocks every second, gates them at -70
//!   LUFS and 20 LU below their mean, and is the spread between the 10th
//!   and 95th percentiles.
//! - True peak oversamples 4x below 96 kHz (2x below 192 kHz) with
//!   libebur128's 49-tap Hann-windowed sinc interpolator.

use std::collections::VecDeque;

/// Loudness of a mean power.
fn loudness(energy: f64) -> f64 {
	if energy <= 0.0 { f64::NEG_INFINITY } else { -0.691 + 10.0 * energy.log10() }
}

/// Mean power of a loudness.
fn energy(lufs: f64) -> f64 {
	10f64.powf((lufs + 0.691) / 10.0)
}

/// Integrated loudness, LRA, true peak and gate threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessStats {
	/// Integrated loudness, LUFS.
	pub integrated: f64,
	/// Loudness range, LU.
	pub range: f64,
	/// True peak, dBTP.
	pub true_peak: f64,
	/// The integrated measurement's relative gate, LUFS.
	pub threshold: f64,
}

/// Polyphase interpolator for true peak (libebur128's `interp_create`).
#[derive(Debug, Clone)]
pub(crate) struct Interpolator {
	/// Per phase: `(delay index, coefficient)`.
	phases: Vec<Vec<(usize, f64)>>,
	/// Per channel: the last `len` input samples, newest at `pos`.
	history: Vec<Vec<f64>>,
	len: usize,
	pos: usize,
}

impl Interpolator {
	pub(crate) fn new(taps: usize, factor: usize, channels: usize) -> Self {
		let mut phases = vec![Vec::new(); factor];
		for j in 0..taps {
			let m = j as f64 - (taps - 1) as f64 / 2.0;
			let mut c = 1.0;
			if m.abs() > 1e-9 {
				let x = m * std::f64::consts::PI / factor as f64;
				c = x.sin() / x;
			}
			c *= 0.5 * (1.0 - (2.0 * std::f64::consts::PI * j as f64 / (taps - 1) as f64).cos());
			if c.abs() > 1e-9 {
				phases[j % factor].push((j / factor, c));
			}
		}
		let len = taps.div_ceil(factor);
		Self { phases, history: vec![vec![0.0; len]; channels], len, pos: 0 }
	}

	/// Pushes one sample per channel; returns the largest |interpolated|.
	pub(crate) fn push(&mut self, frame: &[f64]) -> f64 {
		self.pos = (self.pos + 1) % self.len;
		let mut peak = 0f64;
		for (ch, &x) in frame.iter().enumerate() {
			let h = &mut self.history[ch];
			h[self.pos] = x;
			for phase in &self.phases {
				let mut acc = 0.0;
				for &(d, c) in phase {
					acc += c * h[(self.pos + self.len - d) % self.len];
				}
				peak = peak.max(acc.abs());
			}
		}
		peak
	}
}

#[derive(Debug, Clone)]
pub struct EbuR128 {
	rate: u32,
	channels: usize,
	weights: Vec<f64>,
	/// K-weighting, `b` and `a` (a[0] = 1), and per-channel DF-II state.
	b: [f64; 5],
	a: [f64; 5],
	state: Vec<[f64; 4]>,
	/// Samples per 100 ms.
	sub_len: usize,
	sub_acc: f64,
	sub_n: usize,
	/// Weighted power sums of the last 30 complete 100 ms sub-blocks.
	subs: VecDeque<f64>,
	total_subs: u64,
	/// Mean powers of the 400 ms gating blocks.
	blocks: Vec<f64>,
	/// Mean powers of the 3 s LRA blocks.
	st_blocks: Vec<f64>,
	interp: Option<Interpolator>,
	true_peak: f64,
	sample_peak: f64,
}

impl EbuR128 {
	pub fn new(rate: u32, channels: usize, dual_mono: bool) -> Self {
		let rate = rate.max(1);
		let weights = (0..channels)
			.map(|c| match (channels, c) {
				(1, _) if dual_mono => 2.0,
				(1, _) => 1.0,
				(4, 0 | 1) | (5, 0..=2) => 1.0,
				(4, _) | (5, _) => 1.41,
				(_, 0..=2) => 1.0,
				(_, 3) => 0.0,
				(_, 4 | 5) => 1.41,
				_ => 0.0,
			})
			.collect();
		let (b, a) = k_filter(f64::from(rate));
		let factor = if rate < 96_000 {
			4
		} else if rate < 192_000 {
			2
		} else {
			1
		};
		Self {
			rate,
			channels,
			weights,
			b,
			a,
			state: vec![[0.0; 4]; channels],
			sub_len: (rate as usize + 5) / 10,
			sub_acc: 0.0,
			sub_n: 0,
			subs: VecDeque::with_capacity(31),
			total_subs: 0,
			blocks: Vec::new(),
			st_blocks: Vec::new(),
			interp: (factor > 1).then(|| Interpolator::new(49, factor, channels)),
			true_peak: 0.0,
			sample_peak: 0.0,
		}
	}

	pub fn sample_rate(&self) -> u32 {
		self.rate
	}

	/// Adds interleaved samples (full-scale 1.0).
	pub fn add(&mut self, interleaved: &[f64]) {
		let ch = self.channels.max(1);
		for frame in interleaved.chunks_exact(ch) {
			let mut power = 0.0;
			for (c, &x) in frame.iter().enumerate() {
				self.sample_peak = self.sample_peak.max(x.abs());
				let s = &mut self.state[c];
				// Direct form II.
				let w = x - self.a[1] * s[0] - self.a[2] * s[1] - self.a[3] * s[2] - self.a[4] * s[3];
				let y =
					self.b[0] * w + self.b[1] * s[0] + self.b[2] * s[1] + self.b[3] * s[2] + self.b[4] * s[3];
				s[3] = s[2];
				s[2] = s[1];
				s[1] = s[0];
				s[0] = if w.abs() < 1e-30 { 0.0 } else { w };
				power += self.weights[c] * y * y;
			}
			match &mut self.interp {
				Some(i) => self.true_peak = self.true_peak.max(i.push(frame)),
				None => self.true_peak = self.sample_peak,
			}
			self.sub_acc += power;
			self.sub_n += 1;
			if self.sub_n == self.sub_len {
				self.end_sub_block();
			}
		}
	}

	fn end_sub_block(&mut self) {
		self.subs.push_back(self.sub_acc);
		if self.subs.len() > 30 {
			self.subs.pop_front();
		}
		self.sub_acc = 0.0;
		self.sub_n = 0;
		self.total_subs += 1;
		if self.total_subs >= 4 {
			self.blocks.push(self.mean_of_last(4));
		}
		// LRA: 3 s blocks, the first at 3 s, then every second.
		if self.total_subs >= 30 && (self.total_subs - 30).is_multiple_of(10) {
			self.st_blocks.push(self.mean_of_last(30));
		}
	}

	/// Mean power over the last `n` sub-blocks (missing ones count as
	/// silence, as libebur128's zeroed buffer).
	fn mean_of_last(&self, n: usize) -> f64 {
		let sum: f64 = self.subs.iter().rev().take(n).sum();
		sum / (n * self.sub_len) as f64
	}

	/// Momentary loudness (last 400 ms), LUFS.
	pub fn momentary(&self) -> f64 {
		loudness(self.mean_of_last(4))
	}

	/// Short-term loudness (last 3 s), LUFS.
	pub fn short_term(&self) -> f64 {
		loudness(self.mean_of_last(30))
	}

	fn gate(blocks: &[f64], relative_lu: f64) -> (Vec<f64>, f64) {
		let abs = energy(-70.0);
		let above: Vec<f64> = blocks.iter().copied().filter(|&e| e >= abs).collect();
		if above.is_empty() {
			return (above, energy(-70.0));
		}
		let mean = above.iter().sum::<f64>() / above.len() as f64;
		let rel = mean * 10f64.powf(relative_lu / 10.0);
		(above.into_iter().filter(|&e| e >= rel).collect(), rel)
	}

	/// Integrated loudness, LUFS (`-inf` for silence).
	pub fn integrated(&self) -> f64 {
		let (gated, _) = Self::gate(&self.blocks, -10.0);
		if gated.is_empty() {
			return f64::NEG_INFINITY;
		}
		loudness(gated.iter().sum::<f64>() / gated.len() as f64)
	}

	/// The relative gate of the integrated measurement, LUFS (-70 when
	/// nothing passed the absolute gate).
	pub fn relative_threshold(&self) -> f64 {
		loudness(Self::gate(&self.blocks, -10.0).1)
	}

	/// Loudness range, LU.
	pub fn loudness_range(&self) -> f64 {
		let (mut gated, _) = Self::gate(&self.st_blocks, -20.0);
		if gated.is_empty() {
			return 0.0;
		}
		gated.sort_by(f64::total_cmp);
		let n = gated.len() - 1;
		let lo = gated[((n as f64) * 0.1 + 0.5) as usize];
		let hi = gated[((n as f64) * 0.95 + 0.5) as usize];
		loudness(hi) - loudness(lo)
	}

	/// Largest true peak so far, linear.
	pub fn true_peak(&self) -> f64 {
		self.true_peak
	}

	/// Largest sample peak so far, linear.
	pub fn sample_peak(&self) -> f64 {
		self.sample_peak
	}

	pub fn stats(&self) -> LoudnessStats {
		LoudnessStats {
			integrated: self.integrated(),
			range: self.loudness_range(),
			true_peak: 20.0 * self.true_peak.max(1e-20).log10(),
			threshold: self.relative_threshold(),
		}
	}
}

/// BS.1770 K-weighting for `rate` (libebur128's `ebur128_init_filter`):
/// the pre-filter and RLB filter combined.
fn k_filter(rate: f64) -> ([f64; 5], [f64; 5]) {
	use std::f64::consts::PI;
	let f0 = 1681.974450955533;
	let g = 3.999843853973347;
	let q = 0.7071752369554196;
	let k = (PI * f0 / rate).tan();
	let vh = 10f64.powf(g / 20.0);
	let vb = vh.powf(0.4996667741545416);
	let a0 = 1.0 + k / q + k * k;
	let pb =
		[(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0];
	let pa = [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0];
	let f0 = 38.13547087602444;
	let q = 0.5003270373238773;
	let k = (PI * f0 / rate).tan();
	let rb = [1.0, -2.0, 1.0];
	let ra = [
		1.0,
		2.0 * (k * k - 1.0) / (1.0 + k / q + k * k),
		(1.0 - k / q + k * k) / (1.0 + k / q + k * k),
	];
	let mut b = [0.0; 5];
	let mut a = [0.0; 5];
	for i in 0..3 {
		for j in 0..3 {
			b[i + j] += pb[i] * rb[j];
			a[i + j] += pa[i] * ra[j];
		}
	}
	(b, a)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn sine(rate: u32, freq: f64, amp: f64, seconds: f64, channels: usize) -> Vec<f64> {
		let n = (f64::from(rate) * seconds) as usize;
		(0..n)
			.flat_map(|i| {
				let v = amp * (2.0 * std::f64::consts::PI * freq * i as f64 / f64::from(rate)).sin();
				std::iter::repeat_n(v, channels)
			})
			.collect()
	}

	#[test]
	fn reference_tone_reads_minus_3_per_channel() {
		// EBU Tech 3341: a 0 dBFS 1 kHz sine on one channel... in stereo,
		// -23 dBFS on both channels reads -23 LUFS.
		let amp = 10f64.powf(-23.0 / 20.0);
		for rate in [44_100, 48_000] {
			let mut m = EbuR128::new(rate, 2, false);
			m.add(&sine(rate, 1000.0, amp, 20.0, 2));
			assert!((m.integrated() + 23.0).abs() < 0.05, "{}", m.integrated());
			assert!((m.short_term() + 23.0).abs() < 0.05);
			assert!(m.loudness_range() < 0.1);
			// True peak of a sine is its amplitude.
			assert!((20.0 * m.true_peak().log10() + 23.0).abs() < 0.1);
		}
	}

	#[test]
	fn gating_and_range() {
		// 10 s at -20 then 10 s at -30 LUFS (per stereo tone): integrated
		// gates nothing (-30 is within 10 LU of the mean); LRA ~10 LU.
		let rate = 48_000;
		let mut m = EbuR128::new(rate, 2, false);
		m.add(&sine(rate, 1000.0, 10f64.powf(-20.0 / 20.0), 10.0, 2));
		m.add(&sine(rate, 1000.0, 10f64.powf(-30.0 / 20.0), 10.0, 2));
		let i = m.integrated();
		assert!(i > -24.0 && i < -22.0, "{i}");
		let lra = m.loudness_range();
		assert!((lra - 10.0).abs() < 0.5, "{lra}");
		// Silence is gated away entirely.
		let mut s = EbuR128::new(rate, 1, false);
		s.add(&vec![0.0; 48_000]);
		assert_eq!(s.integrated(), f64::NEG_INFINITY);
		assert!((s.relative_threshold() + 70.0).abs() < 1e-9);
	}

	#[test]
	fn true_peak_exceeds_sample_peak_between_samples() {
		// fs/4 sine at 45 degrees: samples at ±0.707, true peak 1.0.
		let rate = 48_000;
		let x: Vec<f64> = (0..4800)
			.map(|i| (std::f64::consts::FRAC_PI_2 * i as f64 + std::f64::consts::FRAC_PI_4).sin())
			.collect();
		let mut m = EbuR128::new(rate, 1, false);
		m.add(&x);
		assert!((m.sample_peak() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3);
		assert!(m.true_peak() > 0.95, "{}", m.true_peak());
	}
}
