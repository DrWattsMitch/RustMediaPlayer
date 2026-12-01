//! `loudnorm`: EBU R128 loudness normalisation (FFmpeg's `af_loudnorm`),
//! to a target integrated loudness, loudness range and true-peak ceiling.
//!
//! Options (FFmpeg's names and defaults, positional in this order): `I`
//! (target integrated loudness, -24 LUFS, -70 to -5), `LRA` (target range,
//! 7 LU, 1 to 50), `TP` (true-peak ceiling, -2 dBTP, -9 to 0),
//! `measured_I`, `measured_LRA`, `measured_TP`, `measured_thresh` (a first
//! pass's measurements), `offset` (gain added in dynamic mode, 0 dB),
//! `linear` (1), `dual_mono` (0) and `print_format` (`none`, `summary` or
//! `json`: the report printed at the end, whose `input_*` values feed a
//! second pass).
//!
//! **Linear mode** (two-pass, as FFmpeg): when every `measured_*` value is
//! given, `linear=1`, and a constant gain of `I − measured_I` keeps the
//! true peak under `TP` and `measured_LRA ≤ LRA`, the whole input gets that
//! one gain: no compression, no delay. Inputs shorter than 3 s are also
//! normalised linearly (gain capped so the peak stays under `TP`).
//!
//! **Dynamic mode** (otherwise) follows FFmpeg's algorithm: the input is
//! delayed by 3 s; every 100 ms the short-term loudness of the newest 3 s
//! sets a gain that brings it to `I` while keeping the deviation from the
//! programme's integrated loudness within `LRA/2`; the gains are smoothed
//! by a 21-tap Gaussian (σ = 3.5 frames) and interpolated sample by sample;
//! quiet passages below the gate hold the previous gain. A look-ahead
//! true-peak limiter (10 ms attack, 100 ms release, detecting on 4x
//! oversampled peaks) then keeps the output under `TP`.
//!
//! Differences from FFmpeg: FFmpeg runs dynamic mode at 192 kHz (it
//! resamples the input up, so its output is 192 kHz unless `-ar` is
//! given) to approximate true peak with sample peak; RMP keeps the input
//! rate and oversamples the peak detector instead. The output is always
//! interleaved `f64` (FFmpeg's `dbl`), converted by the usual converter
//! afterwards, and has exactly as many samples as the input.

use std::collections::VecDeque;

use super::ebur128::{EbuR128, Interpolator, LoudnessStats};
use super::{AudioFilter, FilterDesc, boolean, number};
use crate::codecs::pcm::convert::for_each_sample;
use crate::core::{
	AudioFrame, Channels, SampleFormat, SampleLayout, Time, TimeBase, rescale_ticks,
};
use crate::message::{Message, Result};
use crate::process::AudioSpec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrintFormat {
	None,
	Summary,
	Json,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Measured {
	i: f64,
	lra: f64,
	tp: f64,
	thresh: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
	/// Collecting the first 3 s.
	First,
	Inner,
	Linear,
}

/// Look-ahead true-peak limiter.
#[derive(Debug)]
struct Limiter {
	channels: usize,
	ceiling: f64,
	lookahead: usize,
	release_step: f64,
	interp: Interpolator,
	/// Interpolator group delay, in samples.
	delay: usize,
	/// Samples whose detection value isn't final yet / is.
	pending: VecDeque<f64>,
	tp_history: VecDeque<f64>,
	/// Absolute index of the first sample in `queue`.
	queue: VecDeque<f64>,
	queue_start: u64,
	/// Sliding minimum over the look-ahead window: `(index, need)`.
	window: VecDeque<(u64, f64)>,
	/// Box filter over the window minima.
	box_values: VecDeque<f64>,
	box_sum: f64,
	gain: f64,
	pushed: u64,
	finalised: u64,
}

impl Limiter {
	fn new(rate: u32, channels: usize, ceiling: f64) -> Self {
		let lookahead = (rate as usize / 100).max(1);
		let release = (rate as usize / 10).max(1);
		let factor = if rate < 96_000 {
			4
		} else if rate < 192_000 {
			2
		} else {
			1
		};
		Self {
			channels,
			ceiling,
			lookahead,
			release_step: 1.0 / release as f64,
			interp: Interpolator::new(49, factor.max(2), channels),
			delay: 6,
			pending: VecDeque::new(),
			tp_history: VecDeque::new(),
			queue: VecDeque::new(),
			queue_start: 0,
			window: VecDeque::new(),
			box_values: std::iter::repeat_n(1.0, lookahead + 1).collect(),
			box_sum: (lookahead + 1) as f64,
			gain: 1.0,
			pushed: 0,
			finalised: 0,
		}
	}

	/// Adds one gained sample frame; appends any limited output to `out`.
	fn push(&mut self, frame: &[f64], out: &mut Vec<f64>) {
		let tp = self.interp.push(frame);
		self.pending.extend(frame.iter().copied());
		self.queue.extend(frame.iter().copied());
		self.tp_history.push_back(tp);
		self.pushed += 1;
		// The interpolator's peak for a sample arrives `delay` later.
		while self.pushed >= self.finalised + self.delay as u64 + 2 {
			self.finalise_one(out);
		}
	}

	fn finalise_one(&mut self, out: &mut Vec<f64>) {
		let ch = self.channels;
		let mut peak = 0f64;
		for _ in 0..ch {
			peak = peak.max(self.pending.pop_front().unwrap_or(0.0).abs());
		}
		// True peak around this sample: the interpolator outputs `delay`
		// and `delay + 1` pushes later.
		let tp_at = |k: usize| self.tp_history.get(k).copied().unwrap_or(0.0);
		peak = peak.max(tp_at(self.delay)).max(tp_at(self.delay + 1));
		self.tp_history.pop_front();
		let need = if peak > self.ceiling { self.ceiling / peak } else { 1.0 };
		let index = self.finalised;
		self.finalised += 1;
		while self.window.back().is_some_and(|&(_, v)| v >= need) {
			self.window.pop_back();
		}
		self.window.push_back((index, need));
		// Output sample `index - lookahead` once its window is complete.
		if index >= self.lookahead as u64 {
			self.emit(index - self.lookahead as u64, out);
		}
	}

	fn emit(&mut self, k: u64, out: &mut Vec<f64>) {
		while self.window.front().is_some_and(|&(i, _)| i < k) {
			self.window.pop_front();
		}
		let hmin = self.window.front().map_or(1.0, |&(_, v)| v);
		self.box_sum += hmin - self.box_values.pop_front().unwrap_or(1.0);
		self.box_values.push_back(hmin);
		let attack = self.box_sum / self.box_values.len() as f64;
		self.gain = (self.gain + self.release_step).min(attack).min(1.0);
		for _ in 0..self.channels {
			let x = self.queue.pop_front().unwrap_or(0.0) * self.gain;
			out.push(x.clamp(-self.ceiling, self.ceiling));
		}
		self.queue_start = k + 1;
	}

	/// Outputs everything still held.
	fn flush(&mut self, out: &mut Vec<f64>) {
		let real = self.pushed;
		let zeros = vec![0.0; self.channels];
		while self.finalised < real {
			// Feed silence to complete the detection of the last samples.
			let tp = self.interp.push(&zeros);
			self.tp_history.push_back(tp);
			self.pending.extend(zeros.iter().copied());
			self.finalise_one(out);
		}
		// Close the look-ahead window with unlimited samples.
		while self.queue_start < real {
			let index = self.finalised;
			self.finalised += 1;
			self.window.push_back((index, 1.0));
			self.emit(self.queue_start, out);
		}
	}
}

#[derive(Debug)]
pub struct Loudnorm {
	target_i: f64,
	target_lra: f64,
	target_tp: f64,
	measured: Option<Measured>,
	offset_db: f64,
	linear: bool,
	dual_mono: bool,
	print: PrintFormat,
	// Runtime.
	spec: Option<AudioSpec>,
	stage: Stage,
	r128_in: Option<EbuR128>,
	r128_out: Option<EbuR128>,
	weights: [f64; 21],
	delta: [f64; 30],
	prev_delta: f64,
	index: usize,
	above_threshold: bool,
	/// Linear gain (linear mode) or the `offset` option as a factor.
	gain: f64,
	frame_len: usize,
	/// Input samples (interleaved) not yet gained, from absolute sample
	/// `held_start`.
	held: VecDeque<f64>,
	held_start: u64,
	/// Input received, in samples per channel.
	received: u64,
	/// Input not yet given to the meter / the frame loop.
	unmetered: Vec<f64>,
	limiter: Option<Limiter>,
	start_pts: Option<u64>,
	produced: u64,
	mode_used: Option<&'static str>,
}

impl Loudnorm {
	pub fn new(target_i: f64, target_lra: f64, target_tp: f64) -> Self {
		let mut weights = [0.0; 21];
		let sigma: f64 = 3.5;
		let c1 = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
		let c2 = 2.0 * sigma.powi(2);
		for (i, w) in weights.iter_mut().enumerate() {
			let x = i as f64 - 10.0;
			*w = c1 * (-(x * x) / c2).exp();
		}
		let total: f64 = weights.iter().sum();
		weights.iter_mut().for_each(|w| *w /= total);
		Self {
			target_i,
			target_lra,
			target_tp,
			measured: None,
			offset_db: 0.0,
			linear: true,
			dual_mono: false,
			print: PrintFormat::None,
			spec: None,
			stage: Stage::First,
			r128_in: None,
			r128_out: None,
			weights,
			delta: [1.0; 30],
			prev_delta: 1.0,
			index: 0,
			above_threshold: false,
			gain: 1.0,
			frame_len: 0,
			held: VecDeque::new(),
			held_start: 0,
			received: 0,
			unmetered: Vec::new(),
			limiter: None,
			start_pts: None,
			produced: 0,
			mode_used: None,
		}
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[
			&["I", "i"],
			&["LRA", "lra"],
			&["TP", "tp"],
			&["measured_I", "measured_i"],
			&["measured_LRA", "measured_lra"],
			&["measured_TP", "measured_tp"],
			&["measured_thresh"],
			&["offset"],
			&["linear"],
			&["dual_mono"],
			&["print_format"],
		])?;
		let ranged =
			|i: usize, name: &str, default: f64, lo: f64, hi: f64| -> std::result::Result<f64, String> {
				let x = match &v[i] {
					Some(s) => number::<f64>("loudnorm", name, s)?,
					None => default,
				};
				if !(lo..=hi).contains(&x) {
					return Err(format!("loudnorm: {name} must be {lo} to {hi}"));
				}
				Ok(x)
			};
		let mut l = Self::new(
			ranged(0, "I", -24.0, -70.0, -5.0)?,
			ranged(1, "LRA", 7.0, 1.0, 50.0)?,
			ranged(2, "TP", -2.0, -9.0, 0.0)?,
		);
		let m = Measured {
			i: ranged(3, "measured_I", 0.0, -99.0, 0.0)?,
			lra: ranged(4, "measured_LRA", 0.0, 0.0, 99.0)?,
			tp: ranged(5, "measured_TP", 99.0, -99.0, 99.0)?,
			thresh: ranged(6, "measured_thresh", -70.0, -99.0, 0.0)?,
		};
		l.measured = Some(m);
		l.offset_db = ranged(7, "offset", 0.0, -99.0, 99.0)?;
		if let Some(s) = &v[8] {
			l.linear = boolean("loudnorm", "linear", s)?;
		}
		if let Some(s) = &v[9] {
			l.dual_mono = boolean("loudnorm", "dual_mono", s)?;
		}
		l.print = match v[10].as_deref().unwrap_or("none") {
			"none" => PrintFormat::None,
			"summary" => PrintFormat::Summary,
			"json" => PrintFormat::Json,
			p => return Err(format!("loudnorm: invalid print_format '{p}' (none, summary, json)")),
		};
		Ok(l)
	}

	/// Uses a first pass's measurements (enables linear mode when it fits).
	pub fn with_measured(mut self, i: f64, lra: f64, tp: f64, thresh: f64) -> Self {
		self.measured = Some(Measured { i, lra, tp, thresh });
		self
	}

	pub fn with_print_format(mut self, print: PrintFormat) -> Self {
		self.print = print;
		self
	}

	fn measured(&self) -> Measured {
		self.measured.unwrap_or(Measured { i: 0.0, lra: 0.0, tp: 99.0, thresh: -70.0 })
	}

	/// Input and output measurements, once the stream has ended.
	pub fn stats(&self) -> Option<(LoudnessStats, LoudnessStats)> {
		Some((self.r128_in.as_ref()?.stats(), self.r128_out.as_ref()?.stats()))
	}

	fn channels(&self) -> usize {
		self.spec.map_or(1, |s| usize::from(s.channels))
	}

	fn gaussian(&self, center: usize) -> f64 {
		let start = (center + 30 - 10) % 30;
		(0..21).map(|k| self.delta[(start + k) % 30] * self.weights[k]).sum()
	}

	/// Gains `n` held samples by `gain_at(k)` and limits them into `out`.
	fn gain_held(&mut self, n: usize, gain_at: impl Fn(usize) -> f64, out: &mut Vec<f64>) {
		let ch = self.channels();
		let mut frame = vec![0.0; ch];
		let limiter = self.limiter.as_mut().expect("limiter");
		for k in 0..n {
			let g = gain_at(k) * self.gain;
			for f in frame.iter_mut() {
				*f = self.held.pop_front().unwrap_or(0.0) * g;
			}
			limiter.push(&frame, out);
		}
		self.held_start += n as u64;
	}

	fn first_frame(&mut self, out: &mut Vec<f64>) {
		let m = self.measured();
		let st = self.r128_in.as_ref().map_or(f64::NEG_INFINITY, EbuR128::short_term);
		let env = if st < m.thresh {
			self.above_threshold = false;
			if st <= -70.0 { 0.0 } else { self.target_i - m.i }
		} else {
			self.above_threshold = true;
			if st <= -70.0 { 0.0 } else { self.target_i - st }
		};
		self.delta = [10f64.powf(env / 20.0); 30];
		self.prev_delta = self.delta[self.index];
		// The first 210 ms (FFmpeg's limiter buffer) at the initial gain.
		let lead = (self.spec.map_or(0, |s| s.sample_rate) as usize * 210 / 1000)
			.min(self.held.len() / self.channels());
		let d = self.delta[self.index];
		self.gain_held(lead, |_| d, out);
		self.stage = Stage::Inner;
	}

	fn inner_frame(&mut self, out: &mut Vec<f64>) {
		let n = self.frame_len;
		let gain = self.gaussian((self.index + 10) % 30);
		let next = self.gaussian((self.index + 11) % 30);
		self.gain_held(n, |k| gain + (k as f64 / n as f64) * (next - gain), out);
		let Some(r_in) = self.r128_in.as_ref() else { return };
		let global = r_in.integrated();
		let shortterm = r_in.short_term();
		let relative = r_in.relative_threshold();
		let m = self.measured();
		if !self.above_threshold {
			if shortterm > m.thresh {
				self.prev_delta *= 1.0058;
			}
			let st_out = self.r128_out.as_ref().map_or(f64::NEG_INFINITY, EbuR128::short_term);
			if st_out >= self.target_i {
				self.above_threshold = true;
			}
		}
		let d = if shortterm < relative || shortterm <= -70.0 || !self.above_threshold {
			self.prev_delta
		} else {
			let dev = shortterm - global;
			let half = self.target_lra / 2.0;
			let env_global = if dev.abs() < half { dev } else { half * dev.signum() };
			10f64.powf((env_global + self.target_i - shortterm) / 20.0)
		};
		self.delta[self.index] = d;
		self.prev_delta = d;
		self.index = (self.index + 1) % 30;
	}

	fn output(&mut self, samples: Vec<f64>, out: &mut Vec<AudioFrame>) {
		if samples.is_empty() {
			return;
		}
		if let Some(r) = self.r128_out.as_mut() {
			r.add(&samples);
		}
		let Some(spec) = self.spec else { return };
		let data: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
		let mut frame = AudioFrame::new(
			data,
			spec.sample_rate,
			Channels::from_count(spec.channels),
			SampleFormat::F64,
			SampleLayout::Interleaved,
		);
		frame.pts =
			self.start_pts.map(|s| Time::new(s + self.produced, TimeBase::new(1, spec.sample_rate)));
		self.produced += frame.nb_samples as u64;
		out.push(frame);
	}

	/// Runs whole 100 ms frames through the dynamic algorithm.
	fn process(&mut self, out: &mut Vec<f64>) {
		let ch = self.channels();
		let n = self.frame_len;
		loop {
			let need = if self.stage == Stage::First { 30 * n } else { n };
			if self.unmetered.len() < need * ch {
				return;
			}
			let chunk: Vec<f64> = self.unmetered.drain(..need * ch).collect();
			if let Some(r) = self.r128_in.as_mut() {
				r.add(&chunk);
			}
			self.held.extend(chunk);
			if self.stage == Stage::First {
				self.first_frame(out);
			} else {
				self.inner_frame(out);
			}
		}
	}
}

impl AudioFilter for Loudnorm {
	fn name(&self) -> &'static str {
		"loudnorm"
	}

	fn configure(&mut self, input: &AudioSpec) -> Result<AudioSpec> {
		if input.channels == 0 || input.sample_rate < 10 {
			return Err(Message::Other("loudnorm: invalid sample rate or channel count"));
		}
		let ch = usize::from(input.channels);
		self.spec = Some(*input);
		self.r128_in = Some(EbuR128::new(input.sample_rate, ch, self.dual_mono));
		self.r128_out = Some(EbuR128::new(input.sample_rate, ch, self.dual_mono));
		self.frame_len = input.sample_rate as usize / 10;
		self.stage = Stage::First;
		self.gain = 10f64.powf(self.offset_db / 20.0);
		self.index = 0;
		self.held.clear();
		self.unmetered.clear();
		self.received = 0;
		self.produced = 0;
		self.start_pts = None;
		self.limiter = Some(Limiter::new(input.sample_rate, ch, 10f64.powf(self.target_tp / 20.0)));
		self.mode_used = Some("dynamic");
		if self.linear
			&& let Some(m) = self.measured
		{
			let offset = self.target_i - m.i;
			let offset_tp = m.tp + offset;
			if m.tp != 99.0
				&& m.thresh != -70.0
				&& m.lra != 0.0
				&& m.i != 0.0
				&& offset_tp <= self.target_tp
				&& m.lra <= self.target_lra
			{
				self.stage = Stage::Linear;
				self.gain = 10f64.powf(offset / 20.0);
				self.mode_used = Some("linear");
			}
		}
		Ok(AudioSpec::new(
			input.sample_rate,
			input.channels,
			SampleFormat::F64,
			SampleLayout::Interleaved,
		))
	}

	fn filter(&mut self, frame: AudioFrame, out: &mut Vec<AudioFrame>) -> Result<()> {
		let spec = self.spec.ok_or(Message::Other("loudnorm: not configured"))?;
		if frame.sample_rate != spec.sample_rate || frame.channels.count() != spec.channels {
			return Err(Message::Other("loudnorm: frame does not match the configured input"));
		}
		if self.start_pts.is_none() && self.received == 0 {
			let tb = TimeBase::new(1, spec.sample_rate);
			self.start_pts = frame.pts.map(|t| rescale_ticks(t.ticks(), t.base(), tb).unwrap_or(0));
		}
		let mut samples = Vec::with_capacity(frame.nb_samples * usize::from(spec.channels));
		for_each_sample(&frame, |s| samples.push(s.to_float()))?;
		self.received += frame.nb_samples as u64;
		if self.stage == Stage::Linear {
			if let Some(r) = self.r128_in.as_mut() {
				r.add(&samples);
			}
			let g = self.gain;
			samples.iter_mut().for_each(|v| *v *= g);
			self.output(samples, out);
			return Ok(());
		}
		self.unmetered.extend(samples);
		let mut limited = Vec::new();
		self.process(&mut limited);
		self.output(limited, out);
		Ok(())
	}

	fn flush(&mut self, out: &mut Vec<AudioFrame>) -> Result<()> {
		if self.spec.is_none() || self.stage == Stage::Linear {
			return Ok(());
		}
		let ch = self.channels();
		let rest = std::mem::take(&mut self.unmetered);
		if let Some(r) = self.r128_in.as_mut() {
			r.add(&rest);
		}
		self.held.extend(rest);
		let mut limited = Vec::new();
		let n = self.held.len() / ch;
		if self.stage == Stage::First {
			// Under 3 s: one gain for everything, as FFmpeg's fallback.
			let (global, peak) =
				self.r128_in.as_ref().map_or((f64::NEG_INFINITY, 0.0), |r| (r.integrated(), r.true_peak()));
			let mut g =
				if global.is_finite() { 10f64.powf((self.target_i - global) / 20.0) } else { 1.0 };
			let ceiling = 10f64.powf(self.target_tp / 20.0);
			if peak * g > ceiling && peak > 0.0 {
				g = ceiling / peak;
			}
			self.gain = 1.0;
			self.mode_used = Some("linear");
			self.gain_held(n, |_| g, &mut limited);
		} else {
			let g = self.gaussian((self.index + 10) % 30);
			self.gain_held(n, |_| g, &mut limited);
		}
		if let Some(l) = self.limiter.as_mut() {
			l.flush(&mut limited);
		}
		self.output(limited, out);
		Ok(())
	}

	fn report(&self) -> Option<String> {
		if self.print == PrintFormat::None {
			return None;
		}
		let (i, o) = self.stats()?;
		let kind = self.mode_used.unwrap_or("dynamic");
		// Rounded first, so a tiny negative prints as +0.0.
		let offset = ((self.target_i - o.integrated) * 100.0).round() / 100.0 + 0.0;
		Some(match self.print {
			PrintFormat::Json => format!(
				"{{\n\t\"input_i\" : \"{:.2}\",\n\t\"input_tp\" : \"{:.2}\",\n\t\"input_lra\" : \"{:.2}\",\n\t\"input_thresh\" : \"{:.2}\",\n\t\"output_i\" : \"{:.2}\",\n\t\"output_tp\" : \"{:.2}\",\n\t\"output_lra\" : \"{:.2}\",\n\t\"output_thresh\" : \"{:.2}\",\n\t\"normalization_type\" : \"{kind}\",\n\t\"target_offset\" : \"{:.2}\"\n}}",
				i.integrated,
				i.true_peak,
				i.range,
				i.threshold,
				o.integrated,
				o.true_peak,
				o.range,
				o.threshold,
				offset
			),
			_ => format!(
				"Input Integrated:   {:+6.1} LUFS\nInput True Peak:    {:+6.1} dBTP\nInput LRA:          {:6.1} LU\nInput Threshold:    {:+6.1} LUFS\n\nOutput Integrated:  {:+6.1} LUFS\nOutput True Peak:   {:+6.1} dBTP\nOutput LRA:         {:6.1} LU\nOutput Threshold:   {:+6.1} LUFS\n\nNormalization Type:   {}\nTarget Offset:      {:+6.1} LU",
				i.integrated,
				i.true_peak,
				i.range,
				i.threshold,
				o.integrated,
				o.true_peak,
				o.range,
				o.threshold,
				if kind == "linear" { "Linear" } else { "Dynamic" },
				offset
			),
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::process::filter::AudioChain;

	fn tone(rate: u32, seconds: f64, amp: impl Fn(f64) -> f64) -> Vec<f64> {
		let n = (f64::from(rate) * seconds) as usize;
		(0..n)
			.flat_map(|i| {
				let t = i as f64 / f64::from(rate);
				let v = amp(t) * (2.0 * std::f64::consts::PI * 997.0 * t).sin();
				[v, v]
			})
			.collect()
	}

	fn frames(samples: &[f64], rate: u32) -> Vec<AudioFrame> {
		samples
			.chunks(1024 * 2)
			.map(|c| {
				let data: Vec<u8> = c.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
				let mut f = AudioFrame::new(
					data,
					rate,
					Channels::Stereo,
					SampleFormat::F32,
					SampleLayout::Interleaved,
				);
				f.pts = Some(Time::new(0, TimeBase::new(1, rate)));
				f
			})
			.collect()
	}

	fn run(chain: &str, input: &[f64], rate: u32) -> (Vec<f64>, Vec<String>) {
		let mut c = AudioChain::parse(chain).unwrap();
		let mut out = Vec::new();
		for f in frames(input, rate) {
			out.extend(c.push(f).unwrap());
		}
		out.extend(c.flush().unwrap());
		let mut samples = Vec::new();
		for f in &out {
			samples.extend(f.data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())));
		}
		(samples, c.reports())
	}

	fn measure(x: &[f64], rate: u32) -> EbuR128 {
		let mut m = EbuR128::new(rate, 2, false);
		m.add(x);
		m
	}

	#[test]
	fn dynamic_mode_reaches_the_target_and_ceiling() {
		let rate = 48_000;
		// 12 s: quiet (-35 dBFS) then loud (-12 dBFS) halves.
		let input = tone(rate, 12.0, |t| if t < 6.0 { 0.018 } else { 0.25 });
		let (out, reports) = run("loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", &input, rate);
		assert_eq!(out.len(), input.len());
		let m = measure(&out, rate);
		assert!((m.integrated() + 16.0).abs() < 1.5, "{}", m.integrated());
		assert!(m.sample_peak() <= 10f64.powf(-1.5 / 20.0) + 1e-9);
		assert!(reports[0].contains("\"normalization_type\" : \"dynamic\""), "{}", reports[0]);
	}

	#[test]
	fn linear_mode_is_one_gain() {
		let rate = 44_100;
		let input = tone(rate, 6.0, |_| 0.1);
		let m = measure(&input, rate);
		let (i, lra, tp, th) = (
			m.integrated(),
			m.loudness_range().max(0.1),
			20.0 * m.true_peak().log10(),
			m.relative_threshold(),
		);
		let chain = format!(
			"loudnorm=I=-23:LRA=7:TP=-2:measured_I={i:.2}:measured_LRA={lra:.2}:measured_TP={tp:.2}:measured_thresh={th:.2}:print_format=summary"
		);
		let (out, reports) = run(&chain, &input, rate);
		let g = 10f64.powf((-23.0 - (i * 100.0).round() / 100.0) / 20.0);
		for (a, b) in out.iter().zip(&input) {
			assert!((a - (*b as f32 as f64) * g).abs() < 1e-9);
		}
		assert!(reports[0].contains("Normalization Type:   Linear"), "{}", reports[0]);
	}

	#[test]
	fn short_input_falls_back_to_linear() {
		let rate = 48_000;
		let input = tone(rate, 1.0, |_| 0.5);
		let (out, _) = run("loudnorm", &input, rate);
		assert_eq!(out.len(), input.len());
		let peak = out.iter().fold(0f64, |m, v| m.max(v.abs()));
		assert!(peak <= 10f64.powf(-2.0 / 20.0) + 1e-9);
		assert!(AudioChain::parse("loudnorm=I=-80").is_err());
		assert!(AudioChain::parse("loudnorm=print_format=xml").is_err());
	}
}
