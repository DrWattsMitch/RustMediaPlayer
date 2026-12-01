//! `fps`: converts to a constant frame rate by dropping or repeating
//! frames (FFmpeg's `vf_fps`; also what `-r` does on output).
//!
//! Options, positional: `fps` (default 25; a number, a fraction such as
//! `30000/1001`, or `ntsc`, `pal`, `film`, `ntsc-film`, `qntsc`, `qpal`,
//! `sntsc`, `spal`), `start_time` (seconds; earlier frames are dropped and
//! the output starts there), `round` (`near` by default, or `zero`, `inf`,
//! `down`, `up`: how input timestamps snap to output ticks) and
//! `eof_action` (`round`, the default, or `pass`).
//!
//! As in FFmpeg, every input timestamp is rescaled to the output time base
//! `1/fps` with the rounding mode; output frame `k` (stamped `k`) is the
//! latest input frame stamped at or before `k`, so frames are repeated to
//! fill gaps and dropped when several land on one tick. At the end of the
//! stream the last frame is repeated up to its end time, which RMP takes as
//! its timestamp plus the interval since the frame before it. Frames
//! without a timestamp pass through.

use std::collections::VecDeque;

use super::{FilterDesc, VideoFilter, VideoLink};
use crate::core::{Time, TimeBase, VideoFrame};
use crate::message::{Message, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rounding {
	Zero,
	Inf,
	Down,
	Up,
	#[default]
	Near,
}

impl Rounding {
	fn from_name(name: &str) -> Option<Self> {
		Some(match name {
			"zero" => Self::Zero,
			"inf" => Self::Inf,
			"down" => Self::Down,
			"up" => Self::Up,
			"near" => Self::Near,
			_ => return None,
		})
	}

	/// `a / b` rounded (`b > 0`), as `av_rescale_rnd`.
	fn div(self, a: i128, b: i128) -> i128 {
		let q = a.div_euclid(b);
		let r = a.rem_euclid(b);
		if r == 0 {
			return q;
		}
		match self {
			Self::Down => q,
			Self::Up => q + 1,
			Self::Zero => {
				if a < 0 {
					q + 1
				} else {
					q
				}
			}
			Self::Inf => {
				if a < 0 {
					q
				} else {
					q + 1
				}
			}
			// Halves away from zero.
			Self::Near => {
				if 2 * r > b || (2 * r == b && a >= 0) {
					q + 1
				} else {
					q
				}
			}
		}
	}
}

/// Parses an FFmpeg frame rate (`25`, `29.97`, `30000/1001`, `ntsc`) as
/// `(numerator, denominator)` frames per second.
pub fn parse_rate(text: &str) -> std::result::Result<(u32, u32), String> {
	let text = text.trim();
	let bad = || format!("invalid frame rate '{text}'");
	let named = match text {
		"ntsc" => Some((30000, 1001)),
		"pal" => Some((25, 1)),
		"qntsc" | "sntsc" => Some((30000, 1001)),
		"qpal" | "spal" => Some((25, 1)),
		"film" => Some((24, 1)),
		"ntsc-film" => Some((24000, 1001)),
		_ => None,
	};
	let (num, den) = if let Some(r) = named {
		r
	} else if let Some((n, d)) = text.split_once('/').or_else(|| text.split_once(':')) {
		(n.trim().parse::<u64>().map_err(|_| bad())?, d.trim().parse::<u64>().map_err(|_| bad())?)
	} else {
		let (int, frac) = text.split_once('.').unwrap_or((text, ""));
		if frac.len() > 6 || !frac.chars().all(|c| c.is_ascii_digit()) {
			return Err(bad());
		}
		let den = 10u64.pow(frac.len() as u32);
		let int: u64 = if int.is_empty() { 0 } else { int.parse().map_err(|_| bad())? };
		let frac: u64 = if frac.is_empty() { 0 } else { frac.parse().map_err(|_| bad())? };
		(int.checked_mul(den).and_then(|v| v.checked_add(frac)).ok_or_else(bad)?, den)
	};
	if num == 0 || den == 0 {
		return Err(bad());
	}
	let g = gcd(num, den);
	let (num, den) = (num / g, den / g);
	if num > u64::from(u32::MAX) || den > u64::from(u32::MAX) || num / den > 1000 {
		return Err(bad());
	}
	Ok((num as u32, den as u32))
}

fn gcd(a: u64, b: u64) -> u64 {
	if b == 0 { a } else { gcd(b, a % b) }
}

#[derive(Debug)]
pub struct Fps {
	rate: (u32, u32),
	rounding: Rounding,
	/// `eof_action=pass`: the end time rounds up.
	eof_pass: bool,
	start_time: Option<f64>,
	/// Up to two input frames, with their output-tick stamps.
	frames: VecDeque<(VideoFrame, i64)>,
	next_pts: Option<i64>,
	/// The last two input timestamps (to estimate the last frame's end).
	last_in: Option<Time>,
	interval: Option<Time>,
}

impl Fps {
	pub fn new(rate: (u32, u32), rounding: Rounding) -> Self {
		Self {
			rate,
			rounding,
			eof_pass: false,
			start_time: None,
			frames: VecDeque::new(),
			next_pts: None,
			last_in: None,
			interval: None,
		}
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[&["fps"], &["start_time"], &["round"], &["eof_action"]])?;
		let rate = parse_rate(v[0].as_deref().unwrap_or("25")).map_err(|e| format!("fps: {e}"))?;
		let rounding = match v[2].as_deref() {
			None => Rounding::Near,
			Some(r) => Rounding::from_name(r).ok_or_else(|| format!("fps: invalid round '{r}'"))?,
		};
		let mut fps = Self::new(rate, rounding);
		if let Some(s) = &v[1] {
			let s: f64 = super::number("fps", "start_time", s)?;
			if !s.is_finite() || s < 0.0 {
				return Err("fps: start_time must be 0 or more".into());
			}
			fps.start_time = Some(s);
		}
		fps.eof_pass = match v[3].as_deref().unwrap_or("round") {
			"round" => false,
			"pass" => true,
			e => return Err(format!("fps: invalid eof_action '{e}'")),
		};
		Ok(fps)
	}

	/// The output time base, `1/fps`.
	pub fn time_base(&self) -> TimeBase {
		TimeBase::new(self.rate.1, self.rate.0)
	}

	fn to_ticks(&self, t: Time, rounding: Rounding) -> i64 {
		let out = self.time_base();
		let (from, ticks) = (t.base(), i128::from(t.ticks()));
		let a = ticks * i128::from(from.num) * i128::from(out.den);
		let b = i128::from(from.den) * i128::from(out.num);
		rounding.div(a, b.max(1)).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
	}

	/// FFmpeg's `write_frame`: drops the first frame or outputs it at the
	/// next tick. `end` is the end-of-stream tick, once known.
	fn step(&mut self, end: Option<i64>, out: &mut Vec<VideoFrame>) {
		let next = self.next_pts.unwrap_or(0);
		let drop =
			(self.frames.len() == 2 && self.frames[1].1 <= next) || end.is_some_and(|e| e <= next);
		if drop {
			self.frames.pop_front();
			return;
		}
		let Some((frame, _)) = self.frames.front_mut() else { return };
		let mut copy = frame.clone();
		copy.pts = Some(Time::new(next.max(0) as u64, TimeBase::new(self.rate.1, self.rate.0)));
		out.push(copy);
		self.next_pts = Some(next + 1);
	}
}

impl VideoFilter for Fps {
	fn name(&self) -> &'static str {
		"fps"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		self.frames.clear();
		self.next_pts = None;
		self.last_in = None;
		self.interval = None;
		Ok(VideoLink { frame_time_base: Some(self.time_base()), ..input.clone() })
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		let Some(pts) = frame.pts else {
			out.push(frame);
			return Ok(());
		};
		if let Some(last) = self.last_in {
			let last = last.rescale(pts.base()).ok_or(Message::Other("fps: bad timestamp"))?;
			if let Some(d) = pts.checked_sub(last).filter(|d| d.ticks() > 0) {
				self.interval = Some(d);
			}
		}
		self.last_in = Some(pts);
		let tick = self.to_ticks(pts, self.rounding);
		if self.next_pts.is_none() {
			self.next_pts = Some(match self.start_time {
				Some(s) => {
					let base = self.time_base();
					let a = (s * 1e6).round() as i128 * i128::from(base.den);
					self.rounding.div(a, 1_000_000 * i128::from(base.num)) as i64
				}
				None => tick,
			});
		}
		self.frames.push_back((frame, tick));
		while self.frames.len() == 2 {
			self.step(None, out);
		}
		Ok(())
	}

	fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
		let Some(&(_, last_tick)) = self.frames.back() else { return Ok(()) };
		let end = match (self.last_in, self.interval) {
			(Some(last), Some(d)) => match last.checked_add(d) {
				Some(t) => self.to_ticks(t, if self.eof_pass { Rounding::Up } else { self.rounding }),
				None => last_tick + 1,
			},
			_ => last_tick.max(self.next_pts.unwrap_or(last_tick)) + 1,
		};
		while !self.frames.is_empty() {
			self.step(Some(end), out);
		}
		self.next_pts = None;
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Keyframe, Pixel};
	use crate::process::filter::VideoChain;

	fn frame(value: u8, pts: u64, tb: TimeBase) -> VideoFrame {
		VideoFrame::from_packed(
			vec![value; 4],
			2,
			2,
			Pixel::from_name("gray").unwrap(),
			Keyframe::Key,
			Some(Time::new(pts, tb)),
		)
	}

	fn run(chain: &str, input: &[(u8, u64)], tb: TimeBase) -> Vec<(u8, u64)> {
		let mut c = VideoChain::parse(chain).unwrap();
		let mut out = Vec::new();
		for &(v, pts) in input {
			out.extend(c.push(frame(v, pts, tb)).unwrap());
		}
		out.extend(c.flush().unwrap());
		out.iter().map(|f| (f.data()[0], f.pts.unwrap().ticks())).collect()
	}

	#[test]
	fn rates() {
		assert_eq!(parse_rate("30000/1001").unwrap(), (30000, 1001));
		assert_eq!(parse_rate("29.97").unwrap(), (2997, 100));
		assert_eq!(parse_rate("ntsc").unwrap(), (30000, 1001));
		assert_eq!(parse_rate("50").unwrap(), (50, 1));
		assert!(parse_rate("0").is_err());
		assert!(parse_rate("abc").is_err());
	}

	#[test]
	fn halves_the_rate() {
		// 50 fps -> 25 fps: every other frame (near rounding keeps the
		// later frame of each pair landing on one tick... as FFmpeg).
		let tb = TimeBase::new(1, 50);
		let input: Vec<(u8, u64)> = (0..6).map(|i| (i as u8, i)).collect();
		let out = run("fps=25", &input, tb);
		// Ticks: 0, 1 (0.5 -> 1), 1, 2 (1.5 -> 2), 2, 3 (2.5 -> 3).
		assert_eq!(out, vec![(0, 0), (2, 1), (4, 2)]);
	}

	#[test]
	fn doubles_the_rate_and_pads_the_end() {
		let tb = TimeBase::new(1, 10);
		let out = run("fps=fps=20", &[(1, 0), (2, 1), (3, 2)], tb);
		assert_eq!(out, vec![(1, 0), (1, 1), (2, 2), (2, 3), (3, 4), (3, 5)]);
	}

	#[test]
	fn fills_gaps_and_starts_late() {
		let tb = TimeBase::new(1, 1000);
		let out = run("fps=10", &[(1, 0), (2, 300), (3, 400)], tb);
		assert_eq!(out, vec![(1, 0), (1, 1), (1, 2), (2, 3), (3, 4)]);
		let out = run("fps=10:start_time=0.2", &[(1, 0), (2, 300), (3, 400)], tb);
		assert_eq!(out, vec![(1, 2), (2, 3), (3, 4)]);
		let out = run("fps=10:round=down", &[(1, 0), (2, 190)], tb);
		assert_eq!(out, vec![(1, 0), (2, 1), (2, 2)]);
	}
}
