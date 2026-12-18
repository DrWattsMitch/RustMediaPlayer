//! `overlay`: draws a second video (a logo, a picture-in-picture, a
//! watermark) over the main one at `x`, `y`, with its alpha channel
//! (FFmpeg's `vf_overlay`).
//!
//! The second input is a [`VideoSource`]: on the command line, the second
//! `-i` (`rmp -i main.mp4 -i logo.y4m -vf overlay=W-w-10:10 out.mp4`, or the
//! same with `-filter_complex "[0:v][1:v]overlay=..."`).
//!
//! Options, positional: `x`, `y` (default `0`), then `eof_action`
//! (`repeat`, the default: keep showing the last overlay frame; `endall`:
//! end the output with the overlay; `pass`: show the main video alone),
//! `eval` (`frame`, the default, re-evaluates `x`/`y` for every frame;
//! `init` once), `shortest` (`1` = `eof_action=endall`), `repeatlast`
//! (`0` = `eof_action=pass`) and `format` (accepted; RMP always blends in
//! the main video's own format). `x` and `y` are expressions over
//! `main_w`/`W`, `main_h`/`H`, `overlay_w`/`w`, `overlay_h`/`h`, `hsub`,
//! `vsub`, `x`, `y`, `n` (frame number) and `t` (time in seconds), so
//! `overlay=x='if(gte(t,2),10,NAN)'` shows the overlay from 2 s on (a `NaN`
//! position hides it, as in FFmpeg).
//!
//! Timing follows FFmpeg's frame sync: each main frame is drawn over by the
//! latest overlay frame stamped at or before it; main frames before the
//! first overlay frame pass through untouched.
//!
//! Blending: the overlay is converted to YUVA 4:4:4 (for YUV and grey main
//! video, with the converter's BT.601 limited-range default) or RGBA (for
//! RGB main video), then every component is mixed as
//! `main·(1−α) + overlay·α`. Subsampled chroma uses the mean alpha over
//! the chroma block and the alpha-weighted mean overlay chroma, so the
//! edges of a logo stay clean in 4:2:0. A main alpha channel becomes
//! `α + main_α·(1−α)`. Positions are rounded down to the chroma
//! subsampling, as in FFmpeg.

use std::cmp::Ordering;

use super::expr::Expr;
use super::planes::{check_frame, geometry, get, put};
use super::{FilterDesc, VideoFilter, VideoLink, boolean};
use crate::core::{BufferPool, Pixel, PixelFormat, Time, VideoFrame};
use crate::message::{Message, Result};
use crate::process::{VideoConverter, VideoOptions, VideoSpec};

/// Where the second input's frames come from.
pub trait VideoSource: Send {
	/// The next frame, or `None` at the end.
	fn next_frame(&mut self) -> Result<Option<VideoFrame>>;
}

/// A fixed list of frames (a still picture is a list of one).
#[derive(Debug, Default)]
pub struct FrameList(pub std::collections::VecDeque<VideoFrame>);

impl FrameList {
	pub fn new(frames: impl IntoIterator<Item = VideoFrame>) -> Self {
		Self(frames.into_iter().collect())
	}
}

impl VideoSource for FrameList {
	fn next_frame(&mut self) -> Result<Option<VideoFrame>> {
		Ok(self.0.pop_front())
	}
}

const VARS: &[&str] = &[
	"main_w",
	"W",
	"main_h",
	"H",
	"overlay_w",
	"w",
	"overlay_h",
	"h",
	"hsub",
	"vsub",
	"x",
	"y",
	"n",
	"pos",
	"t",
];
const MAIN_W: usize = 0;
const MAIN_H: usize = 2;
const OVERLAY_W: usize = 4;
const OVERLAY_H: usize = 6;
const HSUB: usize = 8;
const VSUB: usize = 9;
const X: usize = 10;
const Y: usize = 11;
const N: usize = 12;
const POS: usize = 13;
const T: usize = 14;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EofAction {
	Repeat,
	EndAll,
	Pass,
}

/// The current overlay picture, converted for blending.
struct Picture {
	width: usize,
	height: usize,
	/// YUVA: Y, U, V, A planes (`width * height` each); RGBA: one packed
	/// plane.
	data: Vec<u8>,
	pts: Option<Time>,
	/// The overlay frame was concealed by its decoder.
	corrupt: bool,
}

pub struct Overlay {
	x: Expr,
	y: Expr,
	eof: EofAction,
	per_frame: bool,
	vars: Vec<f64>,
	source: Option<Box<dyn VideoSource>>,
	/// The overlay frame drawn now, and the next one (not yet due).
	current: Option<Picture>,
	ahead: Option<VideoFrame>,
	ended: bool,
	/// The last overlay frame's end, once the source has ended.
	last_end: Option<Time>,
	last_interval: Option<Time>,
	converter: Option<VideoConverter>,
	main: Option<VideoLink>,
	frames: u64,
	/// Position evaluated once (`eval=init`).
	fixed: Option<(i64, i64)>,
	pool: BufferPool,
}

impl std::fmt::Debug for Overlay {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("Overlay")
			.field("x", &self.x.to_string())
			.field("y", &self.y.to_string())
			.finish()
	}
}

/// Compares two timestamps in any time bases.
pub(crate) fn cmp_time(a: Time, b: Time) -> Ordering {
	let l = u128::from(a.ticks()) * u128::from(a.base().num) * u128::from(b.base().den);
	let r = u128::from(b.ticks()) * u128::from(b.base().num) * u128::from(a.base().den);
	l.cmp(&r)
}

/// `(x + 128) * 257 >> 16`: `x / 255` rounded, for `x <= 255 * 255`
/// (FFmpeg's `FAST_DIV255`).
#[inline]
fn div255(x: u32) -> u32 {
	((x + 128) * 257) >> 16
}

/// `d·(1−α) + s·α` at any depth, `alpha` in 0-255.
#[inline]
fn mix(d: u16, s: u16, alpha: u32) -> u16 {
	let v = u64::from(d) * u64::from(255 - alpha) + u64::from(s) * u64::from(alpha);
	((v + 127) / 255) as u16
}

impl Overlay {
	pub fn new(x: &str, y: &str, eof: EofAction) -> std::result::Result<Self, String> {
		let parse = |s: &str| Expr::parse(s, VARS).map_err(|e| format!("overlay: {e}"));
		Ok(Self {
			x: parse(x)?,
			y: parse(y)?,
			eof,
			per_frame: true,
			vars: vec![f64::NAN; VARS.len()],
			source: None,
			current: None,
			ahead: None,
			ended: false,
			last_end: None,
			last_interval: None,
			converter: None,
			main: None,
			frames: 0,
			fixed: None,
			pool: BufferPool::default(),
		})
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[
			&["x"],
			&["y"],
			&["eof_action"],
			&["eval"],
			&["shortest"],
			&["format"],
			&["repeatlast"],
			&["alpha"],
		])?;
		let mut eof = match v[2].as_deref().unwrap_or("repeat") {
			"repeat" | "0" => EofAction::Repeat,
			"endall" | "1" => EofAction::EndAll,
			"pass" | "2" => EofAction::Pass,
			e => return Err(format!("overlay: invalid eof_action '{e}'")),
		};
		if let Some(r) = &v[6]
			&& !boolean("overlay", "repeatlast", r)?
		{
			eof = EofAction::Pass;
		}
		if let Some(s) = &v[4]
			&& boolean("overlay", "shortest", s)?
		{
			eof = EofAction::EndAll;
		}
		if let Some(a) = v[7].as_deref()
			&& a != "straight"
		{
			return Err("overlay: only alpha=straight is supported".into());
		}
		let mut o = Self::new(v[0].as_deref().unwrap_or("0"), v[1].as_deref().unwrap_or("0"), eof)?;
		o.per_frame = match v[3].as_deref().unwrap_or("frame") {
			"frame" => true,
			"init" => false,
			e => return Err(format!("overlay: invalid eval '{e}'")),
		};
		Ok(o)
	}

	/// Sets the second input.
	pub fn with_source(mut self, source: Box<dyn VideoSource>) -> Self {
		self.source = Some(source);
		self
	}

	fn rgb_main(&self) -> bool {
		self.main.as_ref().is_some_and(|m| m.pixel.format.is_rgb())
	}

	fn pull(&mut self) -> Result<()> {
		if self.ahead.is_none() && !self.ended {
			let source = self.source.as_mut().ok_or(Message::Other("overlay: no second input"))?;
			match source.next_frame()? {
				Some(f) => self.ahead = Some(f),
				None => {
					self.ended = true;
					let last = self.current.as_ref().and_then(|c| c.pts);
					self.last_end = last.map(|l| match self.last_interval {
						Some(d) => l.rescale(d.base()).and_then(|l| l.checked_add(d)).unwrap_or(l),
						None => l,
					});
				}
			}
		}
		Ok(())
	}

	fn take_ahead(&mut self) -> Result<()> {
		let Some(frame) = self.ahead.take() else { return Ok(()) };
		check_frame(&frame, "overlay")?;
		if let (Some(prev), Some(now)) = (self.current.as_ref().and_then(|c| c.pts), frame.pts)
			&& let Some(prev) = prev.rescale(now.base())
		{
			self.last_interval = now.checked_sub(prev).filter(|d| d.ticks() > 0);
		}
		let target =
			Pixel::from_name(if self.rgb_main() { "rgba" } else { "yuva444p" }).unwrap_or_default();
		let spec = VideoSpec::of(&frame);
		let out = VideoSpec::new(frame.width, frame.height, target);
		if self.converter.as_ref().is_none_or(|c| c.input() != &spec || c.output() != &out) {
			self.converter = Some(VideoConverter::new(spec, out, VideoOptions::default())?);
		}
		let converted = self.converter.as_ref().ok_or(Message::Other("overlay"))?.convert(&frame)?;
		self.current = Some(Picture {
			width: frame.width as usize,
			height: frame.height as usize,
			data: converted.into_packed(),
			pts: frame.pts,
			corrupt: frame.corrupt,
		});
		Ok(())
	}

	/// Brings the overlay up to main time `t`. Returns `false` when the
	/// overlay should not be drawn.
	fn sync(&mut self, t: Option<Time>) -> Result<bool> {
		self.pull()?;
		match t {
			Some(t) => {
				while let Some(a) = &self.ahead {
					if a.pts.is_some_and(|p| cmp_time(p, t) == Ordering::Greater) {
						break;
					}
					self.take_ahead()?;
					self.pull()?;
				}
			}
			// No timestamps: one overlay frame per main frame.
			None => {
				if self.ahead.is_some() {
					self.take_ahead()?;
					self.pull()?;
				}
			}
		}
		if self.current.is_none() {
			return Ok(false);
		}
		if self.ended && self.ahead.is_none() && self.eof != EofAction::Repeat {
			let past = match (t, self.last_end, self.current.as_ref().and_then(|c| c.pts)) {
				(Some(t), Some(end), Some(last)) if cmp_time(end, last) == Ordering::Greater => {
					cmp_time(t, end) != Ordering::Less
				}
				(Some(t), _, Some(last)) => cmp_time(t, last) == Ordering::Greater,
				_ => true,
			};
			return Ok(!past);
		}
		Ok(true)
	}

	fn position(&mut self, t: Option<Time>, pic: (usize, usize)) -> (i64, i64) {
		if let Some(p) = self.fixed {
			return p;
		}
		let v = &mut self.vars;
		v[OVERLAY_W] = pic.0 as f64;
		v[OVERLAY_W + 1] = pic.0 as f64;
		v[OVERLAY_H] = pic.1 as f64;
		v[OVERLAY_H + 1] = pic.1 as f64;
		v[N] = self.frames as f64;
		v[T] = t.map_or(f64::NAN, |t| t.as_seconds());
		v[POS] = f64::NAN;
		v[X] = self.x.eval(v);
		v[Y] = self.y.eval(v);
		v[X] = self.x.eval(v);
		let (hs, vs) = (v[HSUB] as i64, v[VSUB] as i64);
		// FFmpeg's normalize_xy: NaN hides, truncate, align to chroma.
		let norm = |d: f64, sub: i64| {
			if d.is_nan() { i64::from(i32::MAX) } else { (d.clamp(-1e9, 1e9) as i64) & !(sub - 1) }
		};
		let p = (norm(v[X], hs), norm(v[Y], vs));
		if !self.per_frame {
			self.fixed = Some(p);
		}
		p
	}

	fn blend(&self, frame: &VideoFrame, pic: &Picture, ox: i64, oy: i64) -> Result<VideoFrame> {
		let geom = geometry(&frame.pixel, frame.width, frame.height);
		let total: usize = geom.iter().map(|g| g.size()).sum();
		let mut buffer = self.pool.take_empty(total);
		let data = buffer.vec_mut();
		for (i, g) in geom.iter().enumerate() {
			let src = frame.plane(i).ok_or(Message::Other("overlay: missing plane"))?;
			for row in src.rows_iter().take(g.height) {
				data.extend_from_slice(&row[..g.row_bytes()]);
			}
		}
		let (pw, ph) = (pic.width as i64, pic.height as i64);
		let depth = u32::from(frame.pixel.depth);
		let scale = |v: u8| u16::from(v) << (depth - 8);
		let mut at = 0;
		for (i, g) in geom.iter().enumerate() {
			let plane = &mut data[at..at + g.size()];
			at += g.size();
			let (sx, sy) = g.shift;
			let rb = g.row_bytes();
			// The block of overlay pixels behind one sample of this plane.
			let (bw, bh) = (1i64 << sx, 1i64 << sy);
			let x0 = (ox.max(0) >> sx).max(0);
			let y0 = (oy.max(0) >> sy).max(0);
			let x1 = ((ox + pw + bw - 1) >> sx).min(g.width as i64);
			let y1 = ((oy + ph + bh - 1) >> sy).min(g.height as i64);
			for py in y0..y1 {
				let row = &mut plane[py as usize * rb..(py as usize + 1) * rb];
				for px in x0..x1 {
					// Mean alpha over the block, alpha-weighted components.
					let (mut a_sum, mut n) = (0u32, 0u32);
					let mut comp = [0u32; 4];
					for by in 0..bh {
						for bx in 0..bw {
							let (lx, ly) = ((px << sx) + bx - ox, (py << sy) + by - oy);
							n += 1;
							if lx < 0 || ly < 0 || lx >= pw || ly >= ph {
								continue;
							}
							let k = (ly * pw + lx) as usize;
							let size = pic.width * pic.height;
							let (a, c) = if pic.data.len() == size * 4 && self.rgb_main() {
								let p = &pic.data[4 * k..4 * k + 4];
								(u32::from(p[3]), [p[0], p[1], p[2], p[3]])
							} else {
								let d = &pic.data;
								(u32::from(d[3 * size + k]), [d[k], d[size + k], d[2 * size + k], d[3 * size + k]])
							};
							a_sum += a;
							for (acc, &v) in comp.iter_mut().zip(&c) {
								*acc += u32::from(v) * a;
							}
						}
					}
					if a_sum == 0 {
						continue;
					}
					let alpha = (a_sum + n / 2) / n;
					let avg = |c: u32| ((c + a_sum / 2) / a_sum) as u8;
					let base = px as usize * g.step;
					match frame.pixel.format {
						f if f.is_rgb() => {
							let order: &[usize] = match f {
								PixelFormat::RGB24 | PixelFormat::RGBA => &[0, 1, 2],
								_ => &[2, 1, 0],
							};
							for (c, &o) in order.iter().enumerate() {
								let d = u16::from(row[base + c]);
								row[base + c] = mix(d, u16::from(avg(comp[o])), alpha) as u8;
							}
							if f.has_alpha() {
								let d = u32::from(row[base + 3]);
								row[base + 3] = (alpha + div255(d * (255 - alpha))).min(255) as u8;
							}
						}
						PixelFormat::NV12 if i == 1 => {
							for c in 0..2 {
								let d = get(row, base + c, 1);
								put(row, base + c, 1, mix(d, u16::from(avg(comp[1 + c])), alpha));
							}
						}
						PixelFormat::YUVA444 if i == 3 => {
							let max = (1u32 << depth) - 1;
							let d = u32::from(get(row, base, g.bytes));
							let v = (alpha * max + 127) / 255 + d * (255 - alpha) / 255;
							put(row, base, g.bytes, v.min(max) as u16);
						}
						_ => {
							let s = scale(avg(comp[i.min(2)]));
							let d = get(row, base, g.bytes);
							put(row, base, g.bytes, mix(d, s, alpha));
						}
					}
				}
			}
		}
		// Concealed pixels from either input end up in the picture.
		let out = VideoFrame::from_packed(
			buffer.freeze(),
			frame.width,
			frame.height,
			frame.pixel.clone(),
			frame.keyframe,
			frame.pts,
		);
		Ok(out.with_corrupt(frame.corrupt || pic.corrupt))
	}
}

impl VideoFilter for Overlay {
	fn name(&self) -> &'static str {
		"overlay"
	}

	fn set_source(&mut self, source: Box<dyn VideoSource>) -> bool {
		self.source = Some(source);
		true
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		if self.source.is_none() {
			return Err(Message::Other("overlay needs a second input (a second -i)"));
		}
		let (sx, sy) = input.pixel.format.chroma_shift();
		let v = &mut self.vars;
		v.fill(f64::NAN);
		for (at, val) in [(MAIN_W, input.width), (MAIN_H, input.height)] {
			v[at] = f64::from(val);
			v[at + 1] = f64::from(val);
		}
		v[HSUB] = f64::from(1u32 << sx);
		v[VSUB] = f64::from(1u32 << sy);
		self.main = Some(input.clone());
		self.fixed = None;
		self.converter = None;
		Ok(input.clone())
	}

	fn inputs_needed(&self) -> Vec<usize> {
		if self.source.is_none() { vec![1] } else { Vec::new() }
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		check_frame(&frame, "overlay")?;
		let t = frame.pts;
		let show = self.sync(t)?;
		if !show {
			if self.ended && self.eof == EofAction::EndAll && self.current.is_some() {
				return Ok(());
			}
			self.frames += 1;
			out.push(frame);
			return Ok(());
		}
		let size = self.current.as_ref().map(|p| (p.width, p.height)).unwrap_or_default();
		let (x, y) = self.position(t, size);
		self.frames += 1;
		let pic = self.current.as_ref().ok_or(Message::Other("overlay"))?;
		let visible = x < i64::from(frame.width)
			&& y < i64::from(frame.height)
			&& x + pic.width as i64 > 0
			&& y + pic.height as i64 > 0;
		if !visible {
			out.push(frame);
			return Ok(());
		}
		out.push(self.blend(&frame, pic, x, y)?);
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Keyframe, TimeBase};
	use crate::process::filter::VideoChain;

	fn frame(w: u32, h: u32, pixel: &str, data: Vec<u8>, pts: Option<u64>) -> VideoFrame {
		let tb = TimeBase::new(1, 10);
		VideoFrame::from_packed(
			data,
			w,
			h,
			Pixel::from_name(pixel).unwrap(),
			Keyframe::Key,
			pts.map(|p| Time::new(p, tb)),
		)
	}

	fn chain(text: &str, logo: Vec<VideoFrame>) -> VideoChain {
		let mut c = VideoChain::parse(text).unwrap();
		assert!(c.set_source(Box::new(FrameList::new(logo))));
		c
	}

	#[test]
	fn opaque_and_translucent_rgba_on_rgb() {
		let logo = frame(1, 1, "rgba", vec![255, 0, 0, 255], Some(0));
		let mut c = chain("overlay=1:0", vec![logo]);
		let out = c.push(frame(2, 1, "rgb24", vec![0, 0, 0, 10, 20, 30], Some(0))).unwrap().remove(0);
		assert_eq!(&out.data()[..], &[0, 0, 0, 255, 0, 0]);
		let logo = frame(1, 1, "rgba", vec![200, 100, 0, 128], Some(0));
		let mut c = chain("overlay", vec![logo]);
		let out = c.push(frame(1, 1, "bgra", vec![0, 0, 0, 0], Some(0))).unwrap().remove(0);
		// B, G, R mixed half-way; alpha 128 over 0.
		assert_eq!(&out.data()[..], &[0, 50, 100, 128]);
	}

	#[test]
	fn yuv420_luma_and_block_chroma() {
		// A 1x2 opaque red logo at (2, 0) on a 4x2 black 4:2:0 picture:
		// luma gets red's 81 there, the chroma block under it is half covered.
		let main =
			frame(4, 2, "yuv420p", vec![16, 16, 16, 16, 16, 16, 16, 16, 128, 128, 128, 128], Some(0));
		let logo = frame(1, 2, "rgba", vec![255, 0, 0, 255, 255, 0, 0, 255], Some(0));
		let mut c = chain("overlay=x=2:y=0", vec![logo]);
		let out = c.push(main).unwrap().remove(0);
		let d = out.data();
		assert_eq!(&d[..8], &[16, 16, 81, 16, 16, 16, 81, 16]);
		// Red: U 90, V 240, mixed at alpha 1/2 with 128.
		assert_eq!(d[8], 128);
		assert_eq!(d[9], 109);
		assert_eq!(d[11], 184);
	}

	#[test]
	fn timing_eof_and_expressions() {
		let logos =
			vec![frame(1, 1, "gray", vec![100], Some(2)), frame(1, 1, "gray", vec![200], Some(4))];
		let mut c = chain("overlay=x='if(gte(t,0.5),0,NAN)'", logos.clone());
		let mut got = Vec::new();
		for pts in 0..7 {
			got.push(c.push(frame(1, 1, "gray", vec![16], Some(pts))).unwrap().remove(0).data()[0]);
		}
		// Before the first overlay frame and before t = 0.5 s: untouched.
		assert_eq!(got, vec![16, 16, 16, 16, 16, 200, 200]);
		let mut c = chain("overlay=eof_action=pass", logos.clone());
		let got: Vec<u8> = (0..8)
			.map(|p| c.push(frame(1, 1, "gray", vec![16], Some(p))).unwrap()[0].data()[0])
			.collect();
		assert_eq!(got, vec![16, 16, 100, 100, 200, 200, 16, 16]);
		let mut c = chain("overlay=shortest=1", logos);
		let n: usize =
			(0..8).map(|p| c.push(frame(1, 1, "gray", vec![16], Some(p))).unwrap().len()).sum();
		assert_eq!(n, 6);
		assert!(
			VideoChain::parse("overlay")
				.unwrap()
				.configure(&VideoLink::of(&frame(1, 1, "gray", vec![0], None)))
				.is_err()
		);
	}
}
