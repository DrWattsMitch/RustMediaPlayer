//! `crop`: cuts a `w` x `h` window at `x`, `y` out of each picture
//! (FFmpeg's `vf_crop`).
//!
//! Options, in positional order: `w`/`out_w` (default `iw`), `h`/`out_h`
//! (`ih`), `x` (`(in_w-out_w)/2`), `y` (`(in_h-out_h)/2`), `keep_aspect`
//! (accepted; RMP carries no sample aspect ratio) and `exact`. The sizes
//! are expressions over `in_w`/`iw`, `in_h`/`ih`, `out_w`/`ow`,
//! `out_h`/`oh`, `a`, `sar`, `dar`, `hsub`, `vsub`; `x` and `y` are
//! re-evaluated for every frame and may also use `n` (frame number), `t`
//! (timestamp in seconds) and each other, so a crop window can move.
//!
//! As in FFmpeg, values are rounded to the nearest integer, the window is
//! clamped inside the picture and, unless `exact=1`, the size and position
//! are rounded down to the chroma subsampling (even for 4:2:0) so chroma
//! stays aligned with luma.
//!
//! Cropping never copies: the output frame's planes are views into the
//! input's buffers at an offset ([`crate::core::PlaneRef`]), as FFmpeg moves
//! `data[]` pointers.

use super::expr::Expr;
use super::planes::{check_frame, geometry};
use super::{FilterDesc, VideoFilter, VideoLink, boolean};
use crate::core::{PlaneRef, VideoFrame};
use crate::message::{Message, Result};

const VARS: &[&str] = &[
	"in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "a", "sar", "dar", "hsub", "vsub", "x",
	"y", "n", "pos", "t",
];
const IN_W: usize = 0;
const IN_H: usize = 2;
const OUT_W: usize = 4;
const OUT_H: usize = 6;
const A: usize = 8;
const SAR: usize = 9;
const DAR: usize = 10;
const HSUB: usize = 11;
const VSUB: usize = 12;
const X: usize = 13;
const Y: usize = 14;
const N: usize = 15;
const POS: usize = 16;
const T: usize = 17;

#[derive(Debug, Clone)]
pub struct Crop {
	w: Expr,
	h: Expr,
	x: Expr,
	y: Expr,
	exact: bool,
	vars: Vec<f64>,
	/// Configured output size and subsampling shifts.
	size: (u32, u32),
	shift: (u32, u32),
	input: Option<VideoLink>,
	frames: u64,
}

fn set(vars: &mut [f64], at: usize, v: f64) {
	// Each variable has a long and a short name, side by side.
	vars[at] = v;
	vars[at + 1] = v;
}

/// FFmpeg's `normalize_double`: round to nearest (ties to even, as `lrint`).
fn to_int(v: f64) -> Option<i64> {
	(v.is_finite() && v.abs() < f64::from(i32::MAX)).then(|| v.round_ties_even() as i64)
}

impl Crop {
	/// A crop with expressions for size and position.
	pub fn new(w: &str, h: &str, x: &str, y: &str, exact: bool) -> std::result::Result<Self, String> {
		let parse = |s: &str| Expr::parse(s, VARS).map_err(|e| format!("crop: {e}"));
		Ok(Self {
			w: parse(w)?,
			h: parse(h)?,
			x: parse(x)?,
			y: parse(y)?,
			exact,
			vars: vec![f64::NAN; VARS.len()],
			size: (0, 0),
			shift: (0, 0),
			input: None,
			frames: 0,
		})
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[
			&["out_w", "w"],
			&["out_h", "h"],
			&["x"],
			&["y"],
			&["keep_aspect"],
			&["exact"],
		])?;
		if let Some(k) = &v[4] {
			boolean("crop", "keep_aspect", k)?;
		}
		let exact = v[5].as_deref().map(|e| boolean("crop", "exact", e)).transpose()?.unwrap_or(false);
		Self::new(
			v[0].as_deref().unwrap_or("iw"),
			v[1].as_deref().unwrap_or("ih"),
			v[2].as_deref().unwrap_or("(in_w-out_w)/2"),
			v[3].as_deref().unwrap_or("(in_h-out_h)/2"),
			exact,
		)
	}

	/// The window for the next frame: `(x, y)`.
	fn position(&mut self, frame: &VideoFrame) -> Result<(u32, u32)> {
		let link = self.input.as_ref().ok_or(Message::Other("crop: not configured"))?;
		let (iw, ih) = (i64::from(link.width), i64::from(link.height));
		let (w, h) = (i64::from(self.size.0), i64::from(self.size.1));
		self.vars[N] = self.frames as f64;
		self.vars[T] = frame.pts.map_or(f64::NAN, |t| t.as_seconds());
		self.vars[POS] = f64::NAN;
		self.vars[X] = self.x.eval(&self.vars);
		self.vars[Y] = self.y.eval(&self.vars);
		// Again: x may be expressed from y.
		self.vars[X] = self.x.eval(&self.vars);
		let mut x = to_int(self.vars[X]).ok_or(Message::Other("crop: x is not a number"))?;
		let mut y = to_int(self.vars[Y]).ok_or(Message::Other("crop: y is not a number"))?;
		x = x.max(0);
		y = y.max(0);
		if x + w > iw {
			x = iw - w;
		}
		if y + h > ih {
			y = ih - h;
		}
		if !self.exact {
			x &= !((1i64 << self.shift.0) - 1);
			y &= !((1i64 << self.shift.1) - 1);
		}
		Ok((x as u32, y as u32))
	}
}

impl VideoFilter for Crop {
	fn name(&self) -> &'static str {
		"crop"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		let (iw, ih) = (f64::from(input.width), f64::from(input.height));
		let shift = input.pixel.format.chroma_shift();
		let v = &mut self.vars;
		v.fill(f64::NAN);
		set(v, IN_W, iw);
		set(v, IN_H, ih);
		v[A] = iw / ih;
		v[SAR] = 1.0;
		v[DAR] = iw / ih;
		v[HSUB] = f64::from(1u32 << shift.0);
		v[VSUB] = f64::from(1u32 << shift.1);
		// w, then h (which may use ow), then w again (which may use oh).
		let w = self.w.eval(v);
		set(v, OUT_W, w);
		let h = self.h.eval(v);
		set(v, OUT_H, h);
		let w = self.w.eval(v);
		set(v, OUT_W, w);
		let bad = Message::Other("crop: the size is not a number");
		let (mut w, mut h) =
			(to_int(w).ok_or(bad)?, to_int(h).ok_or(Message::Other("crop: bad height"))?);
		if !self.exact {
			w &= !((1i64 << shift.0) - 1);
			h &= !((1i64 << shift.1) - 1);
		}
		if w <= 0 || h <= 0 || w > i64::from(input.width) || h > i64::from(input.height) {
			return Err(Message::Other("crop: the size is larger than the input or not positive"));
		}
		set(v, OUT_W, w as f64);
		set(v, OUT_H, h as f64);
		self.size = (w as u32, h as u32);
		self.shift = shift;
		self.input = Some(input.clone());
		Ok(VideoLink { width: self.size.0, height: self.size.1, ..input.clone() })
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		check_frame(&frame, "crop")?;
		let (x, y) = self.position(&frame)?;
		self.frames += 1;
		let (w, h) = self.size;
		let in_geom = geometry(&frame.pixel, frame.width, frame.height);
		let out_geom = geometry(&frame.pixel, w, h);
		let mut planes = Vec::with_capacity(in_geom.len());
		for (i, (gi, go)) in in_geom.iter().zip(&out_geom).enumerate() {
			let src = frame.plane(i).ok_or(Message::Other("crop: missing plane"))?;
			let px = (x >> gi.shift.0) as usize;
			let py = (y >> gi.shift.1) as usize;
			if px + go.width > gi.width || py + go.height > gi.height {
				return Err(Message::Other("crop: window outside the picture"));
			}
			let offset = src.offset() + py * src.stride() + px * gi.step * gi.bytes;
			let plane =
				PlaneRef::new(src.buffer().clone(), offset, src.stride(), go.row_bytes(), go.height)
					.ok_or(Message::Other("crop: window outside the picture"))?;
			planes.push(plane);
		}
		out.push(
			VideoFrame::from_planes(planes, w, h, frame.pixel.clone(), frame.keyframe, frame.pts)
				.with_corrupt(frame.corrupt),
		);
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Keyframe, Pixel};
	use crate::process::filter::VideoChain;

	fn gray(w: u32, h: u32) -> VideoFrame {
		let data: Vec<u8> = (0..w * h).map(|i| i as u8).collect();
		VideoFrame::from_packed(data, w, h, Pixel::from_name("gray").unwrap(), Keyframe::Key, None)
	}

	fn run(chain: &str, f: VideoFrame) -> VideoFrame {
		VideoChain::parse(chain).unwrap().push(f).unwrap().remove(0)
	}

	#[test]
	fn crops_without_copying() {
		let f = gray(8, 6);
		let out = run("crop=4:2:1:3", f.clone());
		assert_eq!((out.width, out.height), (4, 2));
		assert_eq!(&out.data()[..], &[25, 26, 27, 28, 33, 34, 35, 36]);
		assert!(out.plane(0).unwrap().buffer().ptr_eq(f.plane(0).unwrap().buffer()));
	}

	#[test]
	fn default_centres_and_expressions() {
		let out = run("crop=iw/2:ih/2", gray(8, 6));
		assert_eq!((out.width, out.height), (4, 3));
		// x = 2, y = round(1.5) = 2 (ties to even).
		assert_eq!(out.data()[0], 18);
		let out = run("crop=w=oh:h=2", gray(8, 6));
		assert_eq!((out.width, out.height), (2, 2));
	}

	#[test]
	fn aligns_to_chroma_unless_exact() {
		let p = Pixel::from_name("yuv420p").unwrap();
		let data: Vec<u8> = (0..(8 * 8 + 2 * 16)).map(|i| i as u8).collect();
		let f = VideoFrame::from_packed(data, 8, 8, p, Keyframe::Key, None);
		let out = run("crop=5:5:3:3", f.clone());
		// 5x5 -> 4x4 at (2, 2).
		assert_eq!((out.width, out.height), (4, 4));
		assert_eq!(out.plane(0).unwrap().row(0)[0], 18);
		assert_eq!(out.plane(1).unwrap().row(0), &[64 + 5, 64 + 6]);
		let out = run("crop=5:5:3:3:exact=1", f);
		assert_eq!((out.width, out.height), (5, 5));
		assert_eq!(out.plane(0).unwrap().row(0)[0], 27);
		// Chroma starts at x >> 1 = 1, 3 samples wide.
		assert_eq!(out.plane(1).unwrap().row(0), &[64 + 5, 64 + 6, 64 + 7]);
	}

	#[test]
	fn clamps_and_moves_per_frame() {
		let mut c = VideoChain::parse("crop=2:2:x=n*3:y=100").unwrap();
		let a = c.push(gray(8, 4)).unwrap().remove(0);
		let b = c.push(gray(8, 4)).unwrap().remove(0);
		let z = c.push(gray(8, 4)).unwrap().remove(0);
		assert_eq!(a.data()[0], 16);
		assert_eq!(b.data()[0], 19);
		assert_eq!(z.data()[0], 22); // x = 6 = 8 - 2
		assert!(VideoChain::parse("crop=9:2").unwrap().push(gray(8, 4)).is_err());
	}

	#[test]
	fn packed_and_high_depth() {
		let p = Pixel::from_name("rgb24").unwrap();
		let data: Vec<u8> = (0..4 * 2 * 3).map(|i| i as u8).collect();
		let f = VideoFrame::from_packed(data, 4, 2, p, Keyframe::Key, None);
		let out = run("crop=2:1:1:1", f);
		assert_eq!(&out.data()[..], &[15, 16, 17, 18, 19, 20]);
		let p = Pixel::from_name("gray10le").unwrap();
		let data: Vec<u8> = (0..4 * 2).flat_map(|i: u16| (i * 100).to_le_bytes()).collect();
		let f = VideoFrame::from_packed(data, 4, 2, p, Keyframe::Key, None);
		let out = run("crop=1:1:2:1", f);
		assert_eq!(&out.data()[..], &600u16.to_le_bytes());
	}
}
