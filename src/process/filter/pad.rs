//! `pad`: places each picture at `x`, `y` on a larger `w` x `h` canvas
//! filled with a colour (FFmpeg's `vf_pad`), for letterboxing,
//! pillarboxing or borders.
//!
//! Options, in positional order: `width`/`w` (default `iw`),
//! `height`/`h` (`ih`), `x` (`0`), `y` (`0`), `color` (`black`). The
//! expressions may use `in_w`/`iw`, `in_h`/`ih`, `out_w`/`ow`,
//! `out_h`/`oh`, `x`, `y`, `a`, `sar`, `dar`, `hsub` and `vsub`. As in
//! FFmpeg: a size of `0` means the input's; `h` is evaluated after `w` and
//! `w` again after `h` (so `pad=ih*16/9:ih` works), then `x`, `y` and `x`
//! again; a negative or overflowing `x`/`y` centres the picture; sizes and
//! offsets are rounded down to the chroma subsampling.
//!
//! Colours are FFmpeg's: a name (`black`, `white`, `red`, `navy`, ...),
//! `#RRGGBB[AA]` or `0xRRGGBB[AA]`, optionally followed by `@alpha`
//! (`0.0`-`1.0`). For YUV output the colour is converted with BT.601,
//! limited range, at the output's bit depth, as `ff_draw_color` does; the
//! alpha is written only to formats that have an alpha channel.

use super::expr::Expr;
use super::planes::{check_frame, geometry, put};
use super::{FilterDesc, VideoFilter, VideoLink};
use crate::core::{BufferPool, PixelFormat, VideoFrame};
use crate::message::{Message, Result};

const VARS: &[&str] = &[
	"in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "x", "y", "a", "sar", "dar", "hsub",
	"vsub",
];
const IN_W: usize = 0;
const IN_H: usize = 2;
const OUT_W: usize = 4;
const OUT_H: usize = 6;
const X: usize = 8;
const Y: usize = 9;
const A: usize = 10;
const SAR: usize = 11;
const DAR: usize = 12;
const HSUB: usize = 13;
const VSUB: usize = 14;

/// Named colours (FFmpeg's `color_table`, the common part).
const COLORS: &[(&str, u32)] = &[
	("aqua", 0x00FFFF),
	("black", 0x000000),
	("blue", 0x0000FF),
	("brown", 0xA52A2A),
	("cyan", 0x00FFFF),
	("darkblue", 0x00008B),
	("darkgray", 0xA9A9A9),
	("darkgreen", 0x006400),
	("darkred", 0x8B0000),
	("fuchsia", 0xFF00FF),
	("gold", 0xFFD700),
	("gray", 0x808080),
	("green", 0x008000),
	("grey", 0x808080),
	("indigo", 0x4B0082),
	("lightblue", 0xADD8E6),
	("lightgray", 0xD3D3D3),
	("lime", 0x00FF00),
	("magenta", 0xFF00FF),
	("maroon", 0x800000),
	("navy", 0x000080),
	("olive", 0x808000),
	("orange", 0xFFA500),
	("pink", 0xFFC0CB),
	("purple", 0x800080),
	("red", 0xFF0000),
	("silver", 0xC0C0C0),
	("teal", 0x008080),
	("violet", 0xEE82EE),
	("white", 0xFFFFFF),
	("yellow", 0xFFFF00),
];

/// Parses an FFmpeg colour (`red`, `#ff0000`, `0xff000080`, `white@0.5`)
/// into RGBA.
pub fn parse_color(text: &str) -> std::result::Result<[u8; 4], String> {
	let bad = || format!("invalid colour '{text}'");
	let (name, alpha) = match text.split_once('@') {
		Some((n, a)) => (n, Some(a)),
		None => (text, None),
	};
	let name = name.trim();
	let hex =
		name.strip_prefix('#').or_else(|| name.strip_prefix("0x")).or_else(|| name.strip_prefix("0X"));
	let mut rgba = if let Some(hex) = hex {
		if !(hex.len() == 6 || hex.len() == 8) || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
			return Err(bad());
		}
		let v = u32::from_str_radix(hex, 16).map_err(|_| bad())?;
		if hex.len() == 6 {
			[(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]
		} else {
			[(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8]
		}
	} else {
		let lower = name.to_ascii_lowercase();
		let &(_, v) = COLORS.iter().find(|(n, _)| *n == lower).ok_or_else(bad)?;
		[(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]
	};
	if let Some(a) = alpha {
		let a = a.trim();
		rgba[3] = if let Some(h) = a.strip_prefix("0x") {
			u8::from_str_radix(h, 16).map_err(|_| bad())?
		} else {
			let f: f64 = a.parse().map_err(|_| bad())?;
			if !(0.0..=1.0).contains(&f) {
				return Err(bad());
			}
			(f * 255.0).round() as u8
		};
	}
	Ok(rgba)
}

/// The colour's samples for each plane component of `link.pixel`.
fn color_samples(rgba: [u8; 4], link: &VideoLink) -> Vec<Vec<u16>> {
	let pixel = &link.pixel;
	let [r, g, b, a] = rgba;
	if pixel.format.is_rgb() {
		let comps: Vec<u16> = match pixel.format {
			PixelFormat::RGB24 => vec![r, g, b],
			PixelFormat::BGR24 => vec![b, g, r],
			PixelFormat::RGBA => vec![r, g, b, a],
			_ => vec![b, g, r, a],
		}
		.into_iter()
		.map(u16::from)
		.collect();
		return vec![comps];
	}
	// BT.601, limited range, normalised to 0-1 and scaled to the depth's
	// maximum (`ff_draw_color`: white is 943 at 10 bits, not 235 << 2).
	let (rf, gf, bf) = (f64::from(r) / 255.0, f64::from(g) / 255.0, f64::from(b) / 255.0);
	let y = 0.299 * rf + 0.587 * gf + 0.114 * bf;
	let u = (bf - y) / 1.772;
	let v = (rf - y) / 1.402;
	let max = f64::from((1u32 << pixel.depth) - 1);
	let q = |x: f64| (x.clamp(0.0, 1.0) * max + 0.5) as u16;
	let ys = q(y * 219.0 / 255.0 + 16.0 / 255.0);
	let us = q(u * 224.0 / 255.0 + 128.0 / 255.0);
	let vs = q(v * 224.0 / 255.0 + 128.0 / 255.0);
	let alpha = q(f64::from(a) / 255.0);
	match pixel.format {
		PixelFormat::Gray => vec![vec![ys]],
		PixelFormat::NV12 => vec![vec![ys], vec![us, vs]],
		PixelFormat::YUVA444 => vec![vec![ys], vec![us], vec![vs], vec![alpha]],
		_ => vec![vec![ys], vec![us], vec![vs]],
	}
}

#[derive(Debug, Clone)]
pub struct Pad {
	w: Expr,
	h: Expr,
	x: Expr,
	y: Expr,
	color: [u8; 4],
	/// Configured canvas and placement.
	size: (u32, u32),
	at: (u32, u32),
	output: Option<VideoLink>,
	pool: BufferPool,
}

impl Pad {
	pub fn new(
		w: &str,
		h: &str,
		x: &str,
		y: &str,
		color: [u8; 4],
	) -> std::result::Result<Self, String> {
		let parse = |s: &str| Expr::parse(s, VARS).map_err(|e| format!("pad: {e}"));
		Ok(Self {
			w: parse(w)?,
			h: parse(h)?,
			x: parse(x)?,
			y: parse(y)?,
			color,
			size: (0, 0),
			at: (0, 0),
			output: None,
			pool: BufferPool::default(),
		})
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v =
			desc.bind(&[&["width", "w"], &["height", "h"], &["x"], &["y"], &["color"], &["eval"]])?;
		if v[5].as_deref().is_some_and(|e| e != "init") {
			return Err("pad: only eval=init is supported".into());
		}
		let color = parse_color(v[4].as_deref().unwrap_or("black")).map_err(|e| format!("pad: {e}"))?;
		Self::new(
			v[0].as_deref().unwrap_or("iw"),
			v[1].as_deref().unwrap_or("ih"),
			v[2].as_deref().unwrap_or("0"),
			v[3].as_deref().unwrap_or("0"),
			color,
		)
	}
}

/// C's double → int conversion (truncation), NaN as 0.
fn trunc(v: f64) -> i64 {
	if v.is_finite() { v.trunc().clamp(-1e9, 1e9) as i64 } else { 0 }
}

impl VideoFilter for Pad {
	fn name(&self) -> &'static str {
		"pad"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		let (iw, ih) = (i64::from(input.width), i64::from(input.height));
		let shift = input.pixel.format.chroma_shift();
		let mut v = vec![f64::NAN; VARS.len()];
		let set = |v: &mut [f64], at: usize, x: f64| {
			v[at] = x;
			v[at + 1] = x;
		};
		set(&mut v, IN_W, iw as f64);
		set(&mut v, IN_H, ih as f64);
		v[A] = iw as f64 / ih as f64;
		v[SAR] = 1.0;
		v[DAR] = v[A];
		v[HSUB] = f64::from(1u32 << shift.0);
		v[VSUB] = f64::from(1u32 << shift.1);
		let r = self.w.eval(&v);
		set(&mut v, OUT_W, r);
		let r = self.h.eval(&v);
		set(&mut v, OUT_H, r);
		let mut h = trunc(r);
		if h == 0 {
			h = ih;
			set(&mut v, OUT_H, ih as f64);
		}
		let r = self.w.eval(&v);
		set(&mut v, OUT_W, r);
		let mut w = trunc(r);
		if w == 0 {
			w = iw;
			set(&mut v, OUT_W, iw as f64);
		}
		v[X] = self.x.eval(&v);
		v[Y] = self.y.eval(&v);
		v[X] = self.x.eval(&v);
		let (mut x, mut y) = (trunc(v[X]), trunc(v[Y]));
		if x < 0 || x + iw > w {
			x = (w - iw) / 2;
		}
		if y < 0 || y + ih > h {
			y = (h - ih) / 2;
		}
		let down = |n: i64, s: u32| n & !((1i64 << s) - 1);
		let (w, h) = (down(w, shift.0), down(h, shift.1));
		if w < iw || h < ih {
			return Err(Message::Other("pad: the padded size is smaller than the input"));
		}
		if w > 16_384 || h > 16_384 {
			return Err(Message::Other("pad: the padded size is too large"));
		}
		let (x, y) = (down(x, shift.0), down(y, shift.1));
		if x < 0 || y < 0 || x + iw > w || y + ih > h {
			return Err(Message::Other("pad: the input does not fit in the padded area"));
		}
		self.size = (w as u32, h as u32);
		self.at = (x as u32, y as u32);
		let out = VideoLink { width: w as u32, height: h as u32, ..input.clone() };
		self.output = Some(out.clone());
		Ok(out)
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		check_frame(&frame, "pad")?;
		let link = self.output.as_ref().ok_or(Message::Other("pad: not configured"))?;
		let (w, h) = self.size;
		let (x, y) = self.at;
		let colors = color_samples(self.color, link);
		let out_geom = geometry(&frame.pixel, w, h);
		let in_geom = geometry(&frame.pixel, frame.width, frame.height);
		let total: usize = out_geom.iter().map(|g| g.size()).sum();
		let mut buffer = self.pool.take_empty(total);
		let data = buffer.vec_mut();
		for (i, (go, gi)) in out_geom.iter().zip(&in_geom).enumerate() {
			let src = frame.plane(i).ok_or(Message::Other("pad: missing plane"))?;
			let start = data.len();
			// One background row, then copies of it.
			let mut row = vec![0u8; go.row_bytes()];
			for px in 0..go.width {
				for (c, &s) in colors[i].iter().enumerate() {
					put(&mut row, px * go.step + c, go.bytes, s);
				}
			}
			for _ in 0..go.height {
				data.extend_from_slice(&row);
			}
			let px = (x >> go.shift.0) as usize * go.step * go.bytes;
			let py = (y >> go.shift.1) as usize;
			let len = gi.row_bytes();
			for (r, src_row) in src.rows_iter().take(gi.height).enumerate() {
				let at = start + (py + r) * go.row_bytes() + px;
				data[at..at + len].copy_from_slice(&src_row[..len]);
			}
		}
		let padded = VideoFrame::from_packed(
			buffer.freeze(),
			w,
			h,
			frame.pixel.clone(),
			frame.keyframe,
			frame.pts,
		);
		out.push(padded.with_corrupt(frame.corrupt));
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Keyframe, Pixel};
	use crate::process::filter::VideoChain;

	fn frame(w: u32, h: u32, pixel: &str, data: Vec<u8>) -> VideoFrame {
		VideoFrame::from_packed(data, w, h, Pixel::from_name(pixel).unwrap(), Keyframe::Key, None)
	}

	fn run(chain: &str, f: VideoFrame) -> VideoFrame {
		VideoChain::parse(chain).unwrap().push(f).unwrap().remove(0)
	}

	#[test]
	fn colours() {
		assert_eq!(parse_color("black").unwrap(), [0, 0, 0, 255]);
		assert_eq!(parse_color("Red@0.5").unwrap(), [255, 0, 0, 128]);
		assert_eq!(parse_color("#102030").unwrap(), [16, 32, 48, 255]);
		assert_eq!(parse_color("0x10203040").unwrap(), [16, 32, 48, 64]);
		assert!(parse_color("nope").is_err());
		assert!(parse_color("#12345").is_err());
		assert!(parse_color("red@2").is_err());
	}

	#[test]
	fn pads_gray_and_centres_negative_offsets() {
		let out = run("pad=4:3:1:1:color=white", frame(2, 1, "gray", vec![10, 20]));
		assert_eq!((out.width, out.height), (4, 3));
		assert_eq!(&out.data()[..], &[235, 235, 235, 235, 235, 10, 20, 235, 235, 235, 235, 235]);
		let out = run("pad=iw+2:ih+2:-1:-1", frame(2, 1, "gray", vec![10, 20]));
		assert_eq!(&out.data()[..], &[16, 16, 16, 16, 16, 10, 20, 16, 16, 16, 16, 16]);
	}

	#[test]
	fn pads_yuv420_with_aligned_offsets() {
		// 2x2 4:2:0 into 6x4 at (3, 1) -> (2, 0), canvas red.
		let out = run("pad=6:4:3:1:red", frame(2, 2, "yuv420p", vec![1, 2, 3, 4, 5, 6]));
		let d = out.data();
		assert_eq!(&d[..6], &[81, 81, 1, 2, 81, 81]);
		assert_eq!(&d[6..12], &[81, 81, 3, 4, 81, 81]);
		assert_eq!(&d[24..27], &[90, 5, 90]);
		assert_eq!(&d[30..33], &[240, 6, 240]);
	}

	#[test]
	fn aspect_expressions_and_packed_rgb() {
		let out = run("pad=ih*16/9:ih:(ow-iw)/2:0", frame(4, 9, "gray", vec![0; 36]));
		assert_eq!((out.width, out.height), (16, 9));
		let out = run("pad=3:1:1:0:0x0000ff", frame(1, 1, "rgba", vec![1, 2, 3, 4]));
		assert_eq!(&out.data()[..], &[0, 0, 255, 255, 1, 2, 3, 4, 0, 0, 255, 255]);
		assert!(VideoChain::parse("pad=1:1").unwrap().push(frame(2, 1, "gray", vec![0; 2])).is_err());
	}
}
