//! `scale`, `format`, `hflip` and `vflip` as graph filters (FFmpeg's
//! `vf_scale`, `vf_format`, `vf_hflip`, `vf_vflip`). Scaling and format
//! conversion use RMP's [`VideoConverter`] (the same code as `-s` and
//! `-pix_fmt`).
//!
//! `scale=w:h[:flags=bicubic]`: `w` and `h` are expressions over `iw`/
//! `in_w`, `ih`/`in_h`, `ow`/`out_w`, `oh`/`out_h`, `a` (iw/ih), `sar`
//! (1), `dar` (= a), `hsub` and `vsub`. `-1` keeps the aspect ratio from
//! the other dimension and `-n` does too, rounded to a multiple of `n`
//! (`scale=1280:-2`). `0` keeps the input size.
//!
//! `format=pix_fmts=yuv420p|yuv420p10le`: converts to the first format in
//! the list (frames already in one of them pass through untouched).

use super::expr::Expr;
use super::planes::{check_frame, geometry};
use super::{FilterDesc, VideoFilter, VideoLink};
use crate::core::{Pixel, VideoFrame};
use crate::message::{Message, Result};
use crate::process::{ScaleFilter, VideoConverter, VideoOptions, VideoSpec};

const VARS: &[&str] =
	&["in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "a", "sar", "dar", "hsub", "vsub"];

pub struct Scale {
	w: Expr,
	h: Expr,
	filter: ScaleFilter,
	converter: Option<VideoConverter>,
}

impl Scale {
	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[&["w", "width"], &["h", "height"], &["flags"], &["interl"]])?;
		let filter = match &v[2] {
			Some(f) => {
				let first = f.split('+').find(|s| !s.is_empty()).unwrap_or("bicubic");
				ScaleFilter::from_name(first).ok_or_else(|| format!("scale: unknown flags '{f}'"))?
			}
			None => ScaleFilter::default(),
		};
		Ok(Self {
			w: Expr::parse(v[0].as_deref().unwrap_or("iw"), VARS)?,
			h: Expr::parse(v[1].as_deref().unwrap_or("ih"), VARS)?,
			filter,
			converter: None,
		})
	}

	/// Output size for an input (FFmpeg `ff_scale_eval_dimensions`).
	fn size(&self, input: &VideoLink) -> Result<(u32, u32)> {
		let (iw, ih) = (f64::from(input.width), f64::from(input.height));
		let (sx, sy) = input.pixel.format.chroma_shift();
		let mut vars = [iw, iw, ih, ih, f64::NAN, f64::NAN, f64::NAN, f64::NAN, iw / ih, 1.0, iw / ih, 0.0, 0.0];
		vars[11] = f64::from(1u32 << sx);
		vars[12] = f64::from(1u32 << sy);
		// As FFmpeg: w, then h (which may use ow), then w again.
		let mut w = self.w.eval(&vars);
		vars[4] = w;
		vars[5] = w;
		let h = self.h.eval(&vars);
		vars[6] = h;
		vars[7] = h;
		w = self.w.eval(&vars);
		if !w.is_finite() || !h.is_finite() {
			return Err(Message::Other("scale: width or height is not a number"));
		}
		let (mut w, mut h) = (w.trunc() as i64, h.trunc() as i64);
		let (fw, fh) = (if w < 0 { -w } else { 0 }, if h < 0 { -h } else { 0 });
		if w == 0 && h == 0 {
			return Ok((input.width, input.height));
		}
		if w < 0 && h < 0 {
			return Err(Message::Other("scale: width and height can't both keep the aspect ratio"));
		}
		if w == 0 {
			w = i64::from(input.width);
		}
		if h == 0 {
			h = i64::from(input.height);
		}
		if w < 0 {
			w = ((h as f64 * iw / ih / fw as f64).round() as i64) * fw;
		}
		if h < 0 {
			h = ((w as f64 * ih / iw / fh as f64).round() as i64) * fh;
		}
		if !(1..=16384).contains(&w) || !(1..=16384).contains(&h) {
			return Err(Message::Other("scale: output size out of range (1-16384)"));
		}
		Ok((w as u32, h as u32))
	}
}

impl VideoFilter for Scale {
	fn name(&self) -> &'static str {
		"scale"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		let (w, h) = self.size(input)?;
		let ispec = VideoSpec::new(input.width, input.height, input.pixel.clone());
		let ospec = VideoSpec::new(w, h, input.pixel.clone());
		let options = VideoOptions { filter: self.filter, ..VideoOptions::default() };
		self.converter = Some(VideoConverter::new(ispec, ospec, options)?);
		Ok(VideoLink { width: w, height: h, ..input.clone() })
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		let c = self.converter.as_ref().ok_or(Message::Other("scale: not configured"))?;
		out.push(c.convert(&frame)?);
		Ok(())
	}
}

pub struct Format {
	formats: Vec<Pixel>,
	converter: Option<VideoConverter>,
}

impl Format {
	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[&["pix_fmts"]])?;
		let list = v[0].clone().ok_or("format: pix_fmts is required")?;
		let formats = list
			.split('|')
			.map(|n| Pixel::from_name(n.trim()).ok_or_else(|| format!("format: unknown pixel format '{n}'")))
			.collect::<std::result::Result<Vec<_>, _>>()?;
		Ok(Self { formats, converter: None })
	}
}

impl VideoFilter for Format {
	fn name(&self) -> &'static str {
		"format"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		if self.formats.contains(&input.pixel) {
			self.converter = None;
			return Ok(input.clone());
		}
		let target = self.formats.first().cloned().ok_or(Message::Other("format: no format"))?;
		let ispec = VideoSpec::new(input.width, input.height, input.pixel.clone());
		let ospec = VideoSpec::new(input.width, input.height, target.clone());
		self.converter = Some(VideoConverter::new(ispec, ospec, VideoOptions::default())?);
		Ok(VideoLink { pixel: target, ..input.clone() })
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		out.push(match &self.converter {
			Some(c) => c.convert(&frame)?,
			None => frame,
		});
		Ok(())
	}
}

/// `hflip` / `vflip`.
pub struct Flip {
	vertical: bool,
}

impl Flip {
	pub fn new(vertical: bool) -> Self {
		Self { vertical }
	}
}

impl VideoFilter for Flip {
	fn name(&self) -> &'static str {
		if self.vertical { "vflip" } else { "hflip" }
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		Ok(input.clone())
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		check_frame(&frame, self.name())?;
		let geom = geometry(&frame.pixel, frame.width, frame.height);
		let mut data = Vec::with_capacity(geom.iter().map(|g| g.size()).sum());
		for (p, g) in geom.iter().enumerate() {
			let src = frame.plane(p).ok_or(Message::Other("flip: missing plane"))?;
			let rb = g.row_bytes();
			// Bytes of one pixel of this plane.
			let size = g.step * g.bytes;
			for y in 0..g.height {
				let sy = if self.vertical { g.height - 1 - y } else { y };
				let row = &src.row(sy)[..rb];
				if self.vertical {
					data.extend_from_slice(row);
				} else {
					for px in row.chunks_exact(size).rev() {
						data.extend_from_slice(px);
					}
				}
			}
		}
		out.push(
			VideoFrame::from_packed(data, frame.width, frame.height, frame.pixel.clone(), frame.keyframe, frame.pts)
				.with_corrupt(frame.corrupt)
				.with_hdr(frame.hdr),
		);
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::Keyframe;

	fn link(w: u32, h: u32) -> VideoLink {
		VideoLink::new(w, h, Pixel::from_name("yuv420p").unwrap(), None)
	}

	fn desc(text: &str) -> FilterDesc {
		super::super::parse_chain(text).unwrap().remove(0)
	}

	#[test]
	fn scale_sizes_follow_ffmpeg_rules() {
		let size = |t: &str, w, h| Scale::from_desc(&desc(t)).unwrap().size(&link(w, h)).unwrap();
		assert_eq!(size("scale=1280:-2", 1920, 1080), (1280, 720));
		assert_eq!(size("scale=-1:480", 1920, 1080), (853, 480));
		assert_eq!(size("scale=-4:480", 1920, 1080), (852, 480));
		assert_eq!(size("scale=iw/2:ih/2", 1920, 1080), (960, 540));
		assert_eq!(size("scale=w=oh*2:h=100", 640, 480), (200, 100));
		assert_eq!(size("scale=0:0", 640, 480), (640, 480));
		assert!(Scale::from_desc(&desc("scale=-1:-1")).unwrap().size(&link(64, 64)).is_err());
	}

	#[test]
	fn flips_mirror_every_plane() {
		let pixel = Pixel::from_name("yuv420p").unwrap();
		let (w, h) = (4u32, 2u32);
		let data: Vec<u8> = (0..12).collect();
		let f = VideoFrame::from_packed(data, w, h, pixel, Keyframe::Key, None);
		let run = |vertical| {
			let mut out = Vec::new();
			Flip::new(vertical).filter(f.clone(), &mut out).unwrap();
			out.remove(0).data().to_vec()
		};
		assert_eq!(run(false), vec![3, 2, 1, 0, 7, 6, 5, 4, 9, 8, 11, 10]);
		assert_eq!(run(true), vec![4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]);
	}
}
