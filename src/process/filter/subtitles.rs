//! `subtitles`: burns subtitles into the video (FFmpeg's `vf_subtitles`,
//! which draws through libass).
//!
//! ```text
//! rmp -i film.mkv -vf subtitles=film.srt out.mp4
//! rmp -i film.mkv -vf "subtitles=film.mkv:si=1" out.mp4        # 2nd subtitle stream
//! rmp -i film.mkv -vf "subtitles=film.ass:force_style='FontSize=24,Outline=2'" out.mp4
//! rmp -i film.m2ts -vf "subtitles=film.sup" out.mp4             # Blu-ray PGS
//! ```
//!
//! Options, positional `filename` (`f`), then `si` (subtitle stream index
//! in the file, default 0), `force_style` (comma-separated `Key=Value`
//! style fields: `Fontsize`, `PrimaryColour`, `OutlineColour`,
//! `BackColour`, `Outline`, `Shadow`, `Alignment`, `MarginL`, `MarginR`,
//! `MarginV`, `Bold`), `original_size` (`WxH`: the size the script was
//! authored for, when it has no `PlayResX/Y`) and, as an RMP extension,
//! `fontfile` (a `.ttf`; default: `RMP_FONT`, then common system fonts).
//!
//! What is drawn:
//!
//! * Text cues (SubRip, WebVTT, ASS/SSA, `mov_text`, from any file RMP
//!   demuxes): the cue's text, with the event's style for ASS (font size,
//!   colours, outline, shadow, alignment, margins, `PlayResX/Y` scaling) and
//!   FFmpeg's default style otherwise (`Arial` 16 at a 384x288 script
//!   resolution, white with a 1-pixel black outline, bottom centre). A
//!   `{\anN}` tag sets the alignment. Other override tags (`\pos`,
//!   `\fad`, `\b`, karaoke, drawings) are ignored, and lines are not
//!   wrapped automatically.
//! * Bitmap cues (PGS, DVB): the images, scaled from the cue's canvas to
//!   the video size.
//!
//! Blending is done on the YUV planes with the colour converted with BT.709
//! for video at least 720 lines high and BT.601 below (FFmpeg's `ff_draw`
//! uses the frame's own matrix; RMP frames don't carry one). Subsampled
//! chroma takes the average coverage of its luma block.

use std::path::PathBuf;

use super::font::{Font, Mask, Point, Rasterizer, default_font};
use super::planes::{check_frame, geometry, get, put};
use super::{FilterDesc, VideoFilter, VideoLink};
use crate::codecs::subtitle::ass::{AssScript, AssStyle, parse_colour};
use crate::core::{Frame, PixelFormat, StreamKind, SubtitleFormat, SubtitleFrame, VideoFrame};
use crate::core::traits::Demuxer;
use crate::message::{Message, Result};

/// FFmpeg's default style for subtitles that aren't ASS
/// (`ff_ass_subtitle_header_default`): Arial 16 on a 384x288 script,
/// white, 1-pixel black outline, no shadow, bottom centre, margins 10.
fn default_style() -> AssStyle {
	AssStyle {
		font_size: 16.0,
		outline: 1.0,
		shadow: 0.0,
		margin_l: 10,
		margin_r: 10,
		margin_v: 10,
		..AssStyle::default()
	}
}

const DEFAULT_PLAY_RES: (u32, u32) = (384, 288);

/// One cue ready to draw.
#[derive(Debug, Clone)]
struct Cue {
	start: f64,
	end: f64,
	frame: SubtitleFrame,
}

/// A rendered cue at a given video size: a premultiplied-free RGBA
/// image placed at (x, y), as (coverage, colour) layers.
#[derive(Debug, Clone)]
struct Rendered {
	x: i64,
	y: i64,
	w: usize,
	h: usize,
	/// Straight-alpha RGBA, `w * h * 4`.
	rgba: Vec<u8>,
}

pub struct Subtitles {
	cues: Vec<Cue>,
	script: Option<AssScript>,
	original_size: Option<(u32, u32)>,
	force: Vec<(String, String)>,
	font_path: Option<PathBuf>,
	font: Option<Font>,
	link: Option<VideoLink>,
	/// The last rendered cues: (cue indices, image).
	cache: Option<(Vec<usize>, Vec<Rendered>)>,
}

impl std::fmt::Debug for Subtitles {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("Subtitles").field("cues", &self.cues.len()).finish()
	}
}

impl Subtitles {
	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[
			&["filename", "f"],
			&["original_size"],
			&["fontsdir"],
			&["alpha"],
			&["charenc"],
			&["stream_index", "si"],
			&["force_style"],
			&["wrap_unicode"],
			&["fontfile"],
		])?;
		let file = v[0].clone().ok_or("subtitles: a filename is required")?;
		let si: usize = match &v[5] {
			Some(s) => s.trim().parse().map_err(|_| format!("subtitles: invalid si '{s}'"))?,
			None => 0,
		};
		let original_size = match &v[1] {
			Some(s) => {
				let (w, h) = s.split_once('x').ok_or("subtitles: original_size must be WxH")?;
				Some((
					w.trim().parse().map_err(|_| "subtitles: invalid original_size")?,
					h.trim().parse().map_err(|_| "subtitles: invalid original_size")?,
				))
			}
			None => None,
		};
		let force = match &v[6] {
			Some(s) => s
				.split(',')
				.filter(|kv| !kv.trim().is_empty())
				.map(|kv| {
					kv.split_once('=')
						.map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
						.ok_or_else(|| format!("subtitles: invalid force_style entry '{kv}'"))
				})
				.collect::<std::result::Result<_, _>>()?,
			None => Vec::new(),
		};
		let (cues, script) = load(&file, si).map_err(|e| format!("subtitles: {file}: {e}"))?;
		let mut s = Self::new(cues, script);
		s.original_size = original_size;
		s.force = force;
		s.font_path = v[8].as_ref().map(PathBuf::from);
		Ok(s)
	}

	/// A filter for already decoded cues (and the stream's ASS header).
	pub fn new(frames: Vec<SubtitleFrame>, script: Option<AssScript>) -> Self {
		let mut cues: Vec<Cue> = frames
			.into_iter()
			.map(|f| Cue { start: f.start_seconds(), end: f.end_seconds(), frame: f })
			.collect();
		cues.sort_by(|a, b| a.start.total_cmp(&b.start));
		// A cue without a duration lasts until the next one; a bitmap cue
		// with no images only clears the screen.
		for i in 0..cues.len() {
			if !cues[i].end.is_finite() {
				cues[i].end = cues.get(i + 1).map_or(f64::INFINITY, |n| n.start);
			}
		}
		cues.retain(|c| !(c.frame.format == SubtitleFormat::Bitmap && c.frame.bitmaps.is_empty()));
		Self {
			cues,
			script,
			original_size: None,
			force: Vec::new(),
			font_path: None,
			font: None,
			link: None,
			cache: None,
		}
	}

	/// Sets the font (instead of the default lookup).
	pub fn with_font(mut self, font: Font) -> Self {
		self.font = Some(font);
		self
	}

	fn font(&mut self) -> Result<&Font> {
		if self.font.is_none() {
			self.font = Some(match &self.font_path {
				Some(p) => Font::open(p)?,
				None => default_font()?,
			});
		}
		self.font.as_ref().ok_or(Message::Other("subtitles: no font"))
	}

	fn style_of(&self, cue: &SubtitleFrame) -> AssStyle {
		let mut st = match (&self.script, &cue.ass) {
			(Some(s), Some(ev)) => {
				let mut st = s.style(&ev.style);
				if ev.margin_l != 0 {
					st.margin_l = ev.margin_l;
				}
				if ev.margin_r != 0 {
					st.margin_r = ev.margin_r;
				}
				if ev.margin_v != 0 {
					st.margin_v = ev.margin_v;
				}
				st
			}
			(Some(s), None) => s.style("Default"),
			_ => default_style(),
		};
		for (k, v) in &self.force {
			let f = |v: &str| v.trim().parse::<f32>().ok();
			match k.as_str() {
				"fontsize" => st.font_size = f(v).unwrap_or(st.font_size),
				"primarycolour" | "primarycolor" => st.primary_colour = parse_colour(v),
				"outlinecolour" | "outlinecolor" => st.outline_colour = parse_colour(v),
				"backcolour" | "backcolor" => st.back_colour = parse_colour(v),
				"outline" => st.outline = f(v).unwrap_or(st.outline),
				"shadow" => st.shadow = f(v).unwrap_or(st.shadow),
				"alignment" => st.alignment = v.trim().parse::<u8>().unwrap_or(2).clamp(1, 9),
				"marginl" => st.margin_l = v.trim().parse().unwrap_or(st.margin_l),
				"marginr" => st.margin_r = v.trim().parse().unwrap_or(st.margin_r),
				"marginv" => st.margin_v = v.trim().parse().unwrap_or(st.margin_v),
				"bold" => st.bold = v.trim() != "0",
				_ => {}
			}
		}
		if let Some(a) = alignment_override(&cue.markup) {
			st.alignment = a;
		}
		st
	}

	/// The script coordinate space.
	fn play_res(&self, w: u32, h: u32) -> (f32, f32) {
		let (sx, sy) = match &self.script {
			Some(s) => match (s.play_res_x, s.play_res_y) {
				(Some(x), Some(y)) => (x, y),
				// libass: a missing one follows the other at 4:3.
				(Some(x), None) => (x, if x == 1280 { 1024 } else { x * 3 / 4 }),
				(None, Some(y)) => (if y == 1024 { 1280 } else { y * 4 / 3 }, y),
				(None, None) => self.original_size.unwrap_or(DEFAULT_PLAY_RES),
			},
			None => DEFAULT_PLAY_RES,
		};
		let _ = (w, h);
		(sx.max(1) as f32, sy.max(1) as f32)
	}

	fn render(&mut self, cue: usize, w: u32, h: u32) -> Result<Option<Rendered>> {
		let frame = self.cues[cue].frame.clone();
		if frame.format == SubtitleFormat::Bitmap {
			return Ok(render_bitmaps(&frame, w, h));
		}
		let text = frame.text.trim_end_matches('\n');
		if text.trim().is_empty() {
			return Ok(None);
		}
		let style = self.style_of(&frame);
		let (prx, pry) = self.play_res(w, h);
		let (kx, ky) = (w as f32 / prx, h as f32 / pry);
		let font = self.font()?.clone();
		let size_px = (style.font_size * ky * style.scale_y / 100.0).max(1.0);
		let em = f32::from(font.ascender) - f32::from(font.descender);
		let scale = size_px / em.max(1.0);
		let xscale = scale * style.scale_x / style.scale_y.max(1.0);
		let outline = (style.outline * ky).max(0.0);
		let shadow = (style.shadow * ky).max(0.0);
		let line_h = em * scale;
		let lines: Vec<&str> = text.split('\n').collect();
		let widths: Vec<f32> = lines
			.iter()
			.map(|l| {
				l.chars().map(|c| font.advance(font.glyph(c)) * xscale + style.spacing * kx).sum()
			})
			.collect();
		let text_w = widths.iter().copied().fold(0.0f32, f32::max);
		let text_h = line_h * lines.len() as f32;
		let pad = (outline + shadow).ceil() as usize + 2;
		let (cw, ch) = (text_w.ceil() as usize + 2 * pad, text_h.ceil() as usize + 2 * pad);
		if cw == 0 || ch == 0 || cw > 16384 || ch > 16384 {
			return Ok(None);
		}
		let mut r = Rasterizer::new(cw, ch);
		let align_h = (style.alignment - 1) % 3; // 0 left, 1 centre, 2 right
		for (i, line) in lines.iter().enumerate() {
			let x0 = pad as f32
				+ match align_h {
					0 => 0.0,
					1 => (text_w - widths[i]) / 2.0,
					_ => text_w - widths[i],
				};
			let baseline = pad as f32 + i as f32 * line_h + f32::from(font.ascender) * scale;
			let mut pen = x0;
			for c in line.chars() {
				let g = font.glyph(c);
				for contour in &font.outline(g).contours {
					for seg in contour.windows(2) {
						let p = |q: (f32, f32)| Point { x: pen + q.0 * xscale, y: baseline - q.1 * scale };
						r.line(p(seg[0]), p(seg[1]));
					}
					if let (Some(&a), Some(&b)) = (contour.last(), contour.first()) {
						let p = |q: (f32, f32)| Point { x: pen + q.0 * xscale, y: baseline - q.1 * scale };
						r.line(p(a), p(b));
					}
				}
				pen += font.advance(g) * xscale + style.spacing * kx;
			}
		}
		let mut body = r.finish();
		if style.bold {
			body = dilate(&body, (size_px / 40.0).max(0.5));
		}
		let border = if outline > 0.0 { Some(dilate(&body, outline)) } else { None };
		// Layers, bottom first: shadow, outline, text.
		let mut rgba = vec![0u8; cw * ch * 4];
		let colour = |c: u32| -> [f32; 4] {
			// &HAABBGGRR, alpha 0 = opaque.
			[
				(c & 0xFF) as f32,
				((c >> 8) & 0xFF) as f32,
				((c >> 16) & 0xFF) as f32,
				1.0 - ((c >> 24) & 0xFF) as f32 / 255.0,
			]
		};
		let shape = border.as_ref().unwrap_or(&body);
		let s_off = shadow.round() as isize;
		type Layer<'m> = (Option<(&'m Mask, isize)>, [f32; 4]);
		let layers: [Layer<'_>; 3] = [
			((shadow > 0.0).then_some((shape, s_off)), colour(style.back_colour)),
			(border.as_ref().map(|b| (b, 0)), colour(style.outline_colour)),
			(Some((&body, 0)), colour(style.primary_colour)),
		];
		for (layer, col) in layers {
			let Some((mask, off)) = layer else { continue };
			for y in 0..ch {
				for x in 0..cw {
					let (sx, sy) = (x as isize - off, y as isize - off);
					if sx < 0 || sy < 0 || sx as usize >= cw || sy as usize >= ch {
						continue;
					}
					let a = mask.data[sy as usize * cw + sx as usize] * col[3];
					if a <= 0.0 {
						continue;
					}
					let px = &mut rgba[(y * cw + x) * 4..][..4];
					let da = f32::from(px[3]) / 255.0;
					let oa = a + da * (1.0 - a);
					for k in 0..3 {
						let v = (col[k] * a + f32::from(px[k]) * da * (1.0 - a)) / oa.max(1e-6);
						px[k] = v.round().clamp(0.0, 255.0) as u8;
					}
					px[3] = (oa * 255.0).round() as u8;
				}
			}
		}
		// Placement (numpad alignment, margins in script units).
		let (ml, mr, mv) =
			(style.margin_l as f32 * kx, style.margin_r as f32 * kx, style.margin_v as f32 * ky);
		let x = match align_h {
			0 => ml,
			1 => (w as f32 - text_w) / 2.0 + (ml - mr) / 2.0,
			_ => w as f32 - mr - text_w,
		} - pad as f32;
		let y = match (style.alignment - 1) / 3 {
			0 => h as f32 - mv - text_h,
			1 => (h as f32 - text_h) / 2.0,
			_ => mv,
		} - pad as f32;
		Ok(Some(Rendered { x: x.round() as i64, y: y.round() as i64, w: cw, h: ch, rgba }))
	}
}

/// `{\anN}` (or SSA `{\aN}`) in a cue's markup.
fn alignment_override(markup: &str) -> Option<u8> {
	let at = markup.find("\\an")?;
	let d = markup[at + 3..].chars().next()?.to_digit(10)?;
	(1..=9).contains(&d).then_some(d as u8)
}

/// Grows a mask by `r` pixels (a disc), for outlines.
fn dilate(m: &Mask, r: f32) -> Mask {
	let ri = r.ceil() as isize;
	let mut offsets = Vec::new();
	for dy in -ri..=ri {
		for dx in -ri..=ri {
			let d = ((dx * dx + dy * dy) as f32).sqrt();
			// Partial weight at the rim, for a smooth edge.
			let wgt = (r + 0.5 - d).clamp(0.0, 1.0);
			if wgt > 0.0 {
				offsets.push((dx, dy, wgt));
			}
		}
	}
	let (w, h) = (m.width as isize, m.height as isize);
	let mut out = vec![0.0f32; m.data.len()];
	for y in 0..h {
		for x in 0..w {
			let mut best = 0.0f32;
			for &(dx, dy, wgt) in &offsets {
				let (sx, sy) = (x + dx, y + dy);
				if sx >= 0 && sy >= 0 && sx < w && sy < h {
					best = best.max(m.data[(sy * w + sx) as usize] * wgt);
					if best >= 1.0 {
						break;
					}
				}
			}
			out[(y * w + x) as usize] = best;
		}
	}
	Mask { width: m.width, height: m.height, data: out }
}

/// A bitmap cue's images, scaled from its canvas to `w` x `h`.
fn render_bitmaps(frame: &SubtitleFrame, w: u32, h: u32) -> Option<Rendered> {
	let (cw, ch) = frame.canvas.unwrap_or((w, h));
	let (kx, ky) = (f64::from(w) / f64::from(cw.max(1)), f64::from(h) / f64::from(ch.max(1)));
	// One canvas-sized layer covering all images' bounding box.
	let x0 = frame.bitmaps.iter().map(|b| b.x).min()?;
	let y0 = frame.bitmaps.iter().map(|b| b.y).min()?;
	let x1 = frame.bitmaps.iter().map(|b| b.x + b.width).max()?;
	let y1 = frame.bitmaps.iter().map(|b| b.y + b.height).max()?;
	let (ox, oy) = ((f64::from(x0) * kx).floor() as i64, (f64::from(y0) * ky).floor() as i64);
	let ow = ((f64::from(x1) * kx).ceil() as i64 - ox).max(0) as usize;
	let oh = ((f64::from(y1) * ky).ceil() as i64 - oy).max(0) as usize;
	if ow == 0 || oh == 0 || ow > 16384 || oh > 16384 {
		return None;
	}
	let mut rgba = vec![0u8; ow * oh * 4];
	for b in &frame.bitmaps {
		let src = b.to_rgba();
		for y in 0..oh {
			// Nearest source sample of this output pixel's centre.
			let cy = ((oy + y as i64) as f64 + 0.5) / ky;
			let sy = cy.floor() as i64 - i64::from(b.y);
			if sy < 0 || sy >= i64::from(b.height) {
				continue;
			}
			for x in 0..ow {
				let cx = ((ox + x as i64) as f64 + 0.5) / kx;
				let sx = cx.floor() as i64 - i64::from(b.x);
				if sx < 0 || sx >= i64::from(b.width) {
					continue;
				}
				let s = &src[((sy as usize) * b.width as usize + sx as usize) * 4..][..4];
				if s[3] > 0 {
					rgba[(y * ow + x) * 4..][..4].copy_from_slice(s);
				}
			}
		}
	}
	Some(Rendered { x: ox, y: oy, w: ow, h: oh, rgba })
}

/// Reads every cue of subtitle stream `si` of `path`.
fn load(path: &str, si: usize) -> Result<(Vec<SubtitleFrame>, Option<AssScript>)> {
	let mut input = crate::io::Input::open(path)?;
	let stream = input
		.streams()
		.iter()
		.filter(|s| s.kind == StreamKind::Subtitle)
		.nth(si)
		.cloned()
		.ok_or(Message::Other("no such subtitle stream"))?;
	let script = match stream.parameters.codec.id.as_str() {
		"ass" | "ssa" if !stream.parameters.extradata.is_empty() => {
			Some(AssScript::parse(&String::from_utf8_lossy(&stream.parameters.extradata)))
		}
		_ => None,
	};
	let decoder = crate::core::Resolver::new().decoder_for(&stream)?;
	let mut state = decoder.create_state(&stream.parameters);
	let mut cues = Vec::new();
	let mut take = |frames: Vec<Frame>| {
		cues.extend(frames.into_iter().filter_map(|f| match f {
			Frame::Subtitle(s) => Some(s),
			_ => None,
		}))
	};
	while let Some(packet) = input.read()? {
		if packet.stream_id == stream.id {
			take(decoder.decode(&mut state, packet)?.value);
		}
	}
	take(decoder.flush(&mut state)?.value);
	Ok((cues, script))
}

/// Y'CbCr of an sRGB colour (limited range, 8-bit units).
fn rgb_to_yuv(r: f32, g: f32, b: f32, bt709: bool) -> [f32; 3] {
	let (kr, kb) = if bt709 { (0.2126, 0.0722) } else { (0.299, 0.114) };
	let y = kr * r + (1.0 - kr - kb) * g + kb * b;
	let cb = (b - y) / (2.0 * (1.0 - kb));
	let cr = (r - y) / (2.0 * (1.0 - kr));
	[16.0 + y * 219.0 / 255.0, 128.0 + cb * 224.0 / 255.0, 128.0 + cr * 224.0 / 255.0]
}

/// Blends `img` onto a planar YUV (or grey) frame.
fn blend(frame: &VideoFrame, imgs: &[Rendered]) -> Result<VideoFrame> {
	let pixel = frame.pixel.clone();
	let geom = geometry(&pixel, frame.width, frame.height);
	let bytes = usize::from(pixel.depth.div_ceil(8));
	let maxv = f32::from(((1u32 << pixel.depth) - 1) as u16);
	let unit = f32::from(1u16 << (pixel.depth - 8));
	let (sx, sy) = pixel.format.chroma_shift();
	let bt709 = frame.height >= 720;
	let mut planes: Vec<Vec<u8>> = Vec::with_capacity(geom.len());
	for (p, g) in geom.iter().enumerate() {
		let src = frame.plane(p).ok_or(Message::Other("subtitles: missing plane"))?;
		let mut data = Vec::with_capacity(g.size());
		for y in 0..g.height {
			data.extend_from_slice(&src.row(y)[..g.row_bytes()]);
		}
		planes.push(data);
	}
	let (fw, fh) = (frame.width as i64, frame.height as i64);
	for img in imgs {
		for (p, g) in geom.iter().enumerate().take(3) {
			let (shx, shy) = if p == 0 { (0, 0) } else { (sx, sy) };
			let (bw, bh) = (1i64 << shx, 1i64 << shy);
			let row_bytes = g.row_bytes();
			// Plane-sample range covering the image.
			let px0 = img.x.max(0) >> shx;
			let py0 = img.y.max(0) >> shy;
			let px1 = ((img.x + img.w as i64).min(fw) + bw - 1) >> shx;
			let py1 = ((img.y + img.h as i64).min(fh) + bh - 1) >> shy;
			for py in py0..py1.min(g.height as i64) {
				for px in px0..px1.min((row_bytes / bytes) as i64) {
					// Average alpha and alpha-weighted colour over the block.
					let (mut a_sum, mut c_sum) = (0.0f32, 0.0f32);
					let mut n = 0.0f32;
					for dy in 0..bh {
						for dx in 0..bw {
							let (x, y) = ((px << shx) + dx, (py << shy) + dy);
							if x >= fw || y >= fh {
								continue;
							}
							n += 1.0;
							let (ix, iy) = (x - img.x, y - img.y);
							if ix < 0 || iy < 0 || ix >= img.w as i64 || iy >= img.h as i64 {
								continue;
							}
							let s = &img.rgba[((iy as usize) * img.w + ix as usize) * 4..][..4];
							let a = f32::from(s[3]) / 255.0;
							if a > 0.0 {
								let yuv = rgb_to_yuv(f32::from(s[0]), f32::from(s[1]), f32::from(s[2]), bt709);
								a_sum += a;
								c_sum += a * yuv[p];
							}
						}
					}
					if a_sum <= 0.0 || n == 0.0 {
						continue;
					}
					let alpha = a_sum / n;
					let colour = c_sum / a_sum * unit;
					let at = py as usize * row_bytes;
					let row = &mut planes[p][at..at + row_bytes];
					let old = f32::from(get(row, px as usize, bytes));
					let v = old + (colour - old) * alpha;
					put(row, px as usize, bytes, v.round().clamp(0.0, maxv) as u16);
				}
			}
		}
	}
	let data: Vec<u8> = planes.concat();
	Ok(VideoFrame::from_packed(data, frame.width, frame.height, pixel, frame.keyframe, frame.pts)
		.with_corrupt(frame.corrupt)
		.with_hdr(frame.hdr))
}

impl VideoFilter for Subtitles {
	fn name(&self) -> &'static str {
		"subtitles"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		let ok = matches!(
			input.pixel.format,
			PixelFormat::YUV420
				| PixelFormat::YUV422
				| PixelFormat::YUV444
				| PixelFormat::YUV411
				| PixelFormat::YUVA444
				| PixelFormat::Gray
		);
		if !ok {
			return Err(Message::Other("subtitles: needs planar YUV or grey video"));
		}
		if self.link.as_ref().is_some_and(|l| l.width != input.width || l.height != input.height) {
			self.cache = None;
		}
		self.link = Some(input.clone());
		Ok(input.clone())
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		check_frame(&frame, "subtitles")?;
		let t = frame.pts.map_or(f64::NAN, |p| p.as_seconds());
		let showing: Vec<usize> =
			(0..self.cues.len()).filter(|&i| self.cues[i].start <= t && t < self.cues[i].end).collect();
		if showing.is_empty() {
			out.push(frame);
			return Ok(());
		}
		if self.cache.as_ref().is_none_or(|(ids, _)| *ids != showing) {
			let mut imgs = Vec::new();
			for &i in &showing {
				if let Some(r) = self.render(i, frame.width, frame.height)? {
					imgs.push(r);
				}
			}
			self.cache = Some((showing, imgs));
		}
		let imgs = self.cache.as_ref().map(|c| c.1.as_slice()).unwrap_or(&[]);
		out.push(if imgs.is_empty() { frame } else { blend(&frame, imgs)? });
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Keyframe, Pixel, SubtitleBitmap, Time, TimeBase};

	fn grey_frame(w: u32, h: u32, t: i64) -> VideoFrame {
		let pixel = Pixel::from_name("yuv420p").unwrap();
		let data = vec![16u8; (w * h * 3 / 2) as usize];
		let mut f = VideoFrame::from_packed(data, w, h, pixel, Keyframe::Key, Some(Time::new(t as u64, TimeBase::new(1, 10))));
		// chroma neutral
		let mut v = f.data().to_vec();
		v[(w * h) as usize..].fill(128);
		f = VideoFrame::from_packed(v, w, h, f.pixel.clone(), Keyframe::Key, f.pts);
		f
	}

	fn cue(text: &str, start: f64, end: f64) -> SubtitleFrame {
		SubtitleFrame {
			pts: Some(Time::new((start * 1000.0) as u64, TimeBase::new(1, 1000))),
			duration: Some(Time::new(((end - start) * 1000.0) as u64, TimeBase::new(1, 1000))),
			text: text.into(),
			markup: text.into(),
			format: SubtitleFormat::SubRip,
			ass: None,
			bitmaps: Vec::new(),
			canvas: None,
		}
	}

	#[test]
	fn bitmap_cue_is_drawn_at_its_scaled_place_and_time() {
		let mut f = cue("", 1.0, 2.0);
		f.format = SubtitleFormat::Bitmap;
		f.canvas = Some((32, 16));
		f.bitmaps = vec![SubtitleBitmap {
			x: 8,
			y: 4,
			width: 4,
			height: 2,
			indices: vec![1; 8],
			palette: vec![[0, 0, 0, 0], [255, 255, 255, 255]],
			forced: false,
		}];
		let mut s = Subtitles::new(vec![f], None);
		let link = VideoLink::of(&grey_frame(64, 32, 0));
		s.configure(&link).unwrap();
		let mut out = Vec::new();
		s.filter(grey_frame(64, 32, 0), &mut out).unwrap(); // t = 0: nothing
		s.filter(grey_frame(64, 32, 15), &mut out).unwrap(); // t = 1.5
		let before = out[0].data().to_vec();
		let after = out[1].data().to_vec();
		assert!(before[..64 * 32].iter().all(|&v| v == 16));
		// White (Y 235) exactly on the scaled box x 16..24, y 8..12.
		for y in 0..32 {
			for x in 0..64 {
				let want = if (16..24).contains(&x) && (8..12).contains(&y) { 235 } else { 16 };
				assert_eq!(after[y * 64 + x], want, "({x}, {y})");
			}
		}
	}

	#[test]
	fn text_cue_draws_white_text_with_a_dark_outline_at_the_bottom() {
		let Ok(font) = default_font() else {
			eprintln!("no system font; skipped");
			return;
		};
		let mut s = Subtitles::new(vec![cue("Hello", 0.0, 5.0)], None).with_font(font);
		// FFmpeg's 1-unit default outline is under a pixel this small.
		s.force = vec![("outline".into(), "3".into())];
		let (w, h) = (320u32, 240u32);
		s.configure(&VideoLink::of(&grey_frame(w, h, 0))).unwrap();
		// Mid-grey background so the black outline shows.
		let mut f = grey_frame(w, h, 10);
		let mut v = f.data().to_vec();
		v[..(w * h) as usize].fill(120);
		f = VideoFrame::from_packed(v, w, h, f.pixel.clone(), Keyframe::Key, f.pts);
		let mut out = Vec::new();
		s.filter(f, &mut out).unwrap();
		let y = &out[0].data()[..(w * h) as usize];
		let rows_with = |pred: &dyn Fn(u8) -> bool| -> Vec<usize> {
			(0..h as usize).filter(|&r| y[r * w as usize..(r + 1) * w as usize].iter().any(|&v| pred(v))).collect()
		};
		let white = rows_with(&|v| v > 200);
		let dark = rows_with(&|v| v < 60);
		assert!(!white.is_empty() && !dark.is_empty());
		// Bottom-centre: text in the lower third, centred horizontally.
		assert!(*white.first().unwrap() > h as usize * 2 / 3, "{white:?}");
		let cols: Vec<usize> = (0..w as usize)
			.filter(|&c| (0..h as usize).any(|r| y[r * w as usize + c] > 200))
			.collect();
		let mid = (cols[0] + cols[cols.len() - 1]) / 2;
		assert!((mid as i64 - w as i64 / 2).abs() < 8, "centre {mid}");
		// The cue ends at 5 s.
		let mut out = Vec::new();
		s.filter(grey_frame(w, h, 60), &mut out).unwrap();
		assert!(out[0].data()[..(w * h) as usize].iter().all(|&v| v == 16));
	}

	#[test]
	fn alignment_tags_and_force_style() {
		assert_eq!(alignment_override("{\\an8}Top"), Some(8));
		assert_eq!(alignment_override("plain"), None);
		let mut s = Subtitles::new(Vec::new(), None);
		s.force = vec![("fontsize".into(), "30".into()), ("alignment".into(), "7".into())];
		let st = s.style_of(&cue("x", 0.0, 1.0));
		assert_eq!(st.font_size, 30.0);
		assert_eq!(st.alignment, 7);
	}
}
