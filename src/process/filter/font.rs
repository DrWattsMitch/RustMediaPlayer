//! A small TrueType reader and glyph rasteriser for drawing subtitles.
//!
//! Reads the tables needed to lay out and draw text (`head`, `hhea`,
//! `maxp`, `cmap` formats 4 and 12, `hmtx`, `loca`, `glyf` with composite
//! glyphs) from a `.ttf` file or the first font of a `.ttc` collection.
//! Fonts with PostScript outlines (`CFF`, most `.otf` files) are not
//! supported. Every read is bounds-checked: a damaged font gives an error
//! or a missing glyph, never a panic.
//!
//! Rasterisation follows the signed-area accumulation method of `font-rs`
//! (also used by `ab_glyph` and stb_truetype 2): each outline segment adds
//! its signed coverage to a buffer, and a running sum over each row gives
//! exact anti-aliased coverage with the non-zero winding rule. Quadratic
//! curves are flattened into lines first.
//!
//! libass, which FFmpeg's `subtitles` filter uses, draws through FreeType
//! with hinting and its own outline stroker; glyph shapes here are the
//! unhinted outlines, so edges differ by up to a pixel.

use crate::message::{Message, Result};

/// A parsed TrueType font.
#[derive(Debug, Clone)]
pub struct Font {
	data: Vec<u8>,
	units_per_em: u16,
	pub ascender: i16,
	pub descender: i16,
	pub line_gap: i16,
	num_glyphs: u16,
	long_loca: bool,
	num_hmetrics: u16,
	cmap: usize,
	cmap_format: u16,
	hmtx: usize,
	loca: usize,
	glyf: usize,
	glyf_len: usize,
}

fn u16_at(d: &[u8], at: usize) -> Option<u16> {
	Some(u16::from_be_bytes([*d.get(at)?, *d.get(at + 1)?]))
}

fn i16_at(d: &[u8], at: usize) -> Option<i16> {
	u16_at(d, at).map(|v| v as i16)
}

fn u32_at(d: &[u8], at: usize) -> Option<u32> {
	Some(u32::from_be_bytes([*d.get(at)?, *d.get(at + 1)?, *d.get(at + 2)?, *d.get(at + 3)?]))
}

const BAD: Message = Message::Other("font: not a readable TrueType font");

/// A point of a flattened outline, in pixels (y down).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
	pub x: f32,
	pub y: f32,
}

/// A glyph outline in font units (y up), as closed contours of line
/// segments after curve flattening.
#[derive(Debug, Clone, Default)]
pub struct Outline {
	pub contours: Vec<Vec<(f32, f32)>>,
}

impl Font {
	/// Parses `data` (a `.ttf`, or a `.ttc` whose first font is used).
	pub fn parse(data: Vec<u8>) -> Result<Self> {
		let mut base = 0usize;
		if data.get(..4) == Some(b"ttcf") {
			base = u32_at(&data, 12).ok_or(BAD)? as usize;
		}
		let tag = u32_at(&data, base).ok_or(BAD)?;
		if tag != 0x0001_0000 && tag != u32::from_be_bytes(*b"true") {
			return Err(Message::Other(
				"font: only TrueType outlines are supported (this looks like a CFF/OpenType font)",
			));
		}
		let n = usize::from(u16_at(&data, base + 4).ok_or(BAD)?);
		let table = |name: &[u8; 4]| -> Option<(usize, usize)> {
			(0..n).find_map(|i| {
				let rec = base + 12 + i * 16;
				(data.get(rec..rec + 4)? == name).then_some(())?;
				let off = u32_at(&data, rec + 8)? as usize;
				let len = u32_at(&data, rec + 12)? as usize;
				(off.checked_add(len)? <= data.len()).then_some((off, len))
			})
		};
		let (head, _) = table(b"head").ok_or(BAD)?;
		let (hhea, _) = table(b"hhea").ok_or(BAD)?;
		let (maxp, _) = table(b"maxp").ok_or(BAD)?;
		let (cmap_t, _) = table(b"cmap").ok_or(BAD)?;
		let (hmtx, _) = table(b"hmtx").ok_or(BAD)?;
		let (loca, _) = table(b"loca").ok_or(BAD)?;
		let (glyf, glyf_len) = table(b"glyf").ok_or(Message::Other(
			"font: no glyf table (PostScript-outline fonts are not supported)",
		))?;
		let units_per_em = u16_at(&data, head + 18).ok_or(BAD)?;
		if units_per_em == 0 {
			return Err(BAD);
		}
		let long_loca = i16_at(&data, head + 50).ok_or(BAD)? != 0;
		// cmap: prefer a full-Unicode subtable (3,10 or 0,4+ format 12),
		// then BMP (3,1 or 0,x format 4).
		let count = usize::from(u16_at(&data, cmap_t + 2).ok_or(BAD)?);
		let mut best: Option<(u8, usize, u16)> = None;
		for i in 0..count {
			let rec = cmap_t + 4 + i * 8;
			let (Some(pid), Some(eid), Some(off)) =
				(u16_at(&data, rec), u16_at(&data, rec + 2), u32_at(&data, rec + 4))
			else {
				break;
			};
			let at = cmap_t + off as usize;
			let Some(format) = u16_at(&data, at) else { continue };
			let rank = match (pid, eid, format) {
				(3, 10, 12) | (0, _, 12) => 2,
				(3, 1, 4) | (0, _, 4) => 1,
				_ => continue,
			};
			if best.is_none_or(|b| rank > b.0) {
				best = Some((rank, at, format));
			}
		}
		let (_, cmap, cmap_format) = best.ok_or(Message::Other("font: no Unicode character map"))?;
		Ok(Self {
			units_per_em,
			ascender: i16_at(&data, hhea + 4).ok_or(BAD)?,
			descender: i16_at(&data, hhea + 6).ok_or(BAD)?,
			line_gap: i16_at(&data, hhea + 8).ok_or(BAD)?,
			num_hmetrics: u16_at(&data, hhea + 34).ok_or(BAD)?,
			num_glyphs: u16_at(&data, maxp + 4).ok_or(BAD)?,
			long_loca,
			cmap,
			cmap_format,
			hmtx,
			loca,
			glyf,
			glyf_len,
			data,
		})
	}

	/// Loads a font file.
	pub fn open(path: &std::path::Path) -> Result<Self> {
		Self::parse(std::fs::read(path).map_err(Message::Io)?)
	}

	pub fn units_per_em(&self) -> f32 {
		f32::from(self.units_per_em)
	}

	/// The glyph of a character (0, the "missing" glyph, if none).
	pub fn glyph(&self, c: char) -> u16 {
		let c = c as u32;
		let d = &self.data;
		let at = self.cmap;
		let found = match self.cmap_format {
			4 => (|| {
				if c > 0xFFFF {
					return None;
				}
				let segs = usize::from(u16_at(d, at + 6)? / 2);
				let ends = at + 14;
				let starts = ends + segs * 2 + 2;
				let deltas = starts + segs * 2;
				let ranges = deltas + segs * 2;
				// Segments are sorted by end code.
				let (mut lo, mut hi) = (0, segs);
				while lo < hi {
					let mid = (lo + hi) / 2;
					if u32::from(u16_at(d, ends + mid * 2)?) < c {
						lo = mid + 1;
					} else {
						hi = mid;
					}
				}
				let i = lo;
				if i >= segs {
					return None;
				}
				let start = u32::from(u16_at(d, starts + i * 2)?);
				if c < start {
					return None;
				}
				let delta = u16_at(d, deltas + i * 2)?;
				let range = usize::from(u16_at(d, ranges + i * 2)?);
				if range == 0 {
					return Some((c as u16).wrapping_add(delta));
				}
				let at = ranges + i * 2 + range + (c - start) as usize * 2;
				let g = u16_at(d, at)?;
				(g != 0).then(|| g.wrapping_add(delta))
			})(),
			12 => (|| {
				let groups = u32_at(d, at + 12)? as usize;
				let (mut lo, mut hi) = (0, groups);
				while lo < hi {
					let mid = (lo + hi) / 2;
					let g = at + 16 + mid * 12;
					let (start, end) = (u32_at(d, g)?, u32_at(d, g + 4)?);
					if c < start {
						hi = mid;
					} else if c > end {
						lo = mid + 1;
					} else {
						return u16::try_from(u32_at(d, g + 8)? + (c - start)).ok();
					}
				}
				None
			})(),
			_ => None,
		};
		found.filter(|&g| g < self.num_glyphs).unwrap_or(0)
	}

	/// Horizontal advance of a glyph, in font units.
	pub fn advance(&self, glyph: u16) -> f32 {
		let i = glyph.min(self.num_hmetrics.saturating_sub(1));
		f32::from(u16_at(&self.data, self.hmtx + usize::from(i) * 4).unwrap_or(0))
	}

	fn glyph_range(&self, glyph: u16) -> Option<(usize, usize)> {
		if glyph >= self.num_glyphs {
			return None;
		}
		let g = usize::from(glyph);
		let (a, b) = if self.long_loca {
			(u32_at(&self.data, self.loca + g * 4)? as usize, u32_at(&self.data, self.loca + g * 4 + 4)? as usize)
		} else {
			(
				usize::from(u16_at(&self.data, self.loca + g * 2)?) * 2,
				usize::from(u16_at(&self.data, self.loca + g * 2 + 2)?) * 2,
			)
		};
		(a <= b && b <= self.glyf_len).then_some((self.glyf + a, b - a))
	}

	/// The outline of a glyph (empty for spaces and unreadable glyphs).
	pub fn outline(&self, glyph: u16) -> Outline {
		let mut out = Outline::default();
		self.add_outline(glyph, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0, &mut out);
		out
	}

	/// Adds a glyph transformed by `m` (a b c d e f: x' = a x + c y + e).
	fn add_outline(&self, glyph: u16, m: [f32; 6], depth: u32, out: &mut Outline) -> Option<()> {
		if depth > 8 {
			return None;
		}
		let (at, len) = self.glyph_range(glyph)?;
		if len < 10 {
			return Some(());
		}
		let d = &self.data;
		let contours = i16_at(d, at)?;
		if contours < 0 {
			// Composite glyph.
			let mut p = at + 10;
			loop {
				let flags = u16_at(d, p)?;
				let child = u16_at(d, p + 2)?;
				p += 4;
				let (dx, dy) = if flags & 1 != 0 {
					let v = (i16_at(d, p)?, i16_at(d, p + 2)?);
					p += 4;
					(f32::from(v.0), f32::from(v.1))
				} else {
					let v = (*d.get(p)? as i8, *d.get(p + 1)? as i8);
					p += 2;
					(f32::from(v.0), f32::from(v.1))
				};
				let f2 = |at: usize| i16_at(d, at).map(|v| f32::from(v) / 16384.0);
				let (mut a, mut b, mut c, mut dd) = (1.0, 0.0, 0.0, 1.0);
				if flags & 0x08 != 0 {
					a = f2(p)?;
					dd = a;
					p += 2;
				} else if flags & 0x40 != 0 {
					a = f2(p)?;
					dd = f2(p + 2)?;
					p += 4;
				} else if flags & 0x80 != 0 {
					a = f2(p)?;
					b = f2(p + 2)?;
					c = f2(p + 4)?;
					dd = f2(p + 6)?;
					p += 8;
				}
				// Only ARGS_ARE_XY_VALUES offsets; point matching is rare.
				let (dx, dy) = if flags & 2 != 0 { (dx, dy) } else { (0.0, 0.0) };
				let child_m = [a, b, c, dd, dx, dy];
				// m ∘ child_m
				let comb = [
					m[0] * child_m[0] + m[2] * child_m[1],
					m[1] * child_m[0] + m[3] * child_m[1],
					m[0] * child_m[2] + m[2] * child_m[3],
					m[1] * child_m[2] + m[3] * child_m[3],
					m[0] * child_m[4] + m[2] * child_m[5] + m[4],
					m[1] * child_m[4] + m[3] * child_m[5] + m[5],
				];
				self.add_outline(child, comb, depth + 1, out);
				if flags & 0x20 == 0 {
					break;
				}
			}
			return Some(());
		}
		let contours = contours as usize;
		let mut ends = Vec::with_capacity(contours);
		for i in 0..contours {
			ends.push(usize::from(u16_at(d, at + 10 + i * 2)?));
		}
		let points = ends.last().map_or(0, |&e| e + 1);
		if points > 0x10000 {
			return None;
		}
		let mut p = at + 10 + contours * 2;
		let ins = usize::from(u16_at(d, p)?);
		p += 2 + ins;
		let mut flags = Vec::with_capacity(points);
		while flags.len() < points {
			let f = *d.get(p)?;
			p += 1;
			flags.push(f);
			if f & 8 != 0 {
				let n = *d.get(p)?;
				p += 1;
				for _ in 0..n {
					flags.push(f);
				}
			}
		}
		flags.truncate(points);
		let mut coords = |short: u8, same: u8| -> Option<Vec<i32>> {
			let mut v = 0i32;
			let mut out = Vec::with_capacity(points);
			for &f in &flags {
				if f & short != 0 {
					let b = i32::from(*d.get(p)?);
					p += 1;
					v += if f & same != 0 { b } else { -b };
				} else if f & same == 0 {
					v += i32::from(i16_at(d, p)?);
					p += 2;
				}
				out.push(v);
			}
			Some(out)
		};
		let xs = coords(0x02, 0x10)?;
		let ys = coords(0x04, 0x20)?;
		let tf = |x: f32, y: f32| (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]);
		let mut start = 0;
		for &end in &ends {
			if end < start || end >= points {
				return None;
			}
			let pts: Vec<(f32, f32, bool)> = (start..=end)
				.map(|i| (xs[i] as f32, ys[i] as f32, flags[i] & 1 != 0))
				.collect();
			start = end + 1;
			if pts.len() < 2 {
				continue;
			}
			// Start at an on-curve point (or the midpoint of two off-curve
			// points).
			let n = pts.len();
			let first_on = pts.iter().position(|p| p.2);
			let (sx, sy, rot) = match first_on {
				Some(i) => (pts[i].0, pts[i].1, i),
				None => ((pts[0].0 + pts[1].0) / 2.0, (pts[0].1 + pts[1].1) / 2.0, 0),
			};
			let mut contour = vec![tf(sx, sy)];
			let mut cur = (sx, sy);
			let mut ctrl: Option<(f32, f32)> = None;
			for k in 1..=n {
				let p = pts[(rot + k) % n];
				match (p.2, ctrl) {
					(true, None) => {
						contour.push(tf(p.0, p.1));
						cur = (p.0, p.1);
					}
					(true, Some(c)) => {
						flatten(cur, c, (p.0, p.1), &tf, &mut contour);
						cur = (p.0, p.1);
						ctrl = None;
					}
					(false, None) => ctrl = Some((p.0, p.1)),
					(false, Some(c)) => {
						let mid = ((c.0 + p.0) / 2.0, (c.1 + p.1) / 2.0);
						flatten(cur, c, mid, &tf, &mut contour);
						cur = mid;
						ctrl = Some((p.0, p.1));
					}
				}
			}
			if let Some(c) = ctrl {
				flatten(cur, c, (sx, sy), &tf, &mut contour);
			}
			out.contours.push(contour);
		}
		Some(())
	}
}

/// Appends a quadratic curve as line segments (end points only).
fn flatten(
	p0: (f32, f32),
	c: (f32, f32),
	p1: (f32, f32),
	tf: &impl Fn(f32, f32) -> (f32, f32),
	out: &mut Vec<(f32, f32)>,
) {
	// Deviation of the control point from the chord sets the step count;
	// font units, so 16 steps at most is plenty at subtitle sizes.
	let dev = ((p0.0 - 2.0 * c.0 + p1.0).powi(2) + (p0.1 - 2.0 * c.1 + p1.1).powi(2)).sqrt();
	let steps = (dev / 24.0).sqrt().ceil().clamp(1.0, 16.0) as usize;
	for i in 1..=steps {
		let t = i as f32 / steps as f32;
		let u = 1.0 - t;
		let x = u * u * p0.0 + 2.0 * u * t * c.0 + t * t * p1.0;
		let y = u * u * p0.1 + 2.0 * u * t * c.1 + t * t * p1.1;
		out.push(tf(x, y));
	}
}

/// A coverage mask (0.0-1.0 per pixel).
#[derive(Debug, Clone)]
pub struct Mask {
	pub width: usize,
	pub height: usize,
	pub data: Vec<f32>,
}

/// Accumulates outline coverage (font-rs).
pub struct Rasterizer {
	w: usize,
	h: usize,
	acc: Vec<f32>,
}

impl Rasterizer {
	pub fn new(w: usize, h: usize) -> Self {
		Self { w, h, acc: vec![0.0; w * h + 4] }
	}

	/// Adds a line from `p0` to `p1` (pixels, y down). Points are clamped
	/// to the canvas horizontally; rows outside it are skipped.
	pub fn line(&mut self, p0: Point, p1: Point) {
		if (p0.y - p1.y).abs() <= f32::EPSILON || self.w == 0 {
			return;
		}
		let maxx = self.w as f32 - 1.001;
		let p0 = Point { x: p0.x.clamp(0.0, maxx), y: p0.y };
		let p1 = Point { x: p1.x.clamp(0.0, maxx), y: p1.y };
		let (dir, p0, p1) = if p0.y < p1.y { (1.0, p0, p1) } else { (-1.0, p1, p0) };
		let dxdy = (p1.x - p0.x) / (p1.y - p0.y);
		let mut x = p0.x;
		if p0.y < 0.0 {
			x -= p0.y * dxdy;
		}
		let y0 = p0.y.max(0.0) as usize;
		let y1 = (p1.y.ceil().max(0.0) as usize).min(self.h);
		for y in y0..y1 {
			let line = y * self.w;
			let dy = ((y + 1) as f32).min(p1.y) - (y as f32).max(p0.y);
			let xnext = x + dxdy * dy;
			let d = dy * dir;
			let (x0, x1) = if x < xnext { (x, xnext) } else { (xnext, x) };
			let x0f = x0.floor();
			let x0i = x0f as usize;
			let x1c = x1.ceil();
			let x1i = x1c as usize;
			let a = &mut self.acc;
			if x1i <= x0i + 1 {
				let xmf = 0.5 * (x + xnext) - x0f;
				a[line + x0i] += d - d * xmf;
				a[line + x0i + 1] += d * xmf;
			} else {
				let s = (x1 - x0).recip();
				let x0frac = x0 - x0f;
				let a0 = 0.5 * s * (1.0 - x0frac) * (1.0 - x0frac);
				let x1frac = x1 - x1c + 1.0;
				let am = 0.5 * s * x1frac * x1frac;
				a[line + x0i] += d * a0;
				if x1i == x0i + 2 {
					a[line + x0i + 1] += d * (1.0 - a0 - am);
				} else {
					let a1 = s * (1.5 - x0frac);
					a[line + x0i + 1] += d * (a1 - a0);
					for xi in x0i + 2..x1i - 1 {
						a[line + xi] += d * s;
					}
					let a2 = a1 + (x1i - x0i - 3) as f32 * s;
					a[line + x1i - 1] += d * (1.0 - a2 - am);
				}
				a[line + x1i] += d * am;
			}
			x = xnext;
		}
	}

	/// The accumulated coverage.
	pub fn finish(self) -> Mask {
		let mut data = Vec::with_capacity(self.w * self.h);
		let mut sum = 0.0f32;
		for &v in &self.acc[..self.w * self.h] {
			sum += v;
			data.push(sum.abs().min(1.0));
		}
		Mask { width: self.w, height: self.h, data }
	}
}

/// Where to look for a default font, in order.
pub const SYSTEM_FONTS: &[&str] = &[
	"/System/Library/Fonts/Supplemental/Arial.ttf",
	"/Library/Fonts/Arial.ttf",
	"/System/Library/Fonts/Helvetica.ttc",
	"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
	"/usr/share/fonts/TTF/DejaVuSans.ttf",
	"/usr/share/fonts/dejavu/DejaVuSans.ttf",
	"/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
	"/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
	"/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
	"C:\\Windows\\Fonts\\arial.ttf",
];

/// The first readable font of `RMP_FONT` and [`SYSTEM_FONTS`].
pub fn default_font() -> Result<Font> {
	let env = std::env::var("RMP_FONT").ok();
	for path in env.iter().map(String::as_str).chain(SYSTEM_FONTS.iter().copied()) {
		if let Ok(f) = Font::open(std::path::Path::new(path)) {
			return Ok(f);
		}
	}
	Err(Message::Other(
		"subtitles: no TrueType font found; pass fontfile=<path.ttf> or set RMP_FONT",
	))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn square_coverage_is_exact() {
		let mut r = Rasterizer::new(8, 8);
		let sq = [(2.0, 2.0), (6.0, 2.0), (6.0, 6.0), (2.0, 6.0)];
		for i in 0..4 {
			let (a, b) = (sq[i], sq[(i + 1) % 4]);
			r.line(Point { x: a.0, y: a.1 }, Point { x: b.0, y: b.1 });
		}
		let m = r.finish();
		for y in 0..8 {
			for x in 0..8 {
				let want = if (2..6).contains(&x) && (2..6).contains(&y) { 1.0 } else { 0.0 };
				assert!((m.data[y * 8 + x] - want).abs() < 1e-5, "({x}, {y})");
			}
		}
		// Half-pixel edges give half coverage.
		let mut r = Rasterizer::new(4, 4);
		let sq = [(0.5, 1.0), (2.5, 1.0), (2.5, 3.0), (0.5, 3.0)];
		for i in 0..4 {
			let (a, b) = (sq[i], sq[(i + 1) % 4]);
			r.line(Point { x: a.0, y: a.1 }, Point { x: b.0, y: b.1 });
		}
		let m = r.finish();
		assert!((m.data[4] - 0.5).abs() < 1e-5);
		assert!((m.data[5] - 1.0).abs() < 1e-5);
		assert!((m.data[6] - 0.5).abs() < 1e-5);
	}

	#[test]
	fn garbage_is_rejected_without_panicking() {
		assert!(Font::parse(Vec::new()).is_err());
		assert!(Font::parse(vec![0, 1, 0, 0, 0, 9, 0, 0]).is_err());
		let mut v = vec![0u8; 300];
		v[..4].copy_from_slice(&[0, 1, 0, 0]);
		v[5] = 200; // 200 tables, none inside the data
		assert!(Font::parse(v).is_err());
	}

	#[test]
	fn system_font_draws_letters() {
		let Ok(font) = default_font() else {
			eprintln!("no system font; skipped");
			return;
		};
		let g = font.glyph('A');
		assert_ne!(g, 0);
		assert_eq!(font.glyph('\u{10FFFF}'), 0);
		assert!(font.advance(g) > 0.0);
		let o = font.outline(g);
		assert!(!o.contours.is_empty());
		assert!(font.outline(font.glyph(' ')).contours.is_empty());
	}
}
