//! `yadif`: "yet another deinterlacing filter" (FFmpeg's `vf_yadif`, the
//! deinterlacer FFmpeg users reach for first), bit-exact with FFmpeg's C
//! code.
//!
//! Every output picture keeps one field of the current frame and
//! rebuilds the other field's lines. Each missing sample is predicted
//! spatially (the best of five edge directions through the lines above and
//! below, checked over three neighbouring pixels) and the prediction is
//! clamped to the range the temporal neighbours allow: the same position
//! in the previous and next frames, and how much they differ, so still
//! areas keep full vertical resolution and moving areas fall back to
//! interpolation without combing.
//!
//! Options, positional: `mode` — `send_frame` (0, default: one frame per
//! frame), `send_field` (1: one frame per field, doubling the frame rate),
//! `send_frame_nospatial` (2) and `send_field_nospatial` (3), which skip
//! the spatial interlacing check; `parity` — `auto` (default), `tff`,
//! `bff`; `deint` — `all` (default) or `interlaced`. RMP frames carry no
//! interlacing flags, so `auto` means top field first (FFmpeg's choice for
//! frames not marked interlaced) and `interlaced` deinterlaces every frame.
//!
//! The filter works on every pixel format: planar YUV and grey at any
//! depth like FFmpeg, and also NV12 and packed RGB, whose interleaved
//! components are filtered independently.
//!
//! Timing follows FFmpeg: the first frame is output when the second
//! arrives (so it has a "next"), the last at [`VideoFilter::flush`]
//! (with a repeated "next"). In `send_field` modes the output frame rate
//! doubles and the second field of each frame is stamped halfway between
//! the frame and the next one.

use super::planes::{check_frame, geometry, get, put};
use super::{FilterDesc, VideoFilter, VideoLink};
use crate::core::{BufferPool, Keyframe, Time, TimeBase, VideoFrame};
use crate::message::{Message, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parity {
	Auto,
	Tff,
	Bff,
}

/// A frame with its planes unpacked into samples.
#[derive(Debug, Clone)]
struct Field {
	frame: VideoFrame,
	planes: Vec<Vec<u16>>,
}

#[derive(Debug)]
pub struct Yadif {
	mode: u8,
	parity: Parity,
	prev: Option<Field>,
	cur: Option<Field>,
	next: Option<Field>,
	/// The second field of `cur` is still to be output (`send_field`).
	pending: bool,
	pool: BufferPool,
}

impl Yadif {
	/// `mode` 0-3 as FFmpeg's; see the module documentation.
	pub fn new(mode: u8, parity: Parity) -> Self {
		Self {
			mode: mode & 3,
			parity,
			prev: None,
			cur: None,
			next: None,
			pending: false,
			pool: BufferPool::default(),
		}
	}

	pub fn from_desc(desc: &FilterDesc) -> std::result::Result<Self, String> {
		let v = desc.bind(&[&["mode"], &["parity"], &["deint"]])?;
		let mode = match v[0].as_deref().unwrap_or("send_frame") {
			"send_frame" | "0" => 0,
			"send_field" | "1" => 1,
			"send_frame_nospatial" | "2" => 2,
			"send_field_nospatial" | "3" => 3,
			m => return Err(format!("yadif: invalid mode '{m}'")),
		};
		let parity = match v[1].as_deref().unwrap_or("auto") {
			"auto" | "-1" => Parity::Auto,
			"tff" | "0" => Parity::Tff,
			"bff" | "1" => Parity::Bff,
			p => return Err(format!("yadif: invalid parity '{p}'")),
		};
		match v[2].as_deref().unwrap_or("all") {
			"all" | "0" | "interlaced" | "1" => {}
			d => return Err(format!("yadif: invalid deint '{d}'")),
		}
		Ok(Self::new(mode, parity))
	}

	fn tff(&self) -> bool {
		self.parity != Parity::Bff
	}

	fn unpack(frame: VideoFrame) -> Result<Field> {
		check_frame(&frame, "yadif")?;
		let geom = geometry(&frame.pixel, frame.width, frame.height);
		let mut planes = Vec::with_capacity(geom.len());
		for (i, g) in geom.iter().enumerate() {
			let src = frame.plane(i).ok_or(Message::Other("yadif: missing plane"))?;
			let n = g.width * g.step;
			let mut samples = Vec::with_capacity(n * g.height);
			for row in src.rows_iter().take(g.height) {
				samples.extend((0..n).map(|x| get(row, x, g.bytes)));
			}
			planes.push(samples);
		}
		Ok(Field { frame, planes })
	}

	/// Builds one output picture: `parity` selects the lines kept from
	/// `cur` (FFmpeg's `filter(ctx, out, parity, tff)`).
	fn render(&self, parity: bool) -> Result<VideoFrame> {
		let (Some(prev), Some(cur), Some(next)) = (&self.prev, &self.cur, &self.next) else {
			return Err(Message::Other("yadif: missing reference frames"));
		};
		let f = &cur.frame;
		let geom = geometry(&f.pixel, f.width, f.height);
		let total: usize = geom.iter().map(|g| g.size()).sum();
		let mut buffer = self.pool.take_filled(total, 0);
		let data = buffer.vec_mut();
		let mut at = 0;
		let mut line = Vec::new();
		for (i, g) in geom.iter().enumerate() {
			line.clear();
			line.resize(g.width * g.step * g.height, 0);
			filter_plane(
				&mut line,
				[&prev.planes[i], &cur.planes[i], &next.planes[i]],
				g.width,
				g.height,
				g.step,
				parity,
				parity ^ self.tff(),
				self.mode,
			);
			let out = &mut data[at..at + g.size()];
			for (k, &s) in line.iter().enumerate() {
				put(out, k, g.bytes, s);
			}
			at += g.size();
		}
		// Missing lines are interpolated from all three pictures.
		let corrupt = prev.frame.corrupt || f.corrupt || next.frame.corrupt;
		let out = VideoFrame::from_packed(
			buffer.freeze(),
			f.width,
			f.height,
			f.pixel.clone(),
			f.keyframe,
			f.pts,
		);
		Ok(out.with_corrupt(corrupt))
	}

	/// Outputs field `second` of the current frame.
	fn emit(&mut self, second: bool, out: &mut Vec<VideoFrame>) -> Result<()> {
		let tff = self.tff();
		let mut frame = self.render(tff ^ !second)?;
		if self.mode & 1 == 1 {
			let cur = self.cur.as_ref().and_then(|c| c.frame.pts);
			frame.pts = if second {
				let next = self.next.as_ref().and_then(|n| n.frame.pts);
				cur.zip(next).and_then(|(c, n)| half_sum(c, n))
			} else {
				cur.and_then(|c| half_sum(c, c))
			};
			if second {
				frame.keyframe = Keyframe::NonKey;
			}
		}
		self.pending = self.mode & 1 == 1 && !second;
		out.push(frame);
		Ok(())
	}

	fn push_field(&mut self, field: Field, out: &mut Vec<VideoFrame>) -> Result<()> {
		if self.pending {
			self.emit(true, out)?;
		}
		self.prev = self.cur.take();
		self.cur = self.next.take();
		self.next = Some(field);
		if self.cur.is_none() {
			self.cur = self.next.clone();
		}
		if self.prev.is_none() {
			return Ok(());
		}
		self.emit(false, out)
	}
}

/// `a + b` in a time base with twice the resolution of `a`'s: the
/// midpoint of `a` and `b`, or `a` itself when `b == a`.
fn half_sum(a: Time, b: Time) -> Option<Time> {
	let base = a.base();
	let b = b.rescale(base)?;
	match base.den.checked_mul(2) {
		Some(den) => Some(Time::new(a.ticks().checked_add(b.ticks())?, TimeBase::new(base.num, den))),
		None if base.num.is_multiple_of(2) => {
			Some(Time::new(a.ticks().checked_add(b.ticks())?, TimeBase::new(base.num / 2, base.den)))
		}
		None => Some(Time::new(a.ticks() / 2 + b.ticks() / 2, base)),
	}
}

/// The rows one output line of the field being rebuilt reads.
struct Lines<'a> {
	/// `cur` one line up and one line down (mirrored at the edges).
	cm: &'a [u16],
	cp: &'a [u16],
	/// `prev` and `next` at the same two lines.
	pm: &'a [u16],
	pp: &'a [u16],
	nm: &'a [u16],
	np: &'a [u16],
	/// `prev2` / `next2` at this line, and two lines up and down.
	p2: &'a [u16],
	n2: &'a [u16],
	p2m: &'a [u16],
	n2m: &'a [u16],
	p2p: &'a [u16],
	n2p: &'a [u16],
}

/// FFmpeg's `filter_line_c` + `filter_edges` for one line of `w` pixels of
/// `step` components: the spatial check is skipped within 3 pixels of the
/// left and right edges.
fn filter_line(dst: &mut [u16], l: &Lines, w: usize, step: usize, mode: u8) {
	if step == 1 && w > 6 {
		// Planar: the edges sample by sample, the middle through fixed
		// windows (no bounds checks in the hot loop).
		for x in (0..3).chain(w - 3..w) {
			dst[x] = predict(l, x, 1, false, mode);
		}
		for (x, out) in dst.iter_mut().enumerate().take(w - 3).skip(3) {
			*out = predict_window(l, x, mode);
		}
		return;
	}
	for x in 0..w {
		let edge = x < 3 || x + 3 >= w;
		for c in 0..step {
			let i = x * step + c;
			dst[i] = predict(l, i, step, !edge, mode);
		}
	}
}

/// The temporal clamp shared by both paths: `spatial_pred` limited by the
/// temporal neighbours of sample `i`.
#[inline(always)]
fn clamp_temporal(l: &Lines, i: usize, cc: i32, e: i32, spatial_pred: i32, mode: u8) -> u16 {
	let at = |row: &[u16]| i32::from(row[i]);
	let (p2, n2) = (at(l.p2), at(l.n2));
	let d = (p2 + n2) >> 1;
	let temporal_diff0 = (p2 - n2).abs();
	let temporal_diff1 = ((at(l.pm) - cc).abs() + (at(l.pp) - e).abs()) >> 1;
	let temporal_diff2 = ((at(l.nm) - cc).abs() + (at(l.np) - e).abs()) >> 1;
	let mut diff = (temporal_diff0 >> 1).max(temporal_diff1).max(temporal_diff2);
	if mode & 2 == 0 {
		let b = (at(l.p2m) + at(l.n2m)) >> 1;
		let f = (at(l.p2p) + at(l.n2p)) >> 1;
		let max = (d - e).max(d - cc).max((b - cc).min(f - e));
		let min = (d - e).min(d - cc).min((b - cc).max(f - e));
		diff = diff.max(min).max(-max);
	}
	spatial_pred.clamp(d - diff, (d + diff).max(d - diff)) as u16
}

/// FFmpeg's `CHECK` cascade over the lines above (`m`) and below (`p`),
/// indexed in pixels from the centre (`m(0)` is the sample above).
#[inline(always)]
fn spatial(m: impl Fn(isize) -> i32, p: impl Fn(isize) -> i32) -> i32 {
	let score =
		|j: isize| (m(j - 1) - p(-j - 1)).abs() + (m(j) - p(-j)).abs() + (m(j + 1) - p(1 - j)).abs();
	let mut spatial_pred = (m(0) + p(0)) >> 1;
	let mut spatial_score = score(0) - 1;
	for dir in [-1isize, 1] {
		let sc = score(dir);
		if sc < spatial_score {
			spatial_score = sc;
			spatial_pred = (m(dir) + p(-dir)) >> 1;
			let sc = score(2 * dir);
			if sc < spatial_score {
				spatial_score = sc;
				spatial_pred = (m(2 * dir) + p(-2 * dir)) >> 1;
			}
		}
	}
	spatial_pred
}

/// One sample at index `i`, any `step`.
fn predict(l: &Lines, i: usize, step: usize, check: bool, mode: u8) -> u16 {
	let cc = i32::from(l.cm[i]);
	let e = i32::from(l.cp[i]);
	let spatial_pred = if check {
		let at = |row: &[u16], j: isize| i32::from(row[(i as isize + j * step as isize) as usize]);
		spatial(|j| at(l.cm, j), |j| at(l.cp, j))
	} else {
		(cc + e) >> 1
	};
	clamp_temporal(l, i, cc, e, spatial_pred, mode)
}

/// One planar sample away from the edges: the 7-pixel windows above and
/// below are copied into arrays first.
#[inline(always)]
fn predict_window(l: &Lines, x: usize, mode: u8) -> u16 {
	let wm: &[u16; 7] = l.cm[x - 3..x + 4].try_into().expect("window");
	let wp: &[u16; 7] = l.cp[x - 3..x + 4].try_into().expect("window");
	let m = |j: isize| i32::from(wm[(j + 3) as usize]);
	let p = |j: isize| i32::from(wp[(j + 3) as usize]);
	let spatial_pred = spatial(m, p);
	clamp_temporal(l, x, m(0), p(0), spatial_pred, mode)
}

/// Planes at least this large are filtered on several threads.
const PARALLEL_SAMPLES: usize = 128 * 1024;

/// FFmpeg's `filter_slice` for one plane of `w` pixels of `step`
/// components and `h` rows: lines of the kept field are copied, the others
/// rebuilt; large planes are split into bands of rows across threads (as
/// FFmpeg's slice threading).
#[allow(clippy::too_many_arguments)]
fn filter_plane(
	dst: &mut [u16],
	[prev, cur, next]: [&[u16]; 3],
	w: usize,
	h: usize,
	step: usize,
	parity: bool,
	field_parity: bool,
	mode: u8,
) {
	let n = w * step;
	if n == 0 || h == 0 {
		return;
	}
	let (prev2, next2) = if field_parity { (prev, cur) } else { (cur, next) };
	fn rows(plane: &[u16], y: usize, n: usize) -> &[u16] {
		&plane[y * n..(y + 1) * n]
	}
	let row = |plane, y| rows(plane, y, n);
	let line = |y: usize, out: &mut [u16]| {
		if (y & 1 == 1) == parity {
			out.copy_from_slice(row(cur, y));
			return;
		}
		// FFmpeg's mrefs / prefs: mirrored at the top and bottom.
		let up = if y > 0 { y - 1 } else { y + 1 };
		let down = if y + 1 < h { y + 1 } else { y - 1 };
		let mode = if y == 1 || y + 2 == h { 2 } else { mode };
		// Two lines away (only read by the spatial interlacing check).
		let up2 = if mode & 2 == 0 { (2 * up).checked_sub(y).unwrap_or(y).min(h - 1) } else { y };
		let down2 = if mode & 2 == 0 { (2 * down).checked_sub(y).unwrap_or(y).min(h - 1) } else { y };
		let lines = Lines {
			cm: row(cur, up),
			cp: row(cur, down),
			pm: row(prev, up),
			pp: row(prev, down),
			nm: row(next, up),
			np: row(next, down),
			p2: row(prev2, y),
			n2: row(next2, y),
			p2m: row(prev2, up2),
			n2m: row(next2, up2),
			p2p: row(prev2, down2),
			n2p: row(next2, down2),
		};
		filter_line(out, &lines, w, step, mode);
	};
	let threads = if n * h >= PARALLEL_SAMPLES {
		crate::codecs::threading::default_threads().clamp(1, 16).min(h / 16).max(1)
	} else {
		1
	};
	if threads == 1 {
		for (y, out) in dst.chunks_mut(n).take(h).enumerate() {
			line(y, out);
		}
		return;
	}
	let band = h.div_ceil(threads);
	std::thread::scope(|scope| {
		for (b, chunk) in dst[..n * h].chunks_mut(band * n).enumerate() {
			let line = &line;
			scope.spawn(move || {
				for (k, out) in chunk.chunks_mut(n).enumerate() {
					line(b * band + k, out);
				}
			});
		}
	});
}

impl VideoFilter for Yadif {
	fn name(&self) -> &'static str {
		"yadif"
	}

	fn configure(&mut self, input: &VideoLink) -> Result<VideoLink> {
		if input.width < 3 || input.height < 3 {
			return Err(Message::Other("yadif: pictures under 3x3 are not supported"));
		}
		self.prev = None;
		self.cur = None;
		self.next = None;
		self.pending = false;
		let mut out = input.clone();
		if self.mode & 1 == 1 {
			out.frame_time_base = input.frame_time_base.map(|tb| match tb.den.checked_mul(2) {
				Some(den) => TimeBase::new(tb.num, den),
				None => TimeBase::new(tb.num.div_ceil(2), tb.den),
			});
		}
		Ok(out)
	}

	fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
		let field = Self::unpack(frame)?;
		self.push_field(field, out)
	}

	fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
		if self.cur.is_some() {
			// The last frame, with a copy of itself as "next" stamped one
			// frame later (FFmpeg's `request_frame` at EOF).
			let mut last = self.next.clone().ok_or(Message::Other("yadif: no frame"))?;
			let cur_pts = self.cur.as_ref().and_then(|c| c.frame.pts);
			last.frame.pts = last.frame.pts.zip(cur_pts).and_then(|(n, c)| {
				let c = c.rescale(n.base())?;
				Some(Time::new(n.ticks().checked_mul(2)?.checked_sub(c.ticks())?, n.base()))
			});
			self.push_field(last, out)?;
		}
		if self.pending {
			self.emit(true, out)?;
		}
		self.prev = None;
		self.cur = None;
		self.next = None;
		Ok(())
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::Pixel;
	use crate::process::filter::VideoChain;

	fn gray(w: u32, h: u32, f: impl Fn(u32, u32) -> u8, pts: u64) -> VideoFrame {
		let data: Vec<u8> =
			(0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| f(x, y)).collect();
		let tb = TimeBase::new(1, 25);
		VideoFrame::from_packed(
			data,
			w,
			h,
			Pixel::from_name("gray").unwrap(),
			Keyframe::Key,
			Some(Time::new(pts, tb)),
		)
	}

	#[test]
	fn still_pictures_pass_through() {
		// A static picture: the temporal check keeps every line.
		let pic = |x: u32, y: u32| (x * 7 + y * 13) as u8;
		let mut c = VideoChain::parse("yadif").unwrap();
		let mut out = Vec::new();
		for n in 0..3 {
			out.extend(c.push(gray(16, 8, pic, n)).unwrap());
		}
		out.extend(c.flush().unwrap());
		assert_eq!(out.len(), 3);
		for (n, f) in out.iter().enumerate() {
			assert_eq!(f.data(), gray(16, 8, pic, 0).data());
			assert_eq!(f.pts.unwrap().ticks(), n as u64);
		}
	}

	#[test]
	fn combing_is_removed() {
		// A frame whose odd lines differ from its neighbours' is combed:
		// they are rebuilt from the kept (even) lines.
		let flat = |_: u32, _: u32| 0;
		let comb = |_: u32, y: u32| if y % 2 == 1 { 200 } else { 100 };
		let mut c = VideoChain::parse("yadif=0:tff").unwrap();
		let mut out = Vec::new();
		for (n, f) in [&flat as &dyn Fn(u32, u32) -> u8, &comb, &flat].into_iter().enumerate() {
			out.extend(c.push(gray(16, 8, f, n as u64)).unwrap());
		}
		out.extend(c.flush().unwrap());
		assert_eq!(out.len(), 3);
		assert!(out[1].data().iter().all(|&v| v == 100), "{:?}", out[1].data());
	}

	#[test]
	fn send_field_doubles_the_rate() {
		let mut c = VideoChain::parse("yadif=send_field").unwrap();
		let link = c
			.configure(&VideoLink::new(
				8,
				4,
				Pixel::from_name("gray").unwrap(),
				Some(TimeBase::new(1, 25)),
			))
			.unwrap();
		assert_eq!(link.frame_time_base, Some(TimeBase::new(1, 50)));
		let mut out = Vec::new();
		for n in 0..3 {
			out.extend(c.push(gray(8, 4, |x, _| x as u8, n)).unwrap());
		}
		out.extend(c.flush().unwrap());
		let pts: Vec<u64> = out.iter().map(|f| f.pts.unwrap().ticks()).collect();
		assert_eq!(pts, vec![0, 1, 2, 3, 4, 5]);
		assert!(out.iter().all(|f| f.pts.unwrap().base() == TimeBase::new(1, 50)));
	}
}
