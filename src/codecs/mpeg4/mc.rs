//! Motion compensation for MPEG-4 Part 2 / H.263: half-sample and
//! quarter-sample interpolation, exactly as FFmpeg's `hpeldsp` and
//! `qpeldsp` C code compute it (so pictures match FFmpeg's bit for bit),
//! plus global motion compensation (`mpegvideodsp`'s `gmc` / `gmc1`).
//!
//! Blocks are always fetched into a small buffer first. Positions past
//! the reference picture's edge read the nearest edge sample (FFmpeg's
//! `emulated_edge_mc`); in-bounds blocks are copied directly. The
//! interpolators then work on the buffer, so they never index outside it.

/// How a predicted block is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
	/// Store, rounding halves up.
	Put,
	/// Store, rounding halves down (`no_rounding` P/S pictures).
	PutNoRnd,
	/// Average with what is already there (bidirectional prediction).
	Avg,
}

impl Op {
	/// Rounding used for intermediate stages.
	#[inline]
	fn no_rnd(self) -> bool {
		self == Op::PutNoRnd
	}

	#[inline]
	fn store(self, dst: &mut u8, v: u8) {
		*dst = match self {
			Op::Avg => ((u16::from(*dst) + u16::from(v) + 1) >> 1) as u8,
			_ => v,
		};
	}
}

/// A reference plane.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
	pub data: &'a [u8],
	pub stride: usize,
	/// Samples readable before edge replication starts (FFmpeg's
	/// `h_edge_pos` / `v_edge_pos`).
	pub edge_w: i32,
	pub edge_h: i32,
}

/// Largest fetched block: 17×17 (+1 row for field prediction).
pub const FETCH: usize = 24;

impl Plane<'_> {
	/// Copies `w`×`h` samples whose top-left is (`x`, `y`) into `out`
	/// (rows `FETCH` apart). Rows step by `y_step` (2 for one field of a
	/// frame); every coordinate is clamped into the edge, as FFmpeg's
	/// edge emulation does in frame coordinates.
	pub fn fetch(
		&self,
		x: i32,
		y: i32,
		y_step: i32,
		w: usize,
		h: usize,
		out: &mut [u8; FETCH * FETCH],
	) {
		let (ew, eh) = (self.edge_w.max(1), self.edge_h.max(1));
		let last_y = y + y_step * (h as i32 - 1);
		let inside = x >= 0 && y >= 0 && x + w as i32 <= ew && last_y < eh && last_y >= 0;
		if inside {
			for r in 0..h {
				let at = (y + y_step * r as i32) as usize * self.stride + x as usize;
				if let Some(src) = self.data.get(at..at + w) {
					out[r * FETCH..r * FETCH + w].copy_from_slice(src);
					continue;
				}
				// Only reachable with an inconsistent plane; keep going safely.
				out[r * FETCH..r * FETCH + w].fill(128);
			}
			return;
		}
		for r in 0..h {
			let sy = (y + y_step * r as i32).clamp(0, eh - 1) as usize;
			for c in 0..w {
				let sx = (x + c as i32).clamp(0, ew - 1) as usize;
				out[r * FETCH + c] = self.data.get(sy * self.stride + sx).copied().unwrap_or(128);
			}
		}
	}
}

/// A destination block: `dst[at + y * stride + x]`.
pub struct Dst<'d> {
	pub data: &'d mut [u8],
	pub at: usize,
	pub stride: usize,
}

impl Dst<'_> {
	#[inline]
	fn put(&mut self, x: usize, y: usize, v: u8, op: Op) {
		if let Some(d) = self.data.get_mut(self.at + y * self.stride + x) {
			op.store(d, v);
		}
	}
}

/// Half-sample prediction of a `w`×`h` block from `src` (a fetched
/// buffer, rows `FETCH` apart, holding `(w + 1)`×`(h + 1)` samples).
/// `dxy`: bit 0 horizontal half, bit 1 vertical half.
pub fn hpel(dst: &mut Dst, src: &[u8; FETCH * FETCH], w: usize, h: usize, dxy: u32, op: Op) {
	let s = |x: usize, y: usize| u16::from(src[y * FETCH + x]);
	let nr = u16::from(op.no_rnd());
	for y in 0..h {
		for x in 0..w {
			let v = match dxy & 3 {
				0 => s(x, y),
				1 => (s(x, y) + s(x + 1, y) + 1 - nr) >> 1,
				2 => (s(x, y) + s(x, y + 1) + 1 - nr) >> 1,
				_ => (s(x, y) + s(x + 1, y) + s(x, y + 1) + s(x + 1, y + 1) + 2 - nr) >> 2,
			};
			dst.put(x, y, v as u8, op);
		}
	}
}

/// Mirrored sample index for the 8-tap MPEG-4 filter over `n + 1`
/// samples (0..=n): the filter never reads outside the block.
#[inline]
fn mirror(j: i32, n: i32) -> usize {
	if j < 0 {
		(-j - 1) as usize
	} else if j > n {
		(2 * n + 1 - j) as usize
	} else {
		j as usize
	}
}

/// The MPEG-4 quarter-sample lowpass of sample `i` of a line of `n + 1`
/// samples read through `at` (FFmpeg's `mpeg4_qpel*_lowpass` taps:
/// 20, -6, 3, -1 with mirroring at the block edge).
#[inline]
fn tap(at: impl Fn(usize) -> i32, i: i32, n: i32) -> i32 {
	let p = |k: i32| at(mirror(i + k, n));
	(p(0) + p(1)) * 20 - (p(-1) + p(2)) * 6 + (p(-2) + p(3)) * 3 - (p(-3) + p(4))
}

#[inline]
fn round_tap(v: i32, no_rnd: bool) -> u8 {
	((v + if no_rnd { 15 } else { 16 }) >> 5).clamp(0, 255) as u8
}

/// A scratch block with rows `FETCH` apart.
type Buf = [u8; FETCH * FETCH];

/// Horizontal lowpass of `rows` rows of `n + 1` samples into `out`.
fn h_lowpass(out: &mut Buf, src: &Buf, n: usize, rows: usize, no_rnd: bool) {
	for y in 0..rows {
		let line = &src[y * FETCH..];
		for x in 0..n {
			out[y * FETCH + x] = round_tap(tap(|k| i32::from(line[k]), x as i32, n as i32), no_rnd);
		}
	}
}

/// Vertical lowpass of `n` columns of `n + 1` samples into `out`.
fn v_lowpass(out: &mut Buf, src: &Buf, n: usize, no_rnd: bool) {
	for x in 0..n {
		for y in 0..n {
			let v = tap(|k| i32::from(src[k * FETCH + x]), y as i32, n as i32);
			out[y * FETCH + x] = round_tap(v, no_rnd);
		}
	}
}

/// `out = avg(a, b)` over `rows` rows of `n` samples (`a` and `b` start
/// at the given offsets of their buffers).
fn l2(out: &mut Buf, a: (&Buf, usize), b: (&Buf, usize), n: usize, rows: usize, no_rnd: bool) {
	let r = u16::from(!no_rnd);
	for y in 0..rows {
		for x in 0..n {
			let va = u16::from(a.0[a.1 + y * FETCH + x]);
			let vb = u16::from(b.0[b.1 + y * FETCH + x]);
			out[y * FETCH + x] = ((va + vb + r) >> 1) as u8;
		}
	}
}

/// Writes `n`×`n` samples of `src` (from `off`) with `op`.
fn emit(dst: &mut Dst, src: &Buf, off: usize, n: usize, op: Op) {
	for y in 0..n {
		for x in 0..n {
			dst.put(x, y, src[off + y * FETCH + x], op);
		}
	}
}

/// Quarter-sample prediction of an `n`×`n` block (n = 8 or 16) from a
/// fetched `(n + 1)`×`(n + 1)` buffer; `dxy` = `(my & 3) << 2 | (mx & 3)`.
/// Mirrors FFmpeg's `qpel{8,16}_mc{xy}_c` functions one for one: in the
/// `put_no_rnd` variant every stage rounds down; in `put` and `avg` every
/// stage rounds up, and `avg` then averages the result into the
/// destination.
pub fn qpel(dst: &mut Dst, full: &Buf, n: usize, dxy: u32, op: Op) {
	let nr = op.no_rnd();
	let fin = if op == Op::Avg { Op::Avg } else { Op::Put };
	let mut a = [0u8; FETCH * FETCH];
	let mut b = [0u8; FETCH * FETCH];
	let mut c = [0u8; FETCH * FETCH];
	let row1 = FETCH;
	match dxy {
		0 => emit(dst, full, 0, n, fin),
		// mc10, mc30: H averaged with the full samples (left or right).
		1 | 3 => {
			h_lowpass(&mut a, full, n, n, nr);
			l2(&mut b, (full, usize::from(dxy == 3)), (&a, 0), n, n, nr);
			emit(dst, &b, 0, n, fin);
		}
		// mc20: H.
		2 => {
			h_lowpass(&mut a, full, n, n, nr);
			emit(dst, &a, 0, n, fin);
		}
		// mc01, mc03: V averaged with the full samples (above or below).
		4 | 12 => {
			v_lowpass(&mut a, full, n, nr);
			l2(&mut b, (full, if dxy == 12 { row1 } else { 0 }), (&a, 0), n, n, nr);
			emit(dst, &b, 0, n, fin);
		}
		// mc02: V.
		8 => {
			v_lowpass(&mut a, full, n, nr);
			emit(dst, &a, 0, n, fin);
		}
		// mc11, mc31, mc13, mc33: H averaged with the full samples, then
		// V of that, averaged with it.
		5 | 7 | 13 | 15 => {
			h_lowpass(&mut a, full, n, n + 1, nr);
			l2(&mut b, (&a, 0), (full, usize::from(dxy & 3 == 3)), n, n + 1, nr);
			v_lowpass(&mut c, &b, n, nr);
			l2(&mut a, (&b, if dxy >= 12 { row1 } else { 0 }), (&c, 0), n, n, nr);
			emit(dst, &a, 0, n, fin);
		}
		// mc21, mc23 (x half, y quarter): H, then V of that, averaged
		// with H (the row below for mc23).
		6 | 14 => {
			h_lowpass(&mut a, full, n, n + 1, nr);
			v_lowpass(&mut b, &a, n, nr);
			l2(&mut c, (&a, if dxy == 14 { row1 } else { 0 }), (&b, 0), n, n, nr);
			emit(dst, &c, 0, n, fin);
		}
		// mc12, mc32 (x quarter, y half): H averaged with the full
		// samples (the next column for mc32), then V.
		9 | 11 => {
			h_lowpass(&mut a, full, n, n + 1, nr);
			l2(&mut b, (&a, 0), (full, usize::from(dxy == 11)), n, n + 1, nr);
			v_lowpass(&mut c, &b, n, nr);
			emit(dst, &c, 0, n, fin);
		}
		// mc22: H then V.
		_ => {
			h_lowpass(&mut a, full, n, n + 1, nr);
			v_lowpass(&mut b, &a, n, nr);
			emit(dst, &b, 0, n, fin);
		}
	}
}
