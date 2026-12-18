//! Sample-level tools of the encoder: forward transforms, quantisation,
//! the decoder-exact inverse path, intra reference gathering, motion
//! compensation, and SAD / SATD costs.
//!
//! Everything a decoder reproduces (dequantisation, inverse transforms,
//! intra prediction, interpolation) either calls the decoder's own code
//! (`hevc::transform`, `hevc::intra`) or follows the standard's equations
//! sample for sample, so the encoder's reconstruction is the decoder's.
//!
//! HM counterparts: `TComTrQuant.cpp` (`xT`, `xQuant`), `TComPrediction`,
//! `TComInterpolationFilter`, `TComRdCost` (`xGetHADs`).

use super::super::ctu::chroma_qp;
use super::super::intra::{self, Refs};
use super::super::picture::Plane;
use super::super::transform::{DCT_MATRIX, idct_scalar, idst4};
use crate::codecs::threading;

/// A plane of 8-bit samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane8 {
	pub data: Vec<u8>,
	pub width: usize,
	pub height: usize,
}

impl Plane8 {
	pub fn new(width: usize, height: usize) -> Self {
		Self { data: vec![0; width * height], width, height }
	}

	#[inline]
	pub fn at(&self, x: usize, y: usize) -> u8 {
		self.data[y * self.width + x]
	}

	/// Sample at (x, y) with coordinates clamped into the plane (the
	/// reference padding of 8.5.3.3.3).
	#[inline]
	pub fn clamped(&self, x: isize, y: isize) -> u8 {
		let x = x.clamp(0, self.width as isize - 1) as usize;
		let y = y.clamp(0, self.height as isize - 1) as usize;
		self.data[y * self.width + x]
	}

	/// Copies an `n`x`n` block at (x, y) into `out` (stride `n`).
	pub fn block(&self, x: usize, y: usize, w: usize, h: usize, out: &mut [u8]) {
		for r in 0..h {
			let s = (y + r) * self.width + x;
			out[r * w..r * w + w].copy_from_slice(&self.data[s..s + w]);
		}
	}

	/// Writes a `w`x`h` block at (x, y) from `src` (stride `w`).
	pub fn put(&mut self, x: usize, y: usize, w: usize, h: usize, src: &[u8]) {
		for r in 0..h {
			let d = (y + r) * self.width + x;
			self.data[d..d + w].copy_from_slice(&src[r * w..r * w + w]);
		}
	}
}

// ---------------------------------------------------------------------
// Transforms and quantisation.
// ---------------------------------------------------------------------

const DST: [[i32; 4]; 4] =
	[[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

/// Basis coefficient k, n of the `size`-point DCT (or the DST for
/// `dst`).
#[inline]
fn basis(size: usize, dst: bool, k: usize, n: usize) -> i32 {
	if dst { DST[k][n] } else { i32::from(DCT_MATRIX[k * (32 / size)][n]) }
}

/// `out[k] = Σ M[k][i] · x[i]` for the `n`-point DCT, with the even-odd
/// decomposition (HM `partialButterfly*`): odd rows from the differences
/// of mirrored inputs, even rows as the `n/2`-point transform of their
/// sums.
fn dct_1d(x: &[i32], n: usize, out: &mut [i32]) {
	if n == 4 {
		for (k, o) in out[..4].iter_mut().enumerate() {
			*o = (0..4).map(|i| basis(4, false, k, i) * x[i]).sum();
		}
		return;
	}
	let h = n / 2;
	let mut e = [0i32; 16];
	let mut o = [0i32; 16];
	for k in 0..h {
		e[k] = x[k] + x[n - 1 - k];
		o[k] = x[k] - x[n - 1 - k];
	}
	let step = 32 / n;
	for r in 0..h {
		let row = &DCT_MATRIX[(2 * r + 1) * step];
		out[2 * r + 1] = (0..h).map(|k| i32::from(row[k]) * o[k]).sum();
	}
	let mut even = [0i32; 16];
	dct_1d(&e[..h], h, &mut even);
	for r in 0..h {
		out[2 * r] = even[r];
	}
}

/// One row or column of the forward transform.
fn forward_1d(x: &[i32], n: usize, dst: bool, out: &mut [i32]) {
	if dst {
		for (k, o) in out[..4].iter_mut().enumerate() {
			*o = (0..4).map(|i| basis(4, true, k, i) * x[i]).sum();
		}
	} else {
		dct_1d(x, n, out);
	}
}

/// Forward transform of an `n`x`n` residual (raster order) into
/// coefficients `out[v * n + u]` (`u` horizontal frequency), HM's
/// `xT` shifts for 8-bit video: `log2 - 1` after the rows, `log2 + 6`
/// after the columns. `dst`: the 4x4 DST of intra luma.
/// `tmp`: scratch space of at least `n * n`.
pub fn forward(res: &[i32], log2: u32, dst: bool, out: &mut [i32], tmp: &mut [i32]) {
	let n = 1usize << log2;
	let (s1, s2) = (log2 - 1, log2 + 6);
	let mut line = [0i32; 32];
	// Rows: tmp[u * n + y].
	for y in 0..n {
		forward_1d(&res[y * n..y * n + n], n, dst, &mut line);
		for u in 0..n {
			tmp[u * n + y] = (line[u] + (1 << (s1 - 1))) >> s1;
		}
	}
	// Columns (the row results stay within 16 bits, so i32 sums do not
	// overflow).
	for u in 0..n {
		forward_1d(&tmp[u * n..u * n + n], n, dst, &mut line);
		for v in 0..n {
			out[v * n + u] = ((line[v] + (1 << (s2 - 1))) >> s2).clamp(-32768, 32767);
		}
	}
}

/// `QuantScales` of HM (2^14 / levelScale * 2^6).
const QUANT: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];
/// The decoder's `levelScale`.
const LEVEL_SCALE: [i64; 6] = [40, 45, 51, 57, 64, 72];

/// Chroma QP of luma QP `qp` (4:2:0, no offsets).
pub fn chroma_qp_of(qp: i32) -> i32 {
	chroma_qp(qp.clamp(0, 57))
}

/// Dead-zone quantisation (HM `xQuant` without RDOQ). `intra` picks the
/// rounding offset (1/3 intra, 1/6 inter). Returns the number of
/// non-zero levels.
pub fn quantize(coeffs: &[i32], log2: u32, qp: i32, intra: bool, levels: &mut [i32]) -> usize {
	let n = 1usize << log2;
	let qbits = 14 + qp / 6 + (7 - log2 as i32);
	let scale = QUANT[(qp % 6) as usize];
	let offset = (if intra { 171i64 } else { 85 }) << (qbits - 9);
	let mut nz = 0;
	for (l, &c) in levels[..n * n].iter_mut().zip(&coeffs[..n * n]) {
		let a = ((i64::from(c.unsigned_abs()) * scale + offset) >> qbits).min(32767) as i32;
		*l = if c < 0 { -a } else { a };
		nz += usize::from(a != 0);
	}
	nz
}

/// Dequantisation and inverse transform exactly as the decoder does them
/// (flat scaling), giving the residual in `res` (`tmp`: scratch space of
/// at least `n * n`).
pub fn reconstruct_residual(
	levels: &[i32],
	log2: u32,
	qp: i32,
	dst: bool,
	res: &mut [i32],
	tmp: &mut [i32],
) {
	let n = 1usize << log2;
	let shift = 8 + log2 - 5;
	let scale = LEVEL_SCALE[(qp % 6) as usize] << (qp / 6);
	let add = 1i64 << (shift - 1);
	let (mut max_x, mut max_y) = (0, 0);
	for y in 0..n {
		for x in 0..n {
			let l = levels[y * n + x];
			res[y * n + x] = if l == 0 {
				0
			} else {
				max_x = max_x.max(x);
				max_y = max_y.max(y);
				((i64::from(l) * scale * 16 + add) >> shift).clamp(-32768, 32767) as i32
			};
		}
	}
	if dst {
		idst4(res, 8);
	} else {
		idct_scalar(res, n, max_x, max_y, 8, tmp);
	}
}

// ---------------------------------------------------------------------
// Intra prediction.
// ---------------------------------------------------------------------

/// Reference samples of an `n`x`n` block at (x0, y0) of `plane` with
/// substitution (8.4.4.2.2). `avail(x, y)` tells whether the plane sample
/// at (x, y) is coded already (and inside the picture).
pub fn intra_refs(
	plane: &Plane8,
	x0: usize,
	y0: usize,
	n: usize,
	avail: impl Fn(isize, isize) -> bool,
) -> Refs {
	let mut r = Refs { left: [0; 129], top: [0; 129] };
	let n2 = 2 * n;
	let (xi, yi) = (x0 as isize, y0 as isize);
	let mut left_ok = [false; 64];
	let mut top_ok = [false; 64];
	let mut any = false;
	for k in 0..n2 {
		left_ok[k] = avail(xi - 1, yi + k as isize);
		top_ok[k] = avail(xi + k as isize, yi - 1);
		if left_ok[k] {
			r.left[1 + k] = u16::from(plane.at(x0 - 1, y0 + k));
		}
		if top_ok[k] {
			r.top[1 + k] = u16::from(plane.at(x0 + k, y0 - 1));
		}
		any |= left_ok[k] | top_ok[k];
	}
	let corner_ok = avail(xi - 1, yi - 1);
	if corner_ok {
		r.left[0] = u16::from(plane.at(x0 - 1, y0 - 1));
	}
	if !(any || corner_ok) {
		r.left[..=n2].fill(128);
		r.top[..=n2].fill(128);
		return r;
	}
	// First available sample in the order bottom-left -> corner -> top-right.
	let mut prev = if left_ok[n2 - 1] {
		r.left[n2]
	} else {
		let from_left = (0..n2).rev().find(|&k| left_ok[k]).map(|k| r.left[1 + k]);
		let v = from_left
			.or(corner_ok.then_some(r.left[0]))
			.or_else(|| (0..n2).find(|&k| top_ok[k]).map(|k| r.top[1 + k]))
			.unwrap_or(128);
		r.left[n2] = v;
		v
	};
	for k in (0..n2 - 1).rev() {
		if left_ok[k] {
			prev = r.left[1 + k];
		} else {
			r.left[1 + k] = prev;
		}
	}
	if corner_ok {
		prev = r.left[0];
	} else {
		r.left[0] = prev;
	}
	r.top[0] = r.left[0];
	for k in 0..n2 {
		if top_ok[k] {
			prev = r.top[1 + k];
		} else {
			r.top[1 + k] = prev;
		}
	}
	r
}

/// Scratch space for the decoder's intra predictor.
pub struct IntraScratch {
	plane: Plane,
}

impl Default for IntraScratch {
	fn default() -> Self {
		Self { plane: Plane::with_depth(32, 32, 0, 0, true) }
	}
}

impl std::fmt::Debug for IntraScratch {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str("IntraScratch")
	}
}

/// Intra prediction of an `n`x`n` block in `mode` into `out` (stride
/// `n`), with the decoder's own filtering and predictor. `luma` enables
/// the reference smoothing and the boundary filters.
pub fn intra_predict(
	s: &mut IntraScratch,
	refs: &Refs,
	n: usize,
	mode: u32,
	luma: bool,
	out: &mut [u8],
) {
	let mut r = Refs { left: refs.left, top: refs.top };
	if luma {
		intra::filter_refs(&mut r, n, mode, false, 8);
	}
	intra::predict(&mut s.plane, 0, n, mode, &r, luma, 8);
	let d = s.plane.px::<u8>();
	for y in 0..n {
		out[y * n..y * n + n].copy_from_slice(&d[y * 32..y * 32 + n]);
	}
}

// ---------------------------------------------------------------------
// Motion compensation (8.5.3.3.3), 8-bit uni-prediction.
// ---------------------------------------------------------------------

const LUMA_FILTER: [[i32; 8]; 4] = [
	[0, 0, 0, 64, 0, 0, 0, 0],
	[-1, 4, -10, 58, 17, -5, 1, 0],
	[-1, 4, -11, 40, 40, -11, 4, -1],
	[0, 1, -5, 17, 58, -10, 4, -1],
];
const CHROMA_FILTER: [[i32; 4]; 8] = [
	[0, 64, 0, 0],
	[-2, 58, 10, -2],
	[-4, 54, 16, -2],
	[-6, 46, 28, -4],
	[-4, 36, 36, -4],
	[-4, 28, 46, -6],
	[-2, 16, 54, -4],
	[-2, 10, 58, -2],
];

/// Separable interpolation with `TAPS` taps at fractions (fx, fy) of a
/// `w`x`h` block whose integer position is (x, y), reading `plane` with
/// clamped coordinates; the 8-bit uni-prediction rounding.
#[allow(clippy::too_many_arguments)]
fn interp<const TAPS: usize>(
	plane: &Plane8,
	x: isize,
	y: isize,
	w: usize,
	h: usize,
	fx: &[i32; TAPS],
	fy: &[i32; TAPS],
	frac: (bool, bool),
	out: &mut [u8],
) {
	let half = (TAPS / 2 - 1) as isize;
	let clip = |v: i32| ((v + 32) >> 6).clamp(0, 255) as u8;
	// Inside the plane with the filter taps: read rows directly.
	let (pw, ph) = (plane.width as isize, plane.height as isize);
	if x - half >= 0 && y - half >= 0 && x + w as isize + half < pw && y + h as isize + half < ph {
		let s = plane.width;
		let at = |c: isize, r: isize| r as usize * s + c as usize;
		let d = &plane.data;
		match frac {
			(false, false) => {
				for r in 0..h {
					let o = at(x, y + r as isize);
					out[r * w..r * w + w].copy_from_slice(&d[o..o + w]);
				}
			}
			(true, false) => {
				for r in 0..h {
					let o = at(x - half, y + r as isize);
					for c in 0..w {
						let src = &d[o + c..o + c + TAPS];
						let v: i32 = src.iter().zip(fx).map(|(&p, &f)| f * i32::from(p)).sum();
						out[r * w + c] = clip(v);
					}
				}
			}
			(false, true) => {
				for r in 0..h {
					let o = at(x, y + r as isize - half);
					for c in 0..w {
						let mut v = 0;
						for (t, &f) in fy.iter().enumerate() {
							v += f * i32::from(d[o + t * s + c]);
						}
						out[r * w + c] = clip(v);
					}
				}
			}
			(true, true) => {
				let rows = h + TAPS - 1;
				let mut tmp = vec![0i32; rows * w];
				for r in 0..rows {
					let o = at(x - half, y + r as isize - half);
					for c in 0..w {
						let src = &d[o + c..o + c + TAPS];
						tmp[r * w + c] = src.iter().zip(fx).map(|(&p, &f)| f * i32::from(p)).sum();
					}
				}
				for r in 0..h {
					for c in 0..w {
						let mut v = 0;
						for (t, &f) in fy.iter().enumerate() {
							v += f * tmp[(r + t) * w + c];
						}
						out[r * w + c] = clip(v >> 6);
					}
				}
			}
		}
		return;
	}
	match frac {
		(false, false) => {
			for r in 0..h {
				for c in 0..w {
					out[r * w + c] = plane.clamped(x + c as isize, y + r as isize);
				}
			}
		}
		(true, false) => {
			for r in 0..h {
				for c in 0..w {
					let mut s = 0;
					for (t, &f) in fx.iter().enumerate() {
						s += f * i32::from(plane.clamped(x + c as isize + t as isize - half, y + r as isize));
					}
					out[r * w + c] = clip(s);
				}
			}
		}
		(false, true) => {
			for r in 0..h {
				for c in 0..w {
					let mut s = 0;
					for (t, &f) in fy.iter().enumerate() {
						s += f * i32::from(plane.clamped(x + c as isize, y + r as isize + t as isize - half));
					}
					out[r * w + c] = clip(s);
				}
			}
		}
		(true, true) => {
			let rows = h + TAPS - 1;
			let mut tmp = vec![0i32; rows * w];
			for r in 0..rows {
				for c in 0..w {
					let mut s = 0;
					for (t, &f) in fx.iter().enumerate() {
						s += f
							* i32::from(plane.clamped(x + c as isize + t as isize - half, y + r as isize - half));
					}
					tmp[r * w + c] = s;
				}
			}
			for r in 0..h {
				for c in 0..w {
					let mut s = 0;
					for (t, &f) in fy.iter().enumerate() {
						s += f * tmp[(r + t) * w + c];
					}
					out[r * w + c] = clip(s >> 6);
				}
			}
		}
	}
}

/// Luma prediction of the `w`x`h` block at (x, y) with quarter-sample
/// motion `mv`.
pub fn mc_luma(
	plane: &Plane8,
	x: usize,
	y: usize,
	w: usize,
	h: usize,
	mv: [i16; 2],
	out: &mut [u8],
) {
	let (mx, my) = (i32::from(mv[0]), i32::from(mv[1]));
	let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
	interp::<8>(
		plane,
		x as isize + (mx >> 2) as isize,
		y as isize + (my >> 2) as isize,
		w,
		h,
		&LUMA_FILTER[fx],
		&LUMA_FILTER[fy],
		(fx != 0, fy != 0),
		out,
	);
}

/// Chroma prediction (4:2:0: eighth-sample motion) of the block at
/// chroma position (x, y).
pub fn mc_chroma(
	plane: &Plane8,
	x: usize,
	y: usize,
	w: usize,
	h: usize,
	mv: [i16; 2],
	out: &mut [u8],
) {
	let (mx, my) = (i32::from(mv[0]), i32::from(mv[1]));
	let (fx, fy) = ((mx & 7) as usize, (my & 7) as usize);
	interp::<4>(
		plane,
		x as isize + (mx >> 3) as isize,
		y as isize + (my >> 3) as isize,
		w,
		h,
		&CHROMA_FILTER[fx],
		&CHROMA_FILTER[fy],
		(fx != 0, fy != 0),
		out,
	);
}

/// Margin of the padded reference planes used by motion search.
pub const PAD: usize = 80;

/// A reference picture for motion search: the luma plane and its three
/// half-sample planes, each padded by [`PAD`] samples of edge replication
/// (which equals the clamping of 8.5.3.3.3).
#[derive(Debug, Clone)]
pub struct SearchPlanes {
	pub stride: usize,
	/// Full, horizontal half, vertical half, diagonal half.
	pub planes: [Vec<u8>; 4],
}

impl SearchPlanes {
	/// Builds the planes on up to `workers` threads.
	pub fn new(luma: &Plane8, workers: usize) -> Self {
		let (w, h) = (luma.width, luma.height);
		let stride = w + 2 * PAD;
		let rows = h + 2 * PAD;
		let mut full = vec![0u8; stride * rows];
		for r in 0..rows {
			let sy = r.saturating_sub(PAD).min(h - 1);
			let src = &luma.data[sy * w..sy * w + w];
			let row = &mut full[r * stride..(r + 1) * stride];
			row[..PAD].fill(src[0]);
			row[PAD..PAD + w].copy_from_slice(src);
			row[PAD + w..].fill(src[w - 1]);
		}
		let f = &LUMA_FILTER[2];
		let clip = |v: i32| ((v + 32) >> 6).clamp(0, 255) as u8;
		let mut hp = vec![0u8; stride * rows];
		let mut vp = vec![0u8; stride * rows];
		let mut dp = vec![0u8; stride * rows];
		// Horizontal intermediates (no shift for 8-bit) for the diagonal.
		let mut hi = vec![0i32; stride * rows];
		// Bands of rows on up to `workers` threads (rows are independent).
		let band = rows.div_ceil(workers.max(1) * 4).max(8);
		let full_ref = &full;
		threading::bands(
			workers,
			hp.chunks_mut(band * stride).zip(hi.chunks_mut(band * stride)).enumerate(),
			|_, (i, (hp, hi))| {
				for lr in 0..hp.len() / stride {
					let r = i * band + lr;
					for c in 3..stride - 4 {
						let at = r * stride + c;
						let s: i32 = (0..8).map(|t| f[t] * i32::from(full_ref[at + t - 3])).sum();
						hi[lr * stride + c] = s;
						hp[lr * stride + c] = clip(s);
					}
				}
			},
		);
		let hi_ref = &hi;
		threading::bands(
			workers,
			vp.chunks_mut(band * stride).zip(dp.chunks_mut(band * stride)).enumerate(),
			|_, (i, (vp, dp))| {
				for lr in 0..vp.len() / stride {
					let r = i * band + lr;
					if r < 3 || r >= rows - 4 {
						continue;
					}
					for c in 0..stride {
						let at = r * stride + c;
						let (mut v, mut d) = (0, 0);
						for (t, &ft) in f.iter().enumerate() {
							v += ft * i32::from(full_ref[at + t * stride - 3 * stride]);
							d += ft * hi_ref[at + t * stride - 3 * stride];
						}
						vp[lr * stride + c] = clip(v);
						dp[lr * stride + c] = clip(d >> 6);
					}
				}
			},
		);
		Self { stride, planes: [full, hp, vp, dp] }
	}

	/// Offset of picture position (x, y) in the padded planes.
	#[inline]
	pub fn offset(&self, x: isize, y: isize) -> usize {
		((y + PAD as isize) as usize) * self.stride + (x + PAD as isize) as usize
	}

	/// Whether a `w`x`h` block at (x, y) with motion `mv` can be read from
	/// the padded planes (with room for the quarter-sample averaging).
	pub fn fits(&self, x: usize, y: usize, w: usize, h: usize, mv: [i16; 2]) -> bool {
		let rows = self.planes[0].len() / self.stride;
		// Padded coordinates of the block's integer position.
		let bx = x as isize + (isize::from(mv[0]) >> 2) + PAD as isize;
		let by = y as isize + (isize::from(mv[1]) >> 2) + PAD as isize;
		bx >= 8
			&& by >= 8
			&& bx + w as isize + 8 <= self.stride as isize
			&& by + h as isize + 8 <= rows as isize
	}

	/// Approximate prediction of a block at quarter-sample motion `mv`
	/// (exact at full and half positions; quarter positions average the
	/// two nearest, as x264 does) into `out` (stride `w`).
	pub fn predict(&self, x: usize, y: usize, w: usize, h: usize, mv: [i16; 2], out: &mut [u8]) {
		let (mx, my) = (i32::from(mv[0]), i32::from(mv[1]));
		let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
		let base = self.offset(x as isize + (mx >> 2) as isize, y as isize + (my >> 2) as isize);
		let s = self.stride;
		// Half-sample plane and offset of position (2*ix + hx, 2*iy + hy)
		// in half units relative to the block's integer position.
		let src = |hx: usize, hy: usize| -> (&[u8], usize) {
			let (ix, fxh) = (hx / 2, hx % 2);
			let (iy, fyh) = (hy / 2, hy % 2);
			(&self.planes[fxh + 2 * fyh][..], base + iy * s + ix)
		};
		if fx % 2 == 0 && fy % 2 == 0 {
			let (p, o) = src(fx / 2, fy / 2);
			for r in 0..h {
				out[r * w..r * w + w].copy_from_slice(&p[o + r * s..o + r * s + w]);
			}
			return;
		}
		// Quarter position: the two nearest half positions (in half units).
		let (ax, bx) = (fx / 2, fx.div_ceil(2));
		let (ay, by) = (fy / 2, fy.div_ceil(2));
		let (a, b) = if fx % 2 == 1 && fy % 2 == 1 {
			// Diagonal quarter: average the two half positions on the
			// other diagonal, as x264 does.
			((bx, ay), (ax, by))
		} else {
			((ax, ay), (bx, by))
		};
		let (pa, oa) = src(a.0, a.1);
		let (pb, ob) = src(b.0, b.1);
		for r in 0..h {
			for c in 0..w {
				let va = u16::from(pa[oa + r * s + c]);
				let vb = u16::from(pb[ob + r * s + c]);
				out[r * w + c] = ((va + vb + 1) >> 1) as u8;
			}
		}
	}
}

// ---------------------------------------------------------------------
// Costs.
// ---------------------------------------------------------------------

/// SAD of a `w`x`h` source block (stride `w`) against a padded plane at
/// `off` with stride `s`.
pub fn sad_at(src: &[u8], w: usize, h: usize, plane: &[u8], off: usize, s: usize) -> u32 {
	let mut t = 0u32;
	for r in 0..h {
		let a = &src[r * w..r * w + w];
		let b = &plane[off + r * s..off + r * s + w];
		t += a.iter().zip(b).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum::<u32>();
	}
	t
}

/// Sum of absolute 4x4 Hadamard-transformed differences of two `w`x`h`
/// blocks (stride `w`), halved as HM does.
pub fn satd(a: &[u8], b: &[u8], w: usize, h: usize) -> u32 {
	let mut total = 0u32;
	for by in (0..h).step_by(4) {
		for bx in (0..w).step_by(4) {
			let mut d = [0i32; 16];
			for r in 0..4 {
				for c in 0..4 {
					let i = (by + r) * w + bx + c;
					d[r * 4 + c] = i32::from(a[i]) - i32::from(b[i]);
				}
			}
			for r in 0..4 {
				let (s0, s1) = (d[r * 4] + d[r * 4 + 1], d[r * 4] - d[r * 4 + 1]);
				let (s2, s3) = (d[r * 4 + 2] + d[r * 4 + 3], d[r * 4 + 2] - d[r * 4 + 3]);
				d[r * 4] = s0 + s2;
				d[r * 4 + 1] = s1 + s3;
				d[r * 4 + 2] = s0 - s2;
				d[r * 4 + 3] = s1 - s3;
			}
			let mut s = 0u32;
			for c in 0..4 {
				let (s0, s1) = (d[c] + d[4 + c], d[c] - d[4 + c]);
				let (s2, s3) = (d[8 + c] + d[12 + c], d[8 + c] - d[12 + c]);
				s += (s0 + s2).unsigned_abs()
					+ (s1 + s3).unsigned_abs()
					+ (s0 - s2).unsigned_abs()
					+ (s1 - s3).unsigned_abs();
			}
			total += (s + 1) >> 1;
		}
	}
	total
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Forward then inverse transform of a residual without quantisation
	/// loss comes back to within rounding.
	#[test]
	fn transforms_invert() {
		for log2 in 2..=5u32 {
			for dst in [false, true] {
				if dst && log2 != 2 {
					continue;
				}
				let n = 1usize << log2;
				let res: Vec<i32> = (0..n * n).map(|i| ((i * 37 + 11) % 61) as i32 - 30).collect();
				let mut c = vec![0i32; n * n];
				let mut tmp = vec![0i32; n * n];
				forward(&res, log2, dst, &mut c, &mut tmp);
				// QP 4: levelScale 64 << 0 with quant scale 16384 is identity
				// up to the transform scaling.
				let mut lv = vec![0i32; n * n];
				quantize(&c, log2, 4, true, &mut lv);
				let mut back = vec![0i32; n * n];
				reconstruct_residual(&lv, log2, 4, dst, &mut back, &mut tmp);
				let err: i32 = res.iter().zip(&back).map(|(a, b)| (a - b).abs()).max().unwrap();
				assert!(err <= 2, "log2 {log2} dst {dst}: max error {err}");
			}
		}
	}

	#[test]
	fn butterfly_matches_the_matrix() {
		for n in [4usize, 8, 16, 32] {
			let x: Vec<i32> = (0..n).map(|i| ((i * 53 + 7) % 511) as i32 - 255).collect();
			let mut fast = [0i32; 32];
			dct_1d(&x, n, &mut fast);
			for k in 0..n {
				let slow: i32 = (0..n).map(|i| basis(n, false, k, i) * x[i]).sum();
				assert_eq!(fast[k], slow, "n {n} k {k}");
			}
		}
	}

	/// The direct path inside the picture matches the clamped path.
	#[test]
	fn interpolation_paths_agree() {
		let mut p = Plane8::new(64, 48);
		for (i, v) in p.data.iter_mut().enumerate() {
			*v = ((i * 7919) % 251) as u8;
		}
		for mv in [[0i16, 0], [1, 0], [0, 3], [5, 7], [-9, 6]] {
			for (x, y) in [(16usize, 16usize), (0, 0), (48, 32)] {
				let mut a = [0u8; 256];
				let mut b = [0u8; 256];
				mc_luma(&p, x, y, 16, 16, mv, &mut a);
				// Reference: every sample through the clamped reader.
				let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
				let mut big = Plane8::new(64 + 64, 48 + 64);
				for yy in 0..big.height {
					for xx in 0..big.width {
						big.data[yy * big.width + xx] = p.clamped(xx as isize - 32, yy as isize - 32);
					}
				}
				interp::<8>(
					&big,
					x as isize + 32 + (isize::from(mv[0]) >> 2),
					y as isize + 32 + (isize::from(mv[1]) >> 2),
					16,
					16,
					&LUMA_FILTER[fx],
					&LUMA_FILTER[fy],
					(fx != 0, fy != 0),
					&mut b,
				);
				assert_eq!(a, b, "mv {mv:?} at {x},{y}");
			}
		}
	}

	#[test]
	fn half_sample_planes_match_exact_interpolation() {
		let mut p = Plane8::new(40, 24);
		for (i, v) in p.data.iter_mut().enumerate() {
			*v = ((i * 7919) % 251) as u8;
		}
		let sp = SearchPlanes::new(&p, 2);
		for mv in [[0i16, 0], [2, 0], [0, 2], [2, 2], [-6, 10], [6, -2], [-34, -18]] {
			let mut exact = [0u8; 64];
			let mut fast = [0u8; 64];
			mc_luma(&p, 8, 4, 8, 8, mv, &mut exact);
			sp.predict(8, 4, 8, 8, mv, &mut fast);
			assert_eq!(exact, fast, "mv {mv:?}");
		}
	}
}
