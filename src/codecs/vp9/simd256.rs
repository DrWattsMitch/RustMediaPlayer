//! 256-bit AVX2 versions of the VP9 hot loops, for 16- and 32-wide rows:
//! the 8-tap sub-pixel convolution (blocks 16, 32 and 64 wide) and the
//! "dual" loop filters, which filter two adjacent 8-pixel edge segments
//! (16 lines) in one pass (libvpx `vpx_convolve8_avx2`,
//! `vpx_lpf_horizontal_16_dual_avx2`).
//!
//! Each is bit-exact with the scalar code in `inter.rs` / `loopfilter.rs`
//! (and with the 128-bit kernels in `simd.rs`, whose arithmetic it
//! repeats lane for lane); the tests below compare them. Everything here
//! runs only through [`crate::avx2_kernel!`] entry points, so the CPU is
//! known to have AVX2 (see `crate::simd::avx2`).

use super::decoder::Plane;
use super::inter::{MAX, RefPlane, Scratch};
use super::loopfilter::Thresholds;
use super::tables::SUBPEL_FILTERS;
use crate::avx2_kernel;
use crate::simd::avx2::{I16x16, I32x8, U8x32, transpose8x8x2};
use crate::simd::{I16x8, U8x16};

// ---------------------------------------------------------------------------
// Inter prediction

/// An 8-tap kernel as four `(k[2p], k[2p + 1])` pairs for `madd`.
#[derive(Clone, Copy)]
struct Taps([I16x16; 4]);

impl Taps {
	#[target_feature(enable = "avx2")]
	#[inline]
	fn new(k: &[i16; 8]) -> Self {
		let pair = |p: usize| I16x8::from_array(std::array::from_fn(|i| k[2 * p + i % 2]));
		let (a, b, c, d) = (pair(0), pair(1), pair(2), pair(3));
		Self([
			I16x16::from_halves(a, a),
			I16x16::from_halves(b, b),
			I16x16::from_halves(c, c),
			I16x16::from_halves(d, d),
		])
	}

	/// `(sum_t k[t] * a[t] + 64) >> 7` for 16 lanes, exact in 32 bits; the
	/// later pack to bytes is the clip.
	#[target_feature(enable = "avx2")]
	#[inline]
	fn apply(&self, a: &[I16x16; 8]) -> I16x16 {
		let mut lo = I32x8::splat(64);
		let mut hi = I32x8::splat(64);
		for p in 0..4 {
			lo = lo.add(a[2 * p].zip_lo(a[2 * p + 1]).madd(self.0[p]));
			hi = hi.add(a[2 * p].zip_hi(a[2 * p + 1]).madd(self.0[p]));
		}
		// zip_lo/zip_hi → madd → pack_i16 is natural order (avx2.rs).
		lo.shr(7).pack_i16(hi.shr(7))
	}
}

/// 16 outputs of the horizontal filter: `row[c..c + 23]` is read.
#[target_feature(enable = "avx2")]
#[inline]
fn h16(k: &Taps, row: &[u8], c: usize) -> I16x16 {
	let win = &row[c..c + 23];
	let v: [I16x16; 8] = [
		I16x16::load_u8(&win[0..]),
		I16x16::load_u8(&win[1..]),
		I16x16::load_u8(&win[2..]),
		I16x16::load_u8(&win[3..]),
		I16x16::load_u8(&win[4..]),
		I16x16::load_u8(&win[5..]),
		I16x16::load_u8(&win[6..]),
		I16x16::load_u8(&win[7..]),
	];
	k.apply(&v)
}

/// 16 outputs of the vertical filter: rows `base + t * stride` (t = 0..8),
/// columns `c..c + 16`.
#[target_feature(enable = "avx2")]
#[inline]
fn v16(k: &Taps, data: &[u8], base: usize, stride: usize, c: usize) -> I16x16 {
	let at = base + c;
	let win = &data[at..at + 7 * stride + 16];
	let v: [I16x16; 8] = [
		I16x16::load_u8(&win[0..]),
		I16x16::load_u8(&win[stride..]),
		I16x16::load_u8(&win[2 * stride..]),
		I16x16::load_u8(&win[3 * stride..]),
		I16x16::load_u8(&win[4 * stride..]),
		I16x16::load_u8(&win[5 * stride..]),
		I16x16::load_u8(&win[6 * stride..]),
		I16x16::load_u8(&win[7 * stride..]),
	];
	k.apply(&v)
}

avx2_kernel! {
	/// [`super::inter::predict`] for 8-bit blocks whose width is a multiple
	/// of 16 (16, 32, 64): rows are produced 32 pixels at a time (16 for a
	/// 16-wide block).
	#[allow(clippy::too_many_arguments)]
	pub fn predict(
		scratch: &mut Scratch,
		src: &RefPlane,
		dst: &mut [u8],
		dst_stride: usize,
		x: usize,
		y: usize,
		w: usize,
		h: usize,
		mv_row: i32,
		mv_col: i32,
		filter: u8,
		avg: bool,
	) {
		debug_assert!(w.is_multiple_of(16) && w <= 64);
		let kernels = &SUBPEL_FILTERS[usize::from(filter.min(3))];
		let (phase_x, phase_y) = ((mv_col & 15) as usize, (mv_row & 15) as usize);
		let x0 = x as i64 + i64::from(mv_col >> 4) - 3;
		let y0 = y as i64 + i64::from(mv_row >> 4) - 3;
		let (sw, sh) = (src.width as i64, src.height as i64);
		let (bw, bh) = (w + 7, h + 7);
		let inside = x0 >= 0 && y0 >= 0 && x0 + bw as i64 <= sw && y0 + bh as i64 <= sh;
		let Scratch { block: emu, temp } = scratch;
		let (block, base, stride): (&[u8], usize, usize) = if inside {
			(src.data, y0 as usize * src.stride + x0 as usize, src.stride)
		} else {
			// Edge emulation as in `simd::predict`.
			for r in 0..bh {
				let sy = (y0 + r as i64).clamp(0, sh - 1) as usize;
				let row = &src.data[sy * src.stride..];
				for (c, o) in emu[r * MAX..r * MAX + bw].iter_mut().enumerate() {
					*o = row[(x0 + c as i64).clamp(0, sw - 1) as usize];
				}
			}
			(&emu[..], 0, MAX)
		};

		// Horizontal pass into `temp` (64-wide rows), or straight through.
		let (rows_from, rows_base, rows_stride): (&[u8], usize, usize) = if phase_x != 0 {
			let k = Taps::new(&kernels[phase_x]);
			let (r0, r1) = if phase_y != 0 { (0, bh) } else { (3, 3 + h) };
			for r in r0..r1 {
				let row = &block[base + r * stride..base + r * stride + w + 7];
				let out = &mut temp[r * 64..r * 64 + w];
				let mut c = 0;
				while c + 32 <= w {
					h16(&k, row, c).pack_u8(h16(&k, row, c + 16)).store(&mut out[c..]);
					c += 32;
				}
				if c < w {
					h16(&k, row, c).pack_u8_16().store(&mut out[c..]);
				}
			}
			(&temp[..], 0, 64)
		} else {
			(block, base + 3, stride)
		};

		let k = Taps::new(&kernels[phase_y]);
		for r in 0..h {
			let out = &mut dst[(y + r) * dst_stride + x..(y + r) * dst_stride + x + w];
			let at = rows_base + r * rows_stride;
			let mut c = 0;
			while c + 32 <= w {
				let v = if phase_y != 0 {
					v16(&k, rows_from, at, rows_stride, c).pack_u8(v16(&k, rows_from, at, rows_stride, c + 16))
				} else {
					U8x32::load(&rows_from[at + 3 * rows_stride + c..])
				};
				let v = if avg { v.avg(U8x32::load(&out[c..])) } else { v };
				v.store(&mut out[c..]);
				c += 32;
			}
			if c < w {
				let v = if phase_y != 0 {
					v16(&k, rows_from, at, rows_stride, c).pack_u8_16()
				} else {
					U8x16::load(&rows_from[at + 3 * rows_stride + c..])
				};
				let v = if avg { v.avg(U8x16::load(&out[c..])) } else { v };
				v.store(&mut out[c..]);
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Loop filter

/// Per-lane thresholds: lanes 0..8 from `t[0]`, 8..16 from `t[1]`.
#[target_feature(enable = "avx2")]
#[inline]
fn split(t: [&Thresholds; 2], f: fn(&Thresholds) -> u8) -> I16x16 {
	I16x16::from_halves(I16x8::splat(i16::from(f(t[0]))), I16x8::splat(i16::from(f(t[1]))))
}

#[target_feature(enable = "avx2")]
#[inline]
fn sclamp(v: I16x16) -> I16x16 {
	v.clamp(I16x16::splat(-128), I16x16::splat(127))
}

#[target_feature(enable = "avx2")]
#[inline]
fn d(a: I16x16, b: I16x16) -> I16x16 {
	a.sub(b).abs()
}

/// `a <= lim`, as a mask.
#[target_feature(enable = "avx2")]
#[inline]
fn le(a: I16x16, lim: I16x16) -> I16x16 {
	a.gt(lim).not()
}

/// `simd::filter_lines` on 16 lines: lanes 0..8 use `t[0]`, 8..16 `t[1]`.
/// `px` holds `p3..p0 q0..q3` (`taps` 4 or 8) or `p7..p0 q0..q7` (`taps`
/// 16) in its first `2 * n` entries. Returns `false` when no line passed
/// the mask.
#[target_feature(enable = "avx2")]
#[inline]
fn filter_lines(px: &mut [I16x16; 16], n: usize, t: [&Thresholds; 2], taps: u8) -> bool {
	let p = |i: usize| px[n - 1 - i];
	let q = |i: usize| px[n + i];
	let lim = split(t, |t| t.lim);
	let (p0, p1, p2, p3) = (p(0), p(1), p(2), p(3));
	let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
	let mask = le(d(p3, p2), lim)
		.and(le(d(p2, p1), lim))
		.and(le(d(p1, p0), lim))
		.and(le(d(q1, q0), lim))
		.and(le(d(q2, q1), lim))
		.and(le(d(q3, q2), lim))
		.and(le(d(p0, q0).shl(1).add(d(p1, q1).shr(1)), split(t, |t| t.mblim)));
	if !mask.any() {
		return false;
	}
	let one = I16x16::splat(1);
	let zero = I16x16::splat(0);
	let flat = if taps >= 8 {
		mask
			.and(le(d(p1, p0), one))
			.and(le(d(q1, q0), one))
			.and(le(d(p2, p0), one))
			.and(le(d(q2, q0), one))
			.and(le(d(p3, p0), one))
			.and(le(d(q3, q0), one))
	} else {
		zero
	};
	let flat2 = if taps == 16 && flat.any() {
		let mut m = flat;
		for i in 4..8 {
			m = m.and(le(d(p(i), p0), one)).and(le(d(q(i), q0), one));
		}
		m
	} else {
		zero
	};

	// filter4 on p1 p0 q0 q1, signed around 128.
	let c128 = I16x16::splat(128);
	let hev_thr = split(t, |t| t.hev);
	let hev = d(p1, p0).gt(hev_thr).or(d(q1, q0).gt(hev_thr));
	let (ps1, ps0, qs0, qs1) = (p1.sub(c128), p0.sub(c128), q0.sub(c128), q1.sub(c128));
	let base = hev.and(sclamp(ps1.sub(qs1)));
	let filter = sclamp(base.add(qs0.sub(ps0).mul(I16x16::splat(3))));
	let filter1 = sclamp(filter.add(I16x16::splat(4))).shr(3);
	let filter2 = sclamp(filter.add(I16x16::splat(3))).shr(3);
	let f4_q0 = sclamp(qs0.sub(filter1)).add(c128);
	let f4_p0 = sclamp(ps0.add(filter2)).add(c128);
	let f = filter1.add(one).shr(1);
	let f4_q1 = hev.select(q1, sclamp(qs1.sub(f)).add(c128));
	let f4_p1 = hev.select(p1, sclamp(ps1.add(f)).add(c128));

	// The 7-tap flat filter.
	let (f8_p2, f8_p1, f8_p0, f8_q0, f8_q1, f8_q2) = if flat.any() {
		let four = I16x16::splat(4);
		let r3 = |v: I16x16| v.add(four).shr(3);
		let two = |v: I16x16| v.shl(1);
		(
			r3(p3.add(p3).add(p3).add(two(p2)).add(p1).add(p0).add(q0)),
			r3(p3.add(p3).add(p2).add(two(p1)).add(p0).add(q0).add(q1)),
			r3(p3.add(p2).add(p1).add(two(p0)).add(q0).add(q1).add(q2)),
			r3(p2.add(p1).add(p0).add(two(q0)).add(q1).add(q2).add(q3)),
			r3(p1.add(p0).add(q0).add(two(q1)).add(q2).add(q3).add(q3)),
			r3(p0.add(q0).add(q1).add(two(q2)).add(q3).add(q3).add(q3)),
		)
	} else {
		(p2, p1, p0, q0, q1, q2)
	};

	// The 15-tap filter: a running sum over the 16-sample window.
	let mut wide = [zero; 14];
	if flat2.any() {
		let v = *px;
		let mut sum = v[0].mul(I16x16::splat(7)).add(v[1].shl(1));
		for x in &v[2..9] {
			sum = sum.add(*x);
		}
		let eight = I16x16::splat(8);
		wide[0] = sum.add(eight).shr(4);
		for k in 1..14 {
			sum = sum.add(v[(k + 8).min(15)]).sub(v[k.saturating_sub(7)]).add(v[k + 1]).sub(v[k]);
			wide[k] = sum.add(eight).shr(4);
		}
	}

	// Per lane: wide where flat2, else 7-tap where flat, else filter4,
	// and nothing where the mask failed.
	let pick = |f4: I16x16, f8: I16x16, idx: usize, orig: I16x16| {
		let v = flat.select(f8, f4);
		let v = if taps == 16 { flat2.select(wide[idx - 1], v) } else { v };
		mask.select(v, orig)
	};
	let c = n;
	let new_p1 = pick(f4_p1, f8_p1, 6, p1);
	let new_p0 = pick(f4_p0, f8_p0, 7, p0);
	let new_q0 = pick(f4_q0, f8_q0, 8, q0);
	let new_q1 = pick(f4_q1, f8_q1, 9, q1);
	let new_p2 = pick(p2, f8_p2, 5, p2);
	let new_q2 = pick(q2, f8_q2, 10, q2);
	if taps == 16 {
		// Outer samples p6..p3 and q3..q6 change only under flat2.
		let m = mask.and(flat2);
		for (k, w) in wide.iter().enumerate() {
			let i = k + 1;
			if !(c - 3..c + 3).contains(&i) {
				px[i] = m.select(*w, px[i]);
			}
		}
	}
	px[c - 3] = new_p2;
	px[c - 2] = new_p1;
	px[c - 1] = new_p0;
	px[c] = new_q0;
	px[c + 1] = new_q1;
	px[c + 2] = new_q2;
	true
}

/// Filter reach on each side of an edge.
#[inline(always)]
fn reach(taps: u8) -> usize {
	if taps == 16 { 8 } else { 4 }
}

avx2_kernel! {
	/// Two horizontal edge segments side by side: 16 columns at (x, y),
	/// columns `x..x + 8` with `t0` and `x + 8..x + 16` with `t1`. Same as
	/// `simd::horizontal` at `x` and then at `x + 8` (they touch disjoint
	/// columns).
	pub fn horizontal_dual(plane: &mut Plane, x: usize, y: usize, t0: &Thresholds, t1: &Thresholds, taps: u8) {
		let n = reach(taps);
		let stride = plane.stride;
		let base = (y - n) * stride + x;
		let data = &mut plane.data[base..base + (2 * n - 1) * stride + 16];
		let mut px = [I16x16::splat(0); 16];
		for (i, v) in px[..2 * n].iter_mut().enumerate() {
			*v = I16x16::load_u8(&data[i * stride..]);
		}
		if !filter_lines(&mut px, n, [t0, t1], taps) {
			return;
		}
		// The outermost sample on each side never changes.
		for (i, v) in px[..2 * n - 1].iter().enumerate().skip(1) {
			v.pack_u8_16().store(&mut data[i * stride..]);
		}
	}
}

avx2_kernel! {
	/// Two vertical edge segments one above the other: 16 rows at (x, y),
	/// rows `y..y + 8` with `t0` and `y + 8..y + 16` with `t1`. Same as
	/// `simd::vertical` at `y` and then at `y + 8` (they touch disjoint
	/// rows). Row `r` and row `r + 8` share a vector (one per 128-bit
	/// half), so one in-lane transpose turns both 8x8 blocks into lines.
	pub fn vertical_dual(plane: &mut Plane, x: usize, y: usize, t0: &Thresholds, t1: &Thresholds, taps: u8) {
		let n = reach(taps);
		let stride = plane.stride;
		let base = y * stride + x - n;
		let data = &mut plane.data[base..base + 15 * stride + 2 * n];
		let mut px = [I16x16::splat(0); 16];
		if n == 4 {
			let mut rows = [I16x16::splat(0); 8];
			for (r, v) in rows.iter_mut().enumerate() {
				let a = U8x16::load8(&data[r * stride..]);
				let b = U8x16::load8(&data[(r + 8) * stride..]);
				*v = I16x16::from_halves(a.widen_lo(), b.widen_lo());
			}
			px[..8].copy_from_slice(&transpose8x8x2(rows));
		} else {
			let mut lo = [I16x16::splat(0); 8];
			let mut hi = [I16x16::splat(0); 8];
			for r in 0..8 {
				let a = U8x16::load(&data[r * stride..]);
				let b = U8x16::load(&data[(r + 8) * stride..]);
				lo[r] = I16x16::from_halves(a.widen_lo(), b.widen_lo());
				hi[r] = I16x16::from_halves(a.widen_hi(), b.widen_hi());
			}
			px[..8].copy_from_slice(&transpose8x8x2(lo));
			px[8..].copy_from_slice(&transpose8x8x2(hi));
		}
		if !filter_lines(&mut px, n, [t0, t1], taps) {
			return;
		}
		if n == 4 {
			let rows = transpose8x8x2(std::array::from_fn(|i| px[i]));
			for (r, v) in rows.iter().enumerate() {
				let (a, b) = (v.lo(), v.hi());
				a.pack_u8(a).store8(&mut data[r * stride..]);
				b.pack_u8(b).store8(&mut data[(r + 8) * stride..]);
			}
		} else {
			let lo = transpose8x8x2(std::array::from_fn(|i| px[i]));
			let hi = transpose8x8x2(std::array::from_fn(|i| px[8 + i]));
			for r in 0..8 {
				lo[r].lo().pack_u8(hi[r].lo()).store(&mut data[r * stride..]);
				lo[r].hi().pack_u8(hi[r].hi()).store(&mut data[(r + 8) * stride..]);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::super::inter::predict_scalar;
	use super::super::loopfilter::{horizontal_scalar, thresholds, vertical_scalar};
	use super::*;

	struct Rng(u64);
	impl Rng {
		fn next(&mut self) -> u32 {
			self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			(self.0 >> 33) as u32
		}
		fn range(&mut self, lo: i32, hi: i32) -> i32 {
			lo + (self.next() % (hi - lo + 1) as u32) as i32
		}
	}

	fn token() -> Option<crate::simd::Avx2> {
		let t = crate::simd::avx2();
		if t.is_none() {
			eprintln!("no AVX2 on this machine (or RMP_SIMD caps it): 256-bit VP9 tests skipped");
		}
		t
	}

	fn plane(w: usize, h: usize, f: impl FnMut(usize, usize) -> u8) -> Plane {
		let mut f = f;
		let data: Vec<u8> = (0..w * h).map(|i| f(i % w, i / w)).collect();
		Plane { data: data.into(), stride: w, width: w, height: h, aligned_w: w, aligned_h: h }
	}

	/// Flat 8x8 blocks with noise of a random small amplitude.
	fn blocky(rng: &mut Rng, w: usize, h: usize) -> Plane {
		let levels: Vec<i32> = (0..(w / 8 + 1) * (h / 8 + 1)).map(|_| rng.range(0, 255)).collect();
		let step = rng.range(0, 6);
		let amp = rng.range(0, 2);
		let mut noise = Rng(u64::from(rng.next()));
		plane(w, h, |x, y| {
			let base = levels[(y / 8) * (w / 8 + 1) + x / 8] % (step * 8 + 1) + 100;
			(base + noise.range(-amp, amp)).clamp(0, 255) as u8
		})
	}

	#[test]
	fn dual_loop_filters_match_two_scalar_edges() {
		let Some(tok) = token() else { return };
		let mut rng = Rng(17);
		let mut changed = [[0usize; 3]; 2];
		let mut wide = 0;
		for round in 0..8000 {
			let taps = [4u8, 8, 16][round % 3];
			let vertical = (round / 3) % 2 == 0;
			let sharp = rng.range(0, 7) as u8;
			let tt = thresholds(sharp);
			let (t0, t1) = (tt[rng.range(0, 63) as usize], tt[rng.range(0, 63) as usize]);
			// Sometimes the same level on both halves, sometimes one off.
			let t1 = if round % 5 == 0 { t0 } else { t1 };
			let mut a = blocky(&mut rng, 64, 64);
			let orig = a.data.clone();
			let mut b = a.clone();
			let (x, y) = (16 + 8 * rng.range(0, 3) as usize, 16 + 8 * rng.range(0, 3) as usize);
			if vertical {
				vertical_scalar(&mut a, x, y, &t0, taps, 0);
				vertical_scalar(&mut a, x, y + 8, &t1, taps, 0);
				vertical_dual(tok, &mut b, x, y, &t0, &t1, taps);
			} else {
				horizontal_scalar(&mut a, x, y, &t0, taps, 0);
				horizontal_scalar(&mut a, x + 8, y, &t1, taps, 0);
				horizontal_dual(tok, &mut b, x, y, &t0, &t1, taps);
			}
			assert_eq!(a.data, b.data, "taps {taps} vertical {vertical} {t0:?} {t1:?}");
			if a.data != orig {
				changed[usize::from(vertical)][round % 3] += 1;
			}
			if taps == 16 && a.data[(y + 2) * 64 + x - 6] != orig[(y + 2) * 64 + x - 6] {
				wide += 1;
			}
		}
		assert!(changed.iter().flatten().all(|&n| n > 200), "{changed:?}");
		assert!(wide > 0, "the 15-tap path never ran");
	}

	#[test]
	fn wide_dual_filter_smooths_p3() {
		let Some(tok) = token() else { return };
		let t = thresholds(0)[40];
		for l in [50, 120, 200] {
			for vertical in [false, true] {
				let mut a = if vertical {
					plane(48, 48, |x, _| (l + if x >= 24 { 3 } else { 0 }) as u8)
				} else {
					plane(48, 48, |_, y| (l + if y >= 24 { 3 } else { 0 }) as u8)
				};
				let mut b = a.clone();
				if vertical {
					vertical_scalar(&mut a, 24, 8, &t, 16, 0);
					vertical_scalar(&mut a, 24, 16, &t, 16, 0);
					vertical_dual(tok, &mut b, 24, 8, &t, &t, 16);
				} else {
					horizontal_scalar(&mut a, 8, 24, &t, 16, 0);
					horizontal_scalar(&mut a, 16, 24, &t, 16, 0);
					horizontal_dual(tok, &mut b, 8, 24, &t, &t, 16);
				}
				assert_eq!(a.data, b.data);
				// p3: column 20 of row 20 for either direction.
				let p3 = 20 * 48 + 20;
				assert_eq!(b.data[p3], l as u8 + 1, "the 15-tap filter should have smoothed p3");
			}
		}
	}

	#[test]
	fn inter_prediction_matches_scalar() {
		let Some(tok) = token() else { return };
		let mut rng = Rng(19);
		let (pw, ph) = (160, 120);
		let src_px: Vec<u8> = (0..pw * ph).map(|_| rng.next() as u8).collect();
		let src = RefPlane { data: &src_px, stride: pw, width: pw, height: ph };
		let sizes = [(16, 8), (16, 16), (16, 32), (32, 16), (32, 32), (32, 64), (64, 32), (64, 64)];
		let mut s1 = Scratch::default();
		let mut s2 = Scratch::default();
		for round in 0..4000 {
			let (w, h) = sizes[round % sizes.len()];
			let filter = rng.range(0, 3) as u8;
			let avg = rng.next().is_multiple_of(2);
			let (x, y) = (8 * rng.range(0, 12) as usize, 8 * rng.range(0, 7) as usize);
			let (x, y) = (x.min(pw - w), y.min(ph - h));
			let mv_row = rng.range(-90 * 16, 90 * 16);
			let mv_col = rng.range(-90 * 16, 90 * 16);
			let (mv_row, mv_col) = match round % 9 {
				0 => (mv_row & !15, mv_col),
				1 => (mv_row, mv_col & !15),
				2 => (mv_row & !15, mv_col & !15),
				// Small vectors: the block is inside the picture, and close
				// to the right edge (the extra column the loads need).
				3 | 4 => (rng.range(-40, 40), rng.range(-40, 40)),
				_ => (mv_row, mv_col),
			};
			let init: Vec<u8> = (0..pw * ph).map(|_| rng.next() as u8).collect();
			let mut a = init.clone();
			let mut b = init;
			predict_scalar(&mut s1, &src, &mut a, pw, x, y, w, h, mv_row, mv_col, filter, avg, 255);
			predict(tok, &mut s2, &src, &mut b, pw, x, y, w, h, mv_row, mv_col, filter, avg);
			assert_eq!(a, b, "{w}x{h} at ({x},{y}) mv ({mv_row},{mv_col}) filter {filter} avg {avg}");
		}
	}
}
