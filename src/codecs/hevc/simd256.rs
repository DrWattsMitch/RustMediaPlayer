//! 256-bit AVX2 kernels for HEVC: fractional-sample interpolation and the
//! default-weighted prediction stores for blocks 16, 32, 48 or 64 wide (16
//! samples per vector), and luma deblocking of 16 lines (four 4-line
//! segments) per call (FFmpeg `x86/hevc_mc.asm` and `hevc_deblock.asm` at
//! `ymm` width).
//!
//! The arithmetic repeats the 128-bit kernels of `simd.rs` lane for lane,
//! so each is bit-exact with the scalar code of `mc.rs` / `filter.rs`;
//! the tests below compare them. Entry points are [`crate::avx2_kernel!`]
//! functions, so they run only on CPUs with AVX2 (see `crate::simd::avx2`).

use super::picture::{Pixel, PxMut, PxRef};
use crate::avx2_kernel;
use crate::simd::I16x8;
use crate::simd::avx2::{I16x16, I32x8, transpose8x8x2};

/// Loads `s[..16]` widened to `i16` (`vpmovzxbw` for 8-bit samples).
#[target_feature(enable = "avx2")]
#[inline]
fn load16<P: Pixel>(s: &[P]) -> I16x16 {
	match P::view(s) {
		PxRef::U8(b) => I16x16::load_u8(b),
		PxRef::U16(w) => I16x16::load_u16(w),
	}
}

/// Stores 16 lanes (within the bit depth) into `d[..16]`.
#[target_feature(enable = "avx2")]
#[inline]
fn store16<P: Pixel>(v: I16x16, d: &mut [P]) {
	match P::view_mut(d) {
		PxMut::U8(b) => v.pack_u8_16().store(b),
		PxMut::U16(w) => v.store_u16(w),
	}
}

/// Coefficient pairs `(f[2p], f[2p + 1])` across a vector.
#[target_feature(enable = "avx2")]
#[inline]
fn pairs<const T: usize>(f: &[i32; T]) -> [I16x16; 4] {
	let mut out = [I16x16::splat(0); 4];
	for p in 0..T / 2 {
		let (a, b) = (f[2 * p] as i16, f[2 * p + 1] as i16);
		let h = I16x8::from_array([a, b, a, b, a, b, a, b]);
		out[p] = I16x16::from_halves(h, h);
	}
	out
}

/// 16 outputs of a `T`-tap filter over `T` input vectors (`simd::taps8`).
#[target_feature(enable = "avx2")]
#[inline]
fn taps16<const T: usize>(v: &[I16x16; 8], c: &[I16x16; 4], shift: u32, wrap: bool) -> I16x16 {
	let mut lo = I32x8::splat(0);
	let mut hi = I32x8::splat(0);
	for p in 0..T / 2 {
		lo = lo.add(v[2 * p].zip_lo(v[2 * p + 1]).madd(c[p]));
		hi = hi.add(v[2 * p].zip_hi(v[2 * p + 1]).madd(c[p]));
	}
	let (mut lo, mut hi) = (lo.shr(shift), hi.shr(shift));
	if wrap {
		// The scalar `as i16` wrap, so the saturating pack is exact.
		lo = lo.shl(16).shr(16);
		hi = hi.shl(16).shr(16);
	}
	lo.pack_i16(hi)
}

/// 16 outputs of a `T`-tap filter of 8-bit samples, in 16 bits: every
/// partial sum lies between the sums of the negative and the positive
/// taps (`255 * 88` at most for luma, -4080 at least), so nothing wraps
/// and the result equals `taps16` with shift 0. `c[t]` holds tap `t`.
#[target_feature(enable = "avx2")]
#[inline]
fn taps16_8bit<const T: usize>(v: &[I16x16; 8], c: &[I16x16; 8]) -> I16x16 {
	let mut acc = v[0].mul(c[0]);
	for t in 1..T {
		acc = acc.add(v[t].mul(c[t]));
	}
	acc
}

/// Each tap across a vector.
#[target_feature(enable = "avx2")]
#[inline]
fn singles<const T: usize>(f: &[i32; T]) -> [I16x16; 8] {
	let mut out = [I16x16::splat(0); 8];
	for t in 0..T {
		out[t] = I16x16::splat(f[t] as i16);
	}
	out
}

/// Horizontal filter of one row of 8-bit samples (`h_row` with shift 0).
#[target_feature(enable = "avx2")]
#[inline]
fn h_row_8bit<const T: usize, P: Pixel>(src: &[P], c: &[I16x16; 8], out: &mut [i16]) {
	let w = out.len();
	let src = &src[..w + T - 1];
	for x in (0..w).step_by(16) {
		let win = &src[x..x + 15 + T];
		let mut v = [I16x16::splat(0); 8];
		for (t, v) in v.iter_mut().enumerate().take(T) {
			*v = load16(&win[t..]);
		}
		taps16_8bit::<T>(&v, c).store(&mut out[x..]);
	}
}

/// Horizontal filter of one row: `src` holds `out.len() + T - 1` samples;
/// `out.len()` is a multiple of 16.
#[target_feature(enable = "avx2")]
#[inline]
fn h_row<const T: usize, P: Pixel>(src: &[P], c: &[I16x16; 4], shift: u32, out: &mut [i16]) {
	let w = out.len();
	let src = &src[..w + T - 1];
	for x in (0..w).step_by(16) {
		let win = &src[x..x + 15 + T];
		let mut v = [I16x16::splat(0); 8];
		for (t, v) in v.iter_mut().enumerate().take(T) {
			*v = load16(&win[t..]);
		}
		taps16::<T>(&v, c, shift, false).store(&mut out[x..]);
	}
}

/// `simd::interp` for a block whose width is a multiple of 16.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
#[inline]
fn interp<const T: usize, P: Pixel>(
	data: &[P],
	stride: usize,
	base: usize,
	fh: &[i32; T],
	fv: &[i32; T],
	frac_x: bool,
	frac_y: bool,
	w: usize,
	h: usize,
	bit_depth: u32,
	out: &mut [i16],
	tmp: &mut [i16],
) {
	let half = T / 2 - 1;
	let shift1 = bit_depth - 8;
	let out = &mut out[..w * h];
	if !frac_x && !frac_y {
		let shift3 = 14 - bit_depth;
		for (r, o) in out.chunks_exact_mut(w).enumerate() {
			let row = &data[base + r * stride..base + r * stride + w];
			for x in (0..w).step_by(16) {
				load16(&row[x..]).shl(shift3).store(&mut o[x..]);
			}
		}
		return;
	}
	let ch = pairs(fh);
	let cv = pairs(fv);
	if bit_depth == 8 {
		let (sh, sv) = (singles(fh), singles(fv));
		if !frac_y {
			for (r, o) in out.chunks_exact_mut(w).enumerate() {
				let at = base + r * stride - half;
				h_row_8bit::<T, P>(&data[at..], &sh, o);
			}
			return;
		}
		if !frac_x {
			for (r, o) in out.chunks_exact_mut(w).enumerate() {
				let at = base + r * stride - half * stride;
				let win = &data[at..at + (T - 1) * stride + w];
				for x in (0..w).step_by(16) {
					let mut v = [I16x16::splat(0); 8];
					for (t, v) in v.iter_mut().enumerate().take(T) {
						*v = load16(&win[t * stride + x..]);
					}
					taps16_8bit::<T>(&v, &sv).store(&mut o[x..]);
				}
			}
			return;
		}
		let rows = h + T - 1;
		for (r, t) in tmp[..rows * w].chunks_exact_mut(w).enumerate() {
			let at = base + r * stride - half * stride - half;
			h_row_8bit::<T, P>(&data[at..], &sh, t);
		}
		vertical_tmp::<T>(&tmp[..rows * w], w, &cv, out);
		return;
	}
	if !frac_y {
		for (r, o) in out.chunks_exact_mut(w).enumerate() {
			let at = base + r * stride - half;
			h_row::<T, P>(&data[at..], &ch, shift1, o);
		}
		return;
	}
	if !frac_x {
		for (r, o) in out.chunks_exact_mut(w).enumerate() {
			let at = base + r * stride - half * stride;
			let win = &data[at..at + (T - 1) * stride + w];
			for x in (0..w).step_by(16) {
				let mut v = [I16x16::splat(0); 8];
				for (t, v) in v.iter_mut().enumerate().take(T) {
					*v = load16(&win[t * stride + x..]);
				}
				taps16::<T>(&v, &cv, shift1, false).store(&mut o[x..]);
			}
		}
		return;
	}
	let rows = h + T - 1;
	for (r, t) in tmp[..rows * w].chunks_exact_mut(w).enumerate() {
		let at = base + r * stride - half * stride - half;
		h_row::<T, P>(&data[at..], &ch, shift1, t);
	}
	vertical_tmp::<T>(&tmp[..rows * w], w, &cv, out);
}

/// The vertical pass over the horizontally filtered rows in `tmp`.
#[target_feature(enable = "avx2")]
#[inline]
fn vertical_tmp<const T: usize>(tmp: &[i16], w: usize, cv: &[I16x16; 4], out: &mut [i16]) {
	for (r, o) in out.chunks_exact_mut(w).enumerate() {
		let win = &tmp[r * w..(r + T) * w];
		for x in (0..w).step_by(16) {
			let mut v = [I16x16::splat(0); 8];
			for (t, v) in v.iter_mut().enumerate().take(T) {
				*v = I16x16::load(&win[t * w + x..]);
			}
			taps16::<T>(&v, cv, 6, true).store(&mut o[x..]);
		}
	}
}

avx2_kernel! {
	/// 8-tap luma interpolation, `w` a multiple of 16 (as
	/// `simd::interp_luma`).
	#[allow(clippy::too_many_arguments)]
	pub fn interp_luma<P: Pixel>(data: &[P], stride: usize, base: usize, fh: &[i32; 8], fv: &[i32; 8], frac_x: bool, frac_y: bool, w: usize, h: usize, bit_depth: u32, out: &mut [i16], tmp: &mut [i16]) {
		interp::<8, P>(data, stride, base, fh, fv, frac_x, frac_y, w, h, bit_depth, out, tmp)
	}
}

avx2_kernel! {
	/// 4-tap chroma interpolation, `w` a multiple of 16.
	#[allow(clippy::too_many_arguments)]
	pub fn interp_chroma<P: Pixel>(data: &[P], stride: usize, base: usize, fh: &[i32; 4], fv: &[i32; 4], frac_x: bool, frac_y: bool, w: usize, h: usize, bit_depth: u32, out: &mut [i16], tmp: &mut [i16]) {
		interp::<4, P>(data, stride, base, fh, fv, frac_x, frac_y, w, h, bit_depth, out, tmp)
	}
}

avx2_kernel! {
	/// Default-weighted uni-prediction store, `w` a multiple of 16 (as
	/// `simd::put_uni`, and exact for the same reason).
	pub fn put_uni<P: Pixel>(dst: &mut [P], stride: usize, at: usize, src: &[i16], w: usize, h: usize, bit_depth: u32) {
		let shift = 14 - bit_depth;
		let round = I16x16::splat(if shift > 0 { 1 << (shift - 1) } else { 0 });
		let (zero, max) = (I16x16::splat(0), I16x16::splat(((1i32 << bit_depth) - 1) as i16));
		for r in 0..h {
			let row = &mut dst[at + r * stride..at + r * stride + w];
			let s = &src[r * w..r * w + w];
			for x in (0..w).step_by(16) {
				let v = I16x16::load(&s[x..]).saturating_add(round).shr(shift).clamp(zero, max);
				store16(v, &mut row[x..]);
			}
		}
	}
}

avx2_kernel! {
	/// Default-weighted bi-prediction store, `w` a multiple of 16 (as
	/// `simd::put_bi`).
	#[allow(clippy::too_many_arguments)]
	pub fn put_bi<P: Pixel>(dst: &mut [P], stride: usize, at: usize, a: &[i16], b: &[i16], w: usize, h: usize, bit_depth: u32) {
		let shift = 15 - bit_depth;
		let round = I16x16::splat(1 << (shift - 1));
		let (zero, max) = (I16x16::splat(0), I16x16::splat(((1i32 << bit_depth) - 1) as i16));
		for r in 0..h {
			let row = &mut dst[at + r * stride..at + r * stride + w];
			let (ra, rb) = (&a[r * w..r * w + w], &b[r * w..r * w + w]);
			for x in (0..w).step_by(16) {
				let v = I16x16::load(&ra[x..]).saturating_add(I16x16::load(&rb[x..])).saturating_add(round);
				store16(v.shr(shift).clamp(zero, max), &mut row[x..]);
			}
		}
	}
}

/// Luma deblocking of 16 lines across an edge (four 4-line segments):
/// `simd::luma_lines` on 16 lanes, segment `j` being lanes `4j..4j + 4`.
/// Valid for bit depths up to 10.
#[target_feature(enable = "avx2")]
#[inline]
fn luma_lines(
	v: &mut [I16x16; 8],
	beta: [i32; 4],
	tc: [i32; 4],
	no_p: [bool; 4],
	no_q: [bool; 4],
	max: i32,
) {
	let [p3, p2, p1, p0, q0, q1, q2, q3] = *v;
	let two = I16x16::splat(2);
	let dpv = p2.sub(p1.mul(two)).add(p0).abs().to_array();
	let dqv = q2.sub(q1.mul(two)).add(q0).abs().to_array();
	let sv = p3.sub(p0).abs().add(q3.sub(q0).abs()).to_array();
	let pqv = p0.sub(q0).abs().to_array();
	// Per-segment decisions, as lane masks.
	let mut strong = [0i16; 16];
	let mut weak = [0i16; 16];
	let mut ndp = [0i16; 16];
	let mut ndq = [0i16; 16];
	let mut tcl = [0i16; 16];
	for j in 0..4 {
		let (l0, l3) = (4 * j, 4 * j + 3);
		let (b, t) = (beta[j], tc[j]);
		if t == 0 {
			continue;
		}
		let (dp0, dq0, dp3, dq3) =
			(i32::from(dpv[l0]), i32::from(dqv[l0]), i32::from(dpv[l3]), i32::from(dqv[l3]));
		let (d0, d3) = (dp0 + dq0, dp3 + dq3);
		if d0 + d3 >= b {
			continue;
		}
		let tc25 = (t * 5 + 1) >> 1;
		let strong_line = |l: usize, d: i32| {
			i32::from(sv[l]) < (b >> 3) && i32::from(pqv[l]) < tc25 && (d << 1) < (b >> 2)
		};
		let is_strong = strong_line(l0, d0) && strong_line(l3, d3);
		let side = (b + (b >> 1)) >> 3;
		for l in l0..=l3 {
			tcl[l] = t as i16;
			if is_strong {
				strong[l] = -1;
			} else {
				weak[l] = -1;
				ndp[l] = if dp0 + dp3 < side { -1 } else { 0 };
				ndq[l] = if dq0 + dq3 < side { -1 } else { 0 };
			}
		}
	}
	let strong = I16x16::from_array(strong);
	let weak = I16x16::from_array(weak);
	if !strong.or(weak).any() {
		return;
	}
	let lanes =
		|m: [bool; 4]| I16x16::from_array(std::array::from_fn(|l| if m[l / 4] { -1 } else { 0 }));
	let (keep_p, keep_q) = (lanes(no_p), lanes(no_q));
	let tc = I16x16::from_array(tcl);
	let (zero, maxv) = (I16x16::splat(0), I16x16::splat(max as i16));
	let c = |x: i16| I16x16::splat(x);
	// Strong filter.
	let tc2 = tc.add(tc);
	let sp0 =
		p2.add(p1.add(p0).add(q0).mul(two)).add(q1).add(c(4)).shr(3).clamp(p0.sub(tc2), p0.add(tc2));
	let sp1 = p2.add(p1).add(p0).add(q0).add(c(2)).shr(2).clamp(p1.sub(tc2), p1.add(tc2));
	let sp2 = p3
		.mul(two)
		.add(p2.mul(c(3)))
		.add(p1)
		.add(p0)
		.add(q0)
		.add(c(4))
		.shr(3)
		.clamp(p2.sub(tc2), p2.add(tc2));
	let sq0 =
		p1.add(p0.add(q0).add(q1).mul(two)).add(q2).add(c(4)).shr(3).clamp(q0.sub(tc2), q0.add(tc2));
	let sq1 = p0.add(q0).add(q1).add(q2).add(c(2)).shr(2).clamp(q1.sub(tc2), q1.add(tc2));
	let sq2 = p0
		.add(q0)
		.add(q1)
		.add(q2.mul(c(3)))
		.add(q3.mul(two))
		.add(c(4))
		.shr(3)
		.clamp(q2.sub(tc2), q2.add(tc2));
	// Weak filter.
	let delta = q0.sub(p0).mul(c(9)).sub(q1.sub(p1).mul(c(3))).add(c(8)).shr(4);
	let weak = weak.and(delta.abs().lt(tc.mul(c(10))));
	let delta = delta.clamp(zero.sub(tc), tc);
	let tc_2 = tc.shr(1);
	let wp0 = p0.add(delta).clamp(zero, maxv);
	let wq0 = q0.sub(delta).clamp(zero, maxv);
	let dp = p2.add(p0).add(c(1)).shr(1).sub(p1).add(delta).shr(1).clamp(zero.sub(tc_2), tc_2);
	let dq = q2.add(q0).add(c(1)).shr(1).sub(q1).sub(delta).shr(1).clamp(zero.sub(tc_2), tc_2);
	let wp1 = p1.add(dp).clamp(zero, maxv);
	let wq1 = q1.add(dq).clamp(zero, maxv);
	let pick = |orig: I16x16, s: I16x16, w: Option<(I16x16, I16x16)>, keep: I16x16| -> I16x16 {
		let mut r = strong.select(s, orig);
		if let Some((wv, wm)) = w {
			r = wm.select(wv, r);
		}
		keep.select(orig, r)
	};
	v[1] = pick(p2, sp2, None, keep_p);
	v[2] = pick(p1, sp1, Some((wp1, weak.and(I16x16::from_array(ndp)))), keep_p);
	v[3] = pick(p0, sp0, Some((wp0, weak)), keep_p);
	v[4] = pick(q0, sq0, Some((wq0, weak)), keep_q);
	v[5] = pick(q1, sq1, Some((wq1, weak.and(I16x16::from_array(ndq)))), keep_q);
	v[6] = pick(q2, sq2, None, keep_q);
}

avx2_kernel! {
	/// Luma deblocking of a horizontal edge: 16 columns starting at `at`
	/// (the first q0 sample; segment `j` is columns `4j..4j + 4`), rows
	/// above are p. The same as two `simd::deblock_luma_h` calls 8 columns
	/// apart, whose samples are disjoint.
	#[allow(clippy::too_many_arguments)]
	pub fn deblock_luma_h<P: Pixel>(data: &mut [P], stride: usize, at: usize, beta: [i32; 4], tc: [i32; 4], no_p: [bool; 4], no_q: [bool; 4], max: i32) {
		let top = at - 4 * stride;
		let win = &mut data[top..top + 7 * stride + 16];
		let mut v = [I16x16::splat(0); 8];
		for (r, v) in v.iter_mut().enumerate() {
			*v = load16(&win[r * stride..]);
		}
		luma_lines(&mut v, beta, tc, no_p, no_q, max);
		for (r, v) in v.iter().enumerate().take(7).skip(1) {
			store16(*v, &mut win[r * stride..]);
		}
	}
}

avx2_kernel! {
	/// Luma deblocking of a vertical edge: 16 rows starting at `at` (the
	/// first q0 sample; segment `j` is rows `4j..4j + 4`), columns to the
	/// left are p. Rows `r` and `r + 8` share a vector, one per 128-bit
	/// half, so one in-lane transpose serves both 8x8 blocks.
	#[allow(clippy::too_many_arguments)]
	pub fn deblock_luma_v<P: Pixel>(data: &mut [P], stride: usize, at: usize, beta: [i32; 4], tc: [i32; 4], no_p: [bool; 4], no_q: [bool; 4], max: i32) {
		let left = at - 4;
		let win = &mut data[left..left + 15 * stride + 8];
		let mut rows = [I16x16::splat(0); 8];
		for (r, v) in rows.iter_mut().enumerate() {
			*v = I16x16::from_halves(
				P::load8(&win[r * stride..]),
				P::load8(&win[(r + 8) * stride..]),
			);
		}
		let mut v = transpose8x8x2(rows);
		luma_lines(&mut v, beta, tc, no_p, no_q, max);
		for (r, row) in transpose8x8x2(v).iter().enumerate() {
			P::store8(row.lo(), &mut win[r * stride..]);
			P::store8(row.hi(), &mut win[(r + 8) * stride..]);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::super::{filter, mc};
	use super::*;

	struct Rng(u64);
	impl Rng {
		fn next(&mut self) -> u32 {
			self.0 ^= self.0 << 13;
			self.0 ^= self.0 >> 7;
			self.0 ^= self.0 << 17;
			(self.0 >> 16) as u32
		}
	}

	fn token() -> Option<crate::simd::Avx2> {
		let t = crate::simd::avx2();
		if t.is_none() {
			eprintln!("no AVX2 on this machine (or RMP_SIMD caps it): 256-bit HEVC tests skipped");
		}
		t
	}

	/// The 256-bit interpolation (through the `mc` dispatcher, at widths it
	/// takes) against the scalar kernel, every fraction, bit depth and a
	/// spread of positions including far outside the picture.
	#[test]
	fn interpolation_matches_scalar() {
		let Some(_) = token() else { return };
		let mut rng = Rng(0x5EED_1234_ABCD);
		for bit_depth in [8, 10, 12] {
			let max = (1u32 << bit_depth) - 1;
			for extreme in [false, true] {
				let mut p = super::super::picture::Plane::new(96, 64, 80, 0);
				for y in 0..64 {
					for x in 0..96 {
						let i = p.idx(x, y);
						let v = if extreme {
							if rng.next() & 1 == 0 { 0 } else { max as u16 }
						} else {
							(rng.next() % (max + 1)) as u16
						};
						p.set(i, v);
					}
				}
				p.extend_edges();
				for chroma in [false, true] {
					let fracs = if chroma { 8 } else { 4 };
					for fx in 0..fracs {
						for fy in 0..fracs {
							for w in [16, 32, 48, 64] {
								let h = [4, 8, 16, 32, 64][rng.next() as usize % 5];
								let x = (rng.next() % 240) as isize - 100;
								let y = (rng.next() % 200) as isize - 100;
								let mut a = vec![0i16; w * h];
								let mut b = vec![0i16; w * h];
								let mut tmp = vec![0i16; mc::TMP_LEN];
								mc::interpolate(&p, x, y, fx, fy, w, h, chroma, bit_depth, &mut a, &mut tmp);
								mc::interpolate_scalar(&p, x, y, fx, fy, w, h, chroma, bit_depth, &mut b, &mut tmp);
								assert_eq!(a, b, "bd {bit_depth} chroma {chroma} f {fx},{fy} {w}x{h} at {x},{y}");
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn prediction_stores_match_scalar() {
		let Some(tok) = token() else { return };
		let mut rng = Rng(0x0BAD_CAFE);
		for bit_depth in [8u32, 10, 12] {
			for w in [16, 32, 48, 64] {
				for h in [4, 16, 64] {
					// Extreme intermediates included: the stores saturate.
					let make = |rng: &mut Rng| -> Vec<i16> {
						(0..w * h)
							.map(|_| match rng.next() % 8 {
								0 => i16::MIN,
								1 => i16::MAX,
								_ => (rng.next() % 65536) as u16 as i16 / 2,
							})
							.collect()
					};
					let (a, b) = (make(&mut rng), make(&mut rng));
					let mut p1 = super::super::picture::Plane::new(64, 64, 8, 0);
					let mut p2 = p1.clone();
					let at = p1.idx(0, 0);
					let s = p1.stride;
					put_uni(tok, p1.px_mut::<u16>(), s, at, &a, w, h, bit_depth);
					mc::put_uni_scalar(&mut p2, at, &a, w, h, bit_depth, None);
					assert_eq!(p1.data, p2.data, "uni bd {bit_depth} {w}x{h}");
					put_bi(tok, p1.px_mut::<u16>(), s, at, &a, &b, w, h, bit_depth);
					mc::put_bi_scalar(&mut p2, at, &a, &b, w, h, bit_depth, None);
					assert_eq!(p1.data, p2.data, "bi bd {bit_depth} {w}x{h}");
				}
			}
		}
	}

	/// 16 lines of deblocking against four 4-line scalar edges, with
	/// random per-segment beta/tc/no-filter flags on blocky content (and
	/// checks that strong, weak and no filtering all happened).
	#[test]
	fn deblocking_matches_scalar() {
		let Some(tok) = token() else { return };
		let mut rng = Rng(0x0DEB_10C4);
		let mut changed = [0usize; 2];
		for bit_depth in [8u32, 10] {
			let max = (1i32 << bit_depth) - 1;
			for round in 0..3000 {
				let vertical = round % 2 == 0;
				let (w, h, s) = (40usize, 40usize, 48usize);
				let base = (rng.next() % (max as u32 + 1)) as i32;
				let step = ((rng.next() % 40) as i32) << (bit_depth - 8);
				let noise = 1 + (rng.next() % 4) as i32;
				let mut px = vec![0u16; s * h];
				for y in 0..h {
					for x in 0..w {
						let side = if vertical { x >= 16 } else { y >= 16 };
						let v = base + if side { step } else { 0 } + (rng.next() % noise as u32) as i32;
						px[y * s + x] = v.clamp(0, max) as u16;
					}
				}
				let beta: [i32; 4] = std::array::from_fn(|_| ((rng.next() % 65) as i32) << (bit_depth - 8));
				let tc: [i32; 4] = std::array::from_fn(|_| {
					if rng.next().is_multiple_of(6) {
						0
					} else {
						((rng.next() % 25) as i32) << (bit_depth - 8)
					}
				});
				let no_p: [bool; 4] = std::array::from_fn(|_| rng.next().is_multiple_of(7));
				let no_q: [bool; 4] = std::array::from_fn(|_| rng.next().is_multiple_of(7));
				let mut a = px.clone();
				let mut b = px.clone();
				let at = 8 * s + 16;
				let at = if vertical { at } else { 16 * s + 8 };
				let (xstr, ystr) = if vertical { (1, s) } else { (s, 1) };
				for j in 0..4 {
					let seg = at + 4 * j * ystr;
					filter::luma_edge_probe(&mut a, seg, xstr, ystr, beta[j], tc[j], no_p[j], no_q[j], max);
				}
				if vertical {
					deblock_luma_v(tok, &mut b, s, at, beta, tc, no_p, no_q, max);
				} else {
					deblock_luma_h(tok, &mut b, s, at, beta, tc, no_p, no_q, max);
				}
				assert_eq!(a, b, "bd {bit_depth} vertical {vertical} beta {beta:?} tc {tc:?}");
				if a != px {
					changed[usize::from(vertical)] += 1;
				}
			}
		}
		assert!(changed.iter().all(|&n| n > 500), "{changed:?}");
	}
}
