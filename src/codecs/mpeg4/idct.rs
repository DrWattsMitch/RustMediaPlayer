//! Inverse DCTs used by MPEG-4 Part 2 decoding.
//!
//! FFmpeg picks the IDCT per stream: Xvid's own integer IDCT for streams
//! Xvid wrote (it recognises them by their user data), the "simple" IDCT
//! for everything else. Encoders compute their reconstruction with the
//! IDCT they ship, so using the same one avoids drift; matching FFmpeg's
//! choice makes output identical to it.
//!
//! * [`Idct::Simple`] reuses the MPEG-2 decoder's port of FFmpeg's simple
//!   IDCT.
//! * [`Idct::Xvid`] is a port of FFmpeg's `xvididct.c` (the C version,
//!   which is written to give the same results as its MMX/SSE2 versions).
//!
//! The reference does its multiply-adds in unsigned arithmetic that
//! wraps; `wrapping_*` reproduces that without overflow panics on
//! hostile coefficients.

use crate::codecs::mpeg2::idct as simple;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Idct {
	Simple,
	Xvid,
}

impl Idct {
	/// Inverse transform of `block`, stored into the 8×8 area at
	/// `dst[at..]` with rows `stride` apart.
	#[inline]
	pub fn put(self, block: &mut [i16; 64], dst: &mut [u8], at: usize, stride: usize) {
		match self {
			Self::Simple => simple::put(block, dst, at, stride),
			Self::Xvid => {
				xvid_idct(block);
				for (y, row) in block.chunks_exact(8).enumerate() {
					let d = &mut dst[at + y * stride..at + y * stride + 8];
					for (p, &c) in d.iter_mut().zip(row) {
						*p = c.clamp(0, 255) as u8;
					}
				}
			}
		}
	}

	/// Inverse transform of `block`, added to the 8×8 area at `dst[at..]`.
	#[inline]
	pub fn add(self, block: &mut [i16; 64], dst: &mut [u8], at: usize, stride: usize) {
		match self {
			Self::Simple => simple::add(block, dst, at, stride),
			Self::Xvid => {
				xvid_idct(block);
				for (y, row) in block.chunks_exact(8).enumerate() {
					let d = &mut dst[at + y * stride..at + y * stride + 8];
					for (p, &c) in d.iter_mut().zip(row) {
						*p = (i32::from(*p) + i32::from(c)).clamp(0, 255) as u8;
					}
				}
			}
		}
	}
}

const ROW_SHIFT: u32 = 11;
const COL_SHIFT: u32 = 6;

const TAB04: [i32; 7] = [22725, 21407, 19266, 16384, 12873, 8867, 4520];
const TAB17: [i32; 7] = [31521, 29692, 26722, 22725, 17855, 12299, 6270];
const TAB26: [i32; 7] = [29692, 27969, 25172, 21407, 16819, 11585, 5906];
const TAB35: [i32; 7] = [26722, 25172, 22654, 19266, 15137, 10426, 5315];

/// `(table, rounding)` of each row.
const ROWS: [(&[i32; 7], i32); 8] = [
	(&TAB04, 65536),
	(&TAB17, 3597),
	(&TAB26, 2260),
	(&TAB35, 1203),
	(&TAB04, 0),
	(&TAB35, 120),
	(&TAB26, 512),
	(&TAB17, 512),
];

const TAN1: i32 = 0x32EC;
const TAN2: i32 = 0x6A0A;
const TAN3: i32 = 0xAB0E;
const SQRT2: i32 = 0x5A82;

/// `MULT(c, x, 16)`: the high half of a 16×16-bit product.
#[inline]
fn mult(c: i32, x: i32) -> i32 {
	c.wrapping_mul(x) >> 16
}

/// One row; returns `false` when it is all zero (and left untouched).
fn idct_row(row: &mut [i16], tab: &[i32; 7], rnd: i32) -> bool {
	let [c1, c2, c3, c4, c5, c6, c7] = *tab;
	let r = |i: usize| i32::from(row[i]);
	let right = r(5) | r(6) | r(7);
	let left = r(1) | r(2) | r(3);
	let out = |v: i32| (v >> ROW_SHIFT) as i16;
	if right | r(4) == 0 {
		let k = c4.wrapping_mul(r(0)).wrapping_add(rnd);
		if left != 0 {
			let a0 = k.wrapping_add(c2.wrapping_mul(r(2)));
			let a1 = k.wrapping_add(c6.wrapping_mul(r(2)));
			let a2 = k.wrapping_sub(c6.wrapping_mul(r(2)));
			let a3 = k.wrapping_sub(c2.wrapping_mul(r(2)));
			let b0 = c1.wrapping_mul(r(1)).wrapping_add(c3.wrapping_mul(r(3)));
			let b1 = c3.wrapping_mul(r(1)).wrapping_sub(c7.wrapping_mul(r(3)));
			let b2 = c5.wrapping_mul(r(1)).wrapping_sub(c1.wrapping_mul(r(3)));
			let b3 = c7.wrapping_mul(r(1)).wrapping_sub(c5.wrapping_mul(r(3)));
			row[0] = out(a0.wrapping_add(b0));
			row[1] = out(a1.wrapping_add(b1));
			row[2] = out(a2.wrapping_add(b2));
			row[3] = out(a3.wrapping_add(b3));
			row[4] = out(a3.wrapping_sub(b3));
			row[5] = out(a2.wrapping_sub(b2));
			row[6] = out(a1.wrapping_sub(b1));
			row[7] = out(a0.wrapping_sub(b0));
		} else {
			let a0 = k >> ROW_SHIFT;
			if a0 == 0 {
				return false;
			}
			row[..8].fill(a0 as i16);
		}
	} else if left | right == 0 {
		let a0 = out(rnd.wrapping_add(c4.wrapping_mul(r(0) + r(4))));
		let a1 = out(rnd.wrapping_add(c4.wrapping_mul(r(0) - r(4))));
		row[0] = a0;
		row[3] = a0;
		row[4] = a0;
		row[7] = a0;
		row[1] = a1;
		row[2] = a1;
		row[5] = a1;
		row[6] = a1;
	} else {
		let m = |c: i32, i: usize| c.wrapping_mul(r(i));
		let k = m(c4, 0).wrapping_add(rnd);
		let a0 = k.wrapping_add(m(c2, 2)).wrapping_add(m(c4, 4)).wrapping_add(m(c6, 6));
		let a1 = k.wrapping_add(m(c6, 2)).wrapping_sub(m(c4, 4)).wrapping_sub(m(c2, 6));
		let a2 = k.wrapping_sub(m(c6, 2)).wrapping_sub(m(c4, 4)).wrapping_add(m(c2, 6));
		let a3 = k.wrapping_sub(m(c2, 2)).wrapping_add(m(c4, 4)).wrapping_sub(m(c6, 6));
		let b0 = m(c1, 1).wrapping_add(m(c3, 3)).wrapping_add(m(c5, 5)).wrapping_add(m(c7, 7));
		let b1 = m(c3, 1).wrapping_sub(m(c7, 3)).wrapping_sub(m(c1, 5)).wrapping_sub(m(c5, 7));
		let b2 = m(c5, 1).wrapping_sub(m(c1, 3)).wrapping_add(m(c7, 5)).wrapping_add(m(c3, 7));
		let b3 = m(c7, 1).wrapping_sub(m(c5, 3)).wrapping_add(m(c3, 5)).wrapping_sub(m(c1, 7));
		row[0] = out(a0.wrapping_add(b0));
		row[1] = out(a1.wrapping_add(b1));
		row[2] = out(a2.wrapping_add(b2));
		row[3] = out(a3.wrapping_add(b3));
		row[4] = out(a3.wrapping_sub(b3));
		row[5] = out(a2.wrapping_sub(b2));
		row[6] = out(a1.wrapping_sub(b1));
		row[7] = out(a0.wrapping_sub(b0));
	}
	true
}

/// The even/odd butterflies shared by the three column variants; `odd`
/// is `(mm4, mm5, mm6, mm7)` and `even` `(mm0, mm1, mm2, mm3)` as in the
/// reference, each column of `block` at offset `x`.
#[inline]
fn finish_col(block: &mut [i16; 64], x: usize, odd: [i32; 4], even: [i32; 4]) {
	let [mut mm4, mut mm5, mut mm6, mut mm7] = odd;
	let [mut mm0, mut mm1, mut mm2, mut mm3] = even;
	let put = |b: &mut [i16; 64], row: usize, v: i32| b[row * 8 + x] = (v >> COL_SHIFT) as i16;
	// BUTTERFLY(a, b): a = a + b, b = a - b.
	let bf = |a: &mut i32, b: &mut i32| {
		let t = a.wrapping_add(*b);
		*b = a.wrapping_sub(*b);
		*a = t;
	};
	bf(&mut mm0, &mut mm3);
	bf(&mut mm0, &mut mm7);
	put(block, 0, mm0);
	put(block, 7, mm7);
	bf(&mut mm3, &mut mm4);
	put(block, 3, mm3);
	put(block, 4, mm4);
	bf(&mut mm1, &mut mm2);
	bf(&mut mm1, &mut mm6);
	put(block, 1, mm1);
	put(block, 6, mm6);
	bf(&mut mm2, &mut mm5);
	put(block, 2, mm2);
	put(block, 5, mm5);
}

fn idct_col_8(block: &mut [i16; 64], x: usize) {
	let c = |row: usize| i32::from(block[row * 8 + x]);
	let (mm4, mm5, mm6, mm7) = (c(7), c(5), c(3), c(1));
	let mm0 = mult(TAN1, mm4).wrapping_add(mm7);
	let mm1 = mult(TAN1, mm7).wrapping_sub(mm4);
	let mm2 = mult(TAN3, mm5).wrapping_add(mm6);
	let mm3 = mult(TAN3, mm6).wrapping_sub(mm5);
	let mm7 = mm0.wrapping_add(mm2);
	let mm4 = mm1.wrapping_sub(mm3);
	let mm0 = mm0.wrapping_sub(mm2);
	let mm1 = mm1.wrapping_add(mm3);
	let mm6 = mm0.wrapping_add(mm1);
	let mm5 = mm0.wrapping_sub(mm1);
	let mm5 = mult(SQRT2, mm5).wrapping_mul(2);
	let mm6 = mult(SQRT2, mm6).wrapping_mul(2);
	// even
	let (e1, e2) = (c(2), c(6));
	let mm3 = mult(TAN2, e2).wrapping_add(e1);
	let mm2 = mult(TAN2, e1).wrapping_sub(e2);
	let mm0 = c(0).wrapping_add(c(4));
	let mm1 = c(0).wrapping_sub(c(4));
	finish_col(block, x, [mm4, mm5, mm6, mm7], [mm0, mm1, mm2, mm3]);
}

fn idct_col_4(block: &mut [i16; 64], x: usize) {
	let c = |row: usize| i32::from(block[row * 8 + x]);
	let (mm0, mm2) = (c(1), c(3));
	let mm1 = mult(TAN1, mm0);
	let mm3 = mult(TAN3, mm2);
	let mm7 = mm0.wrapping_add(mm2);
	let mm4 = mm1.wrapping_sub(mm3);
	let mm0 = mm0.wrapping_sub(mm2);
	let mm1 = mm1.wrapping_add(mm3);
	let mm6 = mult(SQRT2, mm0.wrapping_add(mm1)).wrapping_mul(2);
	let mm5 = mult(SQRT2, mm0.wrapping_sub(mm1)).wrapping_mul(2);
	let e0 = c(0);
	let mm3 = c(2);
	let mm2 = mult(TAN2, mm3);
	finish_col(block, x, [mm4, mm5, mm6, mm7], [e0, e0, mm2, mm3]);
}

fn idct_col_3(block: &mut [i16; 64], x: usize) {
	let c = |row: usize| i32::from(block[row * 8 + x]);
	let mm7 = c(1);
	let mm4 = mult(TAN1, mm7);
	let mm6 = mult(SQRT2, mm7.wrapping_add(mm4)).wrapping_mul(2);
	let mm5 = mult(SQRT2, mm7.wrapping_sub(mm4)).wrapping_mul(2);
	let e0 = c(0);
	let mm3 = c(2);
	let mm2 = mult(TAN2, mm3);
	finish_col(block, x, [mm4, mm5, mm6, mm7], [e0, e0, mm2, mm3]);
}

/// FFmpeg's `ff_xvid_idct`, in place.
pub fn xvid_idct(block: &mut [i16; 64]) {
	let mut rows = 0x07u32;
	for (i, (tab, rnd)) in ROWS.iter().enumerate() {
		if idct_row(&mut block[i * 8..i * 8 + 8], tab, *rnd) && i >= 3 {
			rows |= 1 << i;
		}
	}
	if rows & 0xF0 != 0 {
		(0..8).for_each(|x| idct_col_8(block, x));
	} else if rows & 0x08 != 0 {
		(0..8).for_each(|x| idct_col_4(block, x));
	} else {
		(0..8).for_each(|x| idct_col_3(block, x));
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn dc_only_block_is_flat() {
		let mut block = [0i16; 64];
		block[0] = 64;
		xvid_idct(&mut block);
		assert!(block.iter().all(|&v| v == block[0]));
		assert_eq!(block[0], 8);
	}
}
