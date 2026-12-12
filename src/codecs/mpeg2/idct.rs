//! 8×8 inverse DCT: FFmpeg's "simple" IDCT (`simple_idct_template.c`, 8-bit
//! variant), the one its MPEG-1/2 decoder uses by default. It meets the
//! IEEE 1180 accuracy the standard asks for (§A), and matching it lets
//! the tests compare pictures with FFmpeg's bit for bit.
//!
//! Rows first (with a DC-only shortcut), then the eight columns together
//! (vectorised) into the destination, either replacing (intra) or adding
//! to (inter) the prediction. The reference uses unsigned arithmetic that wraps; the
//! `wrapping_*` calls reproduce that without overflow panics on hostile
//! coefficients.

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: u32 = 11;
const COL_SHIFT: u32 = 20;

#[inline]
fn mul(a: i32, b: i32) -> i32 {
	a.wrapping_mul(b)
}

fn idct_row(row: &mut [i16]) {
	if row[1..].iter().all(|&c| c == 0) {
		let dc = (i32::from(row[0]) << 3) as i16;
		row.fill(dc);
		return;
	}
	let r = |i: usize| i32::from(row[i]);
	let mut a0 = mul(W4, r(0)).wrapping_add(1 << (ROW_SHIFT - 1));
	let mut a1 = a0;
	let mut a2 = a0;
	let mut a3 = a0;
	a0 = a0.wrapping_add(mul(W2, r(2)));
	a1 = a1.wrapping_add(mul(W6, r(2)));
	a2 = a2.wrapping_sub(mul(W6, r(2)));
	a3 = a3.wrapping_sub(mul(W2, r(2)));

	let mut b0 = mul(W1, r(1)).wrapping_add(mul(W3, r(3)));
	let mut b1 = mul(W3, r(1)).wrapping_add(mul(-W7, r(3)));
	let mut b2 = mul(W5, r(1)).wrapping_add(mul(-W1, r(3)));
	let mut b3 = mul(W7, r(1)).wrapping_add(mul(-W5, r(3)));

	if row[4..].iter().any(|&c| c != 0) {
		a0 = a0.wrapping_add(mul(W4, r(4))).wrapping_add(mul(W6, r(6)));
		a1 = a1.wrapping_add(mul(-W4, r(4))).wrapping_sub(mul(W2, r(6)));
		a2 = a2.wrapping_add(mul(-W4, r(4))).wrapping_add(mul(W2, r(6)));
		a3 = a3.wrapping_add(mul(W4, r(4))).wrapping_sub(mul(W6, r(6)));

		b0 = b0.wrapping_add(mul(W5, r(5))).wrapping_add(mul(W7, r(7)));
		b1 = b1.wrapping_add(mul(-W1, r(5))).wrapping_add(mul(-W5, r(7)));
		b2 = b2.wrapping_add(mul(W7, r(5))).wrapping_add(mul(W3, r(7)));
		b3 = b3.wrapping_add(mul(W3, r(5))).wrapping_add(mul(-W1, r(7)));
	}

	row[0] = (a0.wrapping_add(b0) >> ROW_SHIFT) as i16;
	row[7] = (a0.wrapping_sub(b0) >> ROW_SHIFT) as i16;
	row[1] = (a1.wrapping_add(b1) >> ROW_SHIFT) as i16;
	row[6] = (a1.wrapping_sub(b1) >> ROW_SHIFT) as i16;
	row[2] = (a2.wrapping_add(b2) >> ROW_SHIFT) as i16;
	row[5] = (a2.wrapping_sub(b2) >> ROW_SHIFT) as i16;
	row[3] = (a3.wrapping_add(b3) >> ROW_SHIFT) as i16;
	row[4] = (a3.wrapping_sub(b3) >> ROW_SHIFT) as i16;
}

/// The column pass over all eight columns at once: `out[y][x]`. Each
/// step is the same for every column, so the loops vectorise; the
/// reference's skips of zero coefficients don't change any result, so
/// leaving them out keeps the output identical.
#[inline]
fn idct_cols(block: &[i16; 64]) -> [[i32; 8]; 8] {
	let c = |k: usize| -> [i32; 8] { std::array::from_fn(|x| i32::from(block[8 * k + x])) };
	let (c0, c1, c2, c3, c4, c5, c6, c7) = (c(0), c(1), c(2), c(3), c(4), c(5), c(6), c(7));
	let mut out = [[0i32; 8]; 8];
	for x in 0..8 {
		let a = mul(W4, c0[x].wrapping_add((1 << (COL_SHIFT - 1)) / W4));
		let e4 = mul(W4, c4[x]);
		let a0 = a.wrapping_add(mul(W2, c2[x])).wrapping_add(e4).wrapping_add(mul(W6, c6[x]));
		let a1 = a.wrapping_add(mul(W6, c2[x])).wrapping_sub(e4).wrapping_add(mul(-W2, c6[x]));
		let a2 = a.wrapping_add(mul(-W6, c2[x])).wrapping_sub(e4).wrapping_add(mul(W2, c6[x]));
		let a3 = a.wrapping_add(mul(-W2, c2[x])).wrapping_add(e4).wrapping_add(mul(-W6, c6[x]));

		let b0 = mul(W1, c1[x])
			.wrapping_add(mul(W3, c3[x]))
			.wrapping_add(mul(W5, c5[x]))
			.wrapping_add(mul(W7, c7[x]));
		let b1 = mul(W3, c1[x])
			.wrapping_add(mul(-W7, c3[x]))
			.wrapping_add(mul(-W1, c5[x]))
			.wrapping_add(mul(-W5, c7[x]));
		let b2 = mul(W5, c1[x])
			.wrapping_add(mul(-W1, c3[x]))
			.wrapping_add(mul(W7, c5[x]))
			.wrapping_add(mul(W3, c7[x]));
		let b3 = mul(W7, c1[x])
			.wrapping_add(mul(-W5, c3[x]))
			.wrapping_add(mul(W3, c5[x]))
			.wrapping_add(mul(-W1, c7[x]));

		out[0][x] = a0.wrapping_add(b0) >> COL_SHIFT;
		out[1][x] = a1.wrapping_add(b1) >> COL_SHIFT;
		out[2][x] = a2.wrapping_add(b2) >> COL_SHIFT;
		out[3][x] = a3.wrapping_add(b3) >> COL_SHIFT;
		out[4][x] = a3.wrapping_sub(b3) >> COL_SHIFT;
		out[5][x] = a2.wrapping_sub(b2) >> COL_SHIFT;
		out[6][x] = a1.wrapping_sub(b1) >> COL_SHIFT;
		out[7][x] = a0.wrapping_sub(b0) >> COL_SHIFT;
	}
	out
}

#[inline]
fn clip(v: i32) -> u8 {
	v.clamp(0, 255) as u8
}

fn rows(block: &mut [i16; 64]) {
	for row in block.chunks_exact_mut(8) {
		idct_row(row);
	}
}

/// Inverse transform of `block` written to the 8×8 area at `dst[at..]`
/// with rows `stride` apart (FFmpeg `ff_simple_idct_put_int16_8bit`).
pub fn put(block: &mut [i16; 64], dst: &mut [u8], at: usize, stride: usize) {
	rows(block);
	for (y, row) in idct_cols(block).iter().enumerate() {
		let d: &mut [u8; 8] =
			(&mut dst[at + y * stride..at + y * stride + 8]).try_into().expect("8 samples");
		for x in 0..8 {
			d[x] = clip(row[x]);
		}
	}
}

/// Inverse transform of `block` added to the 8×8 area at `dst[at..]`
/// (FFmpeg `ff_simple_idct_add_int16_8bit`).
pub fn add(block: &mut [i16; 64], dst: &mut [u8], at: usize, stride: usize) {
	rows(block);
	for (y, row) in idct_cols(block).iter().enumerate() {
		let d: &mut [u8; 8] =
			(&mut dst[at + y * stride..at + y * stride + 8]).try_into().expect("8 samples");
		for x in 0..8 {
			d[x] = clip(i32::from(d[x]) + row[x]);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Floating-point reference IDCT (ISO 13818-2 Annex A).
	fn reference(block: &[i16; 64]) -> [f64; 64] {
		let mut out = [0.0; 64];
		let c = |u: usize| if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
		for y in 0..8 {
			for x in 0..8 {
				let mut s = 0.0;
				for v in 0..8 {
					for u in 0..8 {
						let f = f64::from(block[v * 8 + u]);
						s += c(u)
							* c(v) * f
							* ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()
							* ((2 * y + 1) as f64 * v as f64 * std::f64::consts::PI / 16.0).cos();
					}
				}
				out[y * 8 + x] = s / 4.0;
			}
		}
		out
	}

	#[test]
	fn matches_the_float_idct_within_one() {
		let mut seed = 12345u32;
		let mut rand = || {
			seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
			(seed >> 16) as i32
		};
		for _ in 0..200 {
			let mut block = [0i16; 64];
			for c in block.iter_mut() {
				if rand() % 4 == 0 {
					*c = (rand() % 256 - 128) as i16;
				}
			}
			let expect = reference(&block);
			let mut dst = [128u8; 64];
			add(&mut block.clone(), &mut dst, 0, 8);
			for (d, e) in dst.iter().zip(expect) {
				let e = (128.0 + e).round().clamp(0.0, 255.0);
				assert!((f64::from(*d) - e).abs() <= 1.0, "{d} vs {e}");
			}
		}
	}

	#[test]
	fn dc_only_block_is_flat() {
		let mut block = [0i16; 64];
		block[0] = 8 * 10; // DC 80 → +10 after the 1/8 scale
		let mut dst = [0u8; 64];
		put(&mut block, &mut dst, 0, 8);
		assert!(dst.iter().all(|&v| v == 10));
	}
}
