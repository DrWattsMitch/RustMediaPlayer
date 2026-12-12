//! Half-sample motion compensation (ISO/IEC 13818-2 §7.6.4): a block is
//! fetched from a reference frame or field at integer + half-pel offsets,
//! bilinearly interpolated with rounding, and either stored or averaged
//! into the prediction (`(a + b + 1) >> 1`, §7.6.7.1) for bidirectional and
//! dual-prime prediction.
//!
//! Vectors that reach past the picture edge read replicated edge samples
//! (FFmpeg's `emulated_edge_mc`); the fast path for in-bounds blocks reads
//! the plane directly.

/// A reference plane, or one field of it.
#[derive(Clone, Copy)]
pub struct RefPlane<'a> {
	pub data: &'a [u8],
	pub stride: usize,
	pub width: usize,
	pub height: usize,
}

impl<'a> RefPlane<'a> {
	/// The field of `parity` (0 top, 1 bottom): every other row.
	pub fn field(self, parity: usize) -> Self {
		Self {
			data: self.data.get(parity * self.stride..).unwrap_or(&[]),
			stride: self.stride * 2,
			width: self.width,
			height: self.height / 2,
		}
	}

	#[inline]
	fn at_clamped(&self, x: i32, y: i32) -> u8 {
		let x = x.clamp(0, self.width as i32 - 1) as usize;
		let y = y.clamp(0, self.height as i32 - 1) as usize;
		self.data.get(y * self.stride + x).copied().unwrap_or(128)
	}
}

/// Where a predicted block goes: `w`×`h` samples at `dst[at..]`, rows
/// `stride` apart.
pub struct Target<'d> {
	pub dst: &'d mut [u8],
	pub at: usize,
	pub stride: usize,
	pub w: usize,
	pub h: usize,
	/// Average with what is already there instead of storing.
	pub avg: bool,
}

/// Predicts a block whose top-left full-sample position is (`x`, `y`) with
/// half-sample flags `hx`, `hy`.
pub fn predict(src: &RefPlane, x: i32, y: i32, hx: bool, hy: bool, t: Target) {
	let (w, h) = (t.w, t.h);
	let need_w = w + usize::from(hx);
	let need_h = h + usize::from(hy);
	let inside = x >= 0
		&& y >= 0
		&& (x as usize) + need_w <= src.width
		&& (y as usize) + need_h <= src.height
		&& (y as usize + need_h - 1) * src.stride + x as usize + need_w <= src.data.len();
	if inside {
		let base = y as usize * src.stride + x as usize;
		interpolate(src.data, base, src.stride, hx, hy, t);
	} else {
		// Gather the (w + 1) × (h + 1) samples with edge replication.
		let mut tmp = [0u8; 17 * 17];
		for r in 0..need_h {
			for c in 0..need_w {
				tmp[r * 17 + c] = src.at_clamped(x + c as i32, y + r as i32);
			}
		}
		interpolate(&tmp, 0, 17, hx, hy, t);
	}
}

fn interpolate(src: &[u8], base: usize, stride: usize, hx: bool, hy: bool, t: Target) {
	// Fixed widths let the compiler unroll and vectorise the row loops.
	match t.w {
		16 => interp::<16>(src, base, stride, hx, hy, t),
		8 => interp::<8>(src, base, stride, hx, hy, t),
		_ => interp_any(src, base, stride, hx, hy, t),
	}
}

#[inline(always)]
fn store_row<const W: usize>(d: &mut [u8], v: &[u8; W], avg: bool) {
	let d: &mut [u8; W] = (&mut d[..W]).try_into().expect("row width");
	if avg {
		for i in 0..W {
			d[i] = ((u16::from(d[i]) + u16::from(v[i]) + 1) >> 1) as u8;
		}
	} else {
		*d = *v;
	}
}

#[inline(always)]
fn row<const N: usize>(src: &[u8], at: usize) -> &[u8; N] {
	src[at..at + N].try_into().expect("row width")
}

/// The four half-sample modes, each with its own loop (the mode and the
/// width are fixed per call).
#[inline(always)]
fn interp<const W: usize>(src: &[u8], base: usize, stride: usize, hx: bool, hy: bool, t: Target) {
	let Target { dst, at, stride: ds, h, avg, .. } = t;
	let mut out = [0u8; W];
	match (hx, hy) {
		(false, false) => {
			for r in 0..h {
				out.copy_from_slice(&src[base + r * stride..base + r * stride + W]);
				store_row::<W>(&mut dst[at + r * ds..], &out, avg);
			}
		}
		(true, false) => {
			for r in 0..h {
				let s = &src[base + r * stride..base + r * stride + W + 1];
				for i in 0..W {
					out[i] = ((u16::from(s[i]) + u16::from(s[i + 1]) + 1) >> 1) as u8;
				}
				store_row::<W>(&mut dst[at + r * ds..], &out, avg);
			}
		}
		(false, true) => {
			for r in 0..h {
				let a = row::<W>(src, base + r * stride);
				let b = row::<W>(src, base + (r + 1) * stride);
				for i in 0..W {
					out[i] = ((u16::from(a[i]) + u16::from(b[i]) + 1) >> 1) as u8;
				}
				store_row::<W>(&mut dst[at + r * ds..], &out, avg);
			}
		}
		(true, true) => {
			// Horizontal pair sums of each row, reused for the next.
			let pairs = |at: usize| {
				let s = &src[at..at + W + 1];
				let mut p = [0u16; W];
				for i in 0..W {
					p[i] = u16::from(s[i]) + u16::from(s[i + 1]);
				}
				p
			};
			let mut above = pairs(base);
			for r in 0..h {
				let below = pairs(base + (r + 1) * stride);
				for i in 0..W {
					out[i] = ((above[i] + below[i] + 2) >> 2) as u8;
				}
				store_row::<W>(&mut dst[at + r * ds..], &out, avg);
				above = below;
			}
		}
	}
}

fn interp_any(src: &[u8], base: usize, stride: usize, hx: bool, hy: bool, t: Target) {
	let Target { dst, at, stride: dst_stride, w, h, avg } = t;
	let px = |r: usize, c: usize| u16::from(src[base + r * stride + c]);
	for r in 0..h {
		for c in 0..w {
			let v = match (hx, hy) {
				(false, false) => px(r, c),
				(true, false) => (px(r, c) + px(r, c + 1) + 1) >> 1,
				(false, true) => (px(r, c) + px(r + 1, c) + 1) >> 1,
				(true, true) => (px(r, c) + px(r, c + 1) + px(r + 1, c) + px(r + 1, c + 1) + 2) >> 2,
			};
			let out = &mut dst[at + r * dst_stride + c];
			*out = if avg { ((u16::from(*out) + v + 1) >> 1) as u8 } else { v as u8 };
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn plane(data: &[u8], w: usize, h: usize) -> RefPlane<'_> {
		RefPlane { data, stride: w, width: w, height: h }
	}

	#[test]
	fn interpolates_half_samples_with_rounding() {
		let data: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
		let src = plane(&data, 8, 8);
		let mut out = [0u8; 4];
		predict(
			&src,
			1,
			1,
			true,
			true,
			Target { dst: &mut out, at: 0, stride: 2, w: 2, h: 2, avg: false },
		);
		// (27 + 30 + 51 + 54 + 2) >> 2 = 41
		assert_eq!(out[0], 41);
		let mut avg = [1u8; 4];
		predict(
			&src,
			0,
			0,
			false,
			false,
			Target { dst: &mut avg, at: 0, stride: 2, w: 2, h: 2, avg: true },
		);
		assert_eq!(avg, [1, 2, 13, 14]);
	}

	#[test]
	fn replicates_edges_outside_the_picture() {
		let data: Vec<u8> = (0..16).collect();
		let src = plane(&data, 4, 4);
		let mut out = [0u8; 4];
		predict(
			&src,
			-3,
			3,
			false,
			false,
			Target { dst: &mut out, at: 0, stride: 2, w: 2, h: 2, avg: false },
		);
		assert_eq!(out, [12, 12, 12, 12]);
	}

	#[test]
	fn reads_one_field() {
		let data: Vec<u8> = (0..32).collect(); // 4 wide, 8 rows
		let src = plane(&data, 4, 8).field(1);
		let mut out = [0u8; 2];
		predict(
			&src,
			0,
			1,
			false,
			false,
			Target { dst: &mut out, at: 0, stride: 2, w: 2, h: 1, avg: false },
		);
		assert_eq!(out, [12, 13]); // field row 1 = frame row 3
	}
}
