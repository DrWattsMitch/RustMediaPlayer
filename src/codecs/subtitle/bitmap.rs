//! Palette colour conversion shared by the graphical subtitle decoders:
//! studio-range Y'CbCr to RGB with FFmpeg's fixed-point formulas
//! (`libavutil/colorspace.h`, `YUV_TO_RGB1_CCIR[_BT709]` and
//! `YUV_TO_RGB2_CCIR`), so palettes match FFmpeg's exactly.

const SCALEBITS: u32 = 10;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

const fn fix(x: f64) -> i32 {
	(x * (1 << SCALEBITS) as f64 + 0.5) as i32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
	Bt601,
	Bt709,
}

/// RGB of a studio-range (16–235/240) Y'CbCr colour.
pub fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8, matrix: Matrix) -> [u8; 3] {
	let (cb, cr) = (i32::from(cb) - 128, i32::from(cr) - 128);
	let (r_add, g_add, b_add) = match matrix {
		Matrix::Bt601 => (
			fix(1.40200 * 255.0 / 224.0) * cr + ONE_HALF,
			-fix(0.34414 * 255.0 / 224.0) * cb - fix(0.71414 * 255.0 / 224.0) * cr + ONE_HALF,
			fix(1.77200 * 255.0 / 224.0) * cb + ONE_HALF,
		),
		Matrix::Bt709 => (
			ONE_HALF + fix(1.5747 * 255.0 / 224.0) * cr,
			ONE_HALF - fix(0.1873 * 255.0 / 224.0) * cb - fix(0.4682 * 255.0 / 224.0) * cr,
			ONE_HALF + fix(1.8556 * 255.0 / 224.0) * cb,
		),
	};
	let y = (i32::from(y) - 16) * fix(255.0 / 219.0);
	let c = |v: i32| (v >> SCALEBITS).clamp(0, 255) as u8;
	[c(y + r_add), c(y + g_add), c(y + b_add)]
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn studio_range_extremes() {
		assert_eq!(ycbcr_to_rgb(16, 128, 128, Matrix::Bt601), [0, 0, 0]);
		assert_eq!(ycbcr_to_rgb(235, 128, 128, Matrix::Bt709), [255, 255, 255]);
		// BT.601 red: Y 81, Cb 90, Cr 240.
		let [r, g, b] = ycbcr_to_rgb(81, 90, 240, Matrix::Bt601);
		assert!(r >= 254 && g <= 1 && b <= 1, "{r} {g} {b}");
	}
}
