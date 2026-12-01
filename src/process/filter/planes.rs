//! Plane geometry shared by the video filters: where each component of a
//! [`Pixel`] layout lives, in samples rather than bytes.

use crate::core::{Pixel, PixelFormat, VideoFrame};
use crate::message::{Message, Result};

/// One stored plane of a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneGeom {
	/// Pixels per row (chroma pixels for a subsampled plane).
	pub width: usize,
	pub height: usize,
	/// Interleaved components per pixel: 3 or 4 for packed RGB, 2 for the
	/// NV12 U/V plane, 1 otherwise.
	pub step: usize,
	/// Bytes per component sample (1, or 2 above 8 bits).
	pub bytes: usize,
	/// `(horizontal, vertical)` subsampling shifts of this plane.
	pub shift: (u32, u32),
}

impl PlaneGeom {
	/// Visible bytes per row.
	pub fn row_bytes(&self) -> usize {
		self.width * self.step * self.bytes
	}

	pub fn size(&self) -> usize {
		self.row_bytes() * self.height
	}
}

/// The planes of a `width` x `height` picture in `pixel`'s layout.
pub fn geometry(pixel: &Pixel, width: u32, height: u32) -> Vec<PlaneGeom> {
	let (w, h) = (width as usize, height as usize);
	let bytes = pixel.bytes_per_sample();
	let format = pixel.format;
	if format.is_rgb() {
		return vec![PlaneGeom {
			width: w,
			height: h,
			step: format.packed_bytes(),
			bytes: 1,
			shift: (0, 0),
		}];
	}
	let (sx, sy) = format.chroma_shift();
	let luma = PlaneGeom { width: w, height: h, step: 1, bytes, shift: (0, 0) };
	let chroma = PlaneGeom {
		width: w.div_ceil(1 << sx),
		height: h.div_ceil(1 << sy),
		step: 1,
		bytes,
		shift: (sx, sy),
	};
	match format {
		PixelFormat::Gray => vec![luma],
		PixelFormat::NV12 => vec![luma, PlaneGeom { step: 2, ..chroma }],
		PixelFormat::YUVA444 => vec![luma, chroma, chroma, luma],
		_ => vec![luma, chroma, chroma],
	}
}

/// Checks that `frame` holds every plane its format needs.
pub fn check_frame(frame: &VideoFrame, filter: &'static str) -> Result<()> {
	let _ = filter;
	if frame.width == 0 || frame.height == 0 || !frame.is_complete() {
		return Err(Message::Other("video filter: frame is smaller than its format requires"));
	}
	Ok(())
}

/// The neutral value of component `c` in plane `plane` of `pixel`, in
/// sample units: black, mid-grey chroma, opaque alpha.
pub fn black_sample(pixel: &Pixel, plane: usize, component: usize, full_range: bool) -> u16 {
	let depth = u32::from(pixel.depth);
	let max = ((1u32 << depth) - 1) as u16;
	let shift = depth - 8;
	match pixel.format {
		f if f.is_rgb() => {
			if component == 3 {
				255
			} else {
				0
			}
		}
		PixelFormat::YUVA444 if plane == 3 => max,
		_ if plane == 0 => {
			if full_range {
				0
			} else {
				16 << shift
			}
		}
		_ => 128 << shift,
	}
}

/// Reads sample `i` of a row as `u16` (`bytes` 1 or 2, little-endian).
#[inline]
pub fn get(row: &[u8], i: usize, bytes: usize) -> u16 {
	if bytes == 2 { u16::from_le_bytes([row[2 * i], row[2 * i + 1]]) } else { u16::from(row[i]) }
}

/// Writes sample `i` of a row.
#[inline]
pub fn put(row: &mut [u8], i: usize, bytes: usize, v: u16) {
	if bytes == 2 {
		row[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
	} else {
		row[i] = v as u8;
	}
}
