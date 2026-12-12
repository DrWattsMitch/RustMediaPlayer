//! PNG decoding (ISO/IEC 15948 / W3C PNG): every colour type and bit
//! depth, palette transparency (`tRNS`), Adam7 interlacing, chunk CRCs.
//!
//! Output formats: 8-bit greyscale → `gray`; 16-bit greyscale → `gray16`
//! (little-endian, RMP's convention for deep formats); 1/2/4-bit greyscale
//! is scaled to 8 bits; palette images → `rgb24`, or `rgba` when `tRNS`
//! makes entries transparent; truecolour → `rgb24` / `rgba`; greyscale
//! with alpha → `rgba`. 16-bit colour images keep their high bytes (RMP
//! has no 48/64-bit RGB format), as most viewers display them. Gamma,
//! colour-profile and text chunks are ignored, as FFmpeg's decoder
//! ignores them for its output samples.

use super::inflate;
use super::{Image, ImageFormat};

pub type Error = &'static str;

/// Largest image accepted, in pixels (a 16384 × 16384 cover is plenty).
pub const MAX_PIXELS: u64 = 1 << 28;

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

pub fn is_png(data: &[u8]) -> bool {
	data.starts_with(&SIGNATURE)
}

#[derive(Debug, Clone, Copy)]
struct Header {
	width: usize,
	height: usize,
	depth: u8,
	color: u8,
	interlaced: bool,
}

impl Header {
	fn channels(&self) -> usize {
		match self.color {
			0 | 3 => 1,
			2 => 3,
			4 => 2,
			_ => 4,
		}
	}

	fn bits_per_pixel(&self) -> usize {
		self.channels() * usize::from(self.depth)
	}

	fn row_bytes(&self, width: usize) -> usize {
		(width * self.bits_per_pixel()).div_ceil(8)
	}
}

/// Decodes a PNG file.
pub fn decode(data: &[u8]) -> Result<Image, Error> {
	if !is_png(data) {
		return Err("png: bad signature");
	}
	let mut at = 8;
	let mut header = None;
	let mut palette: Vec<[u8; 4]> = Vec::new();
	let mut trns: Option<Vec<u8>> = None;
	let mut idat = Vec::new();
	while at + 12 <= data.len() {
		let len = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
		let kind: [u8; 4] = [data[at + 4], data[at + 5], data[at + 6], data[at + 7]];
		let body = data.get(at + 8..at + 8 + len).ok_or("png: truncated chunk")?;
		let crc = data.get(at + 8 + len..at + 12 + len).ok_or("png: truncated chunk")?;
		// Ancillary chunks with a bad CRC are skipped; critical ones fail.
		let crc_ok =
			u32::from_be_bytes([crc[0], crc[1], crc[2], crc[3]]) == crc32(&data[at + 4..at + 8 + len]);
		let critical = kind[0] & 0x20 == 0;
		if !crc_ok && critical {
			return Err("png: chunk checksum mismatch");
		}
		at += 12 + len;
		if !crc_ok {
			continue;
		}
		match &kind {
			b"IHDR" => {
				if body.len() < 13 {
					return Err("png: short IHDR");
				}
				let width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
				let height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
				let (depth, color) = (body[8], body[9]);
				let valid = match color {
					0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
					3 => matches!(depth, 1 | 2 | 4 | 8),
					2 | 4 | 6 => matches!(depth, 8 | 16),
					_ => false,
				};
				if !valid || body[10] != 0 || body[11] != 0 || body[12] > 1 {
					return Err("png: unsupported header");
				}
				if width == 0 || height == 0 || (width as u64) * (height as u64) > MAX_PIXELS {
					return Err("png: bad dimensions");
				}
				header = Some(Header { width, height, depth, color, interlaced: body[12] == 1 });
			}
			b"PLTE" => {
				palette = body.chunks_exact(3).take(256).map(|c| [c[0], c[1], c[2], 255]).collect();
			}
			b"tRNS" => trns = Some(body.to_vec()),
			b"IDAT" => idat.extend_from_slice(body),
			b"IEND" => break,
			_ => {}
		}
	}
	let h = header.ok_or("png: no IHDR")?;
	if h.color == 3 && palette.is_empty() {
		return Err("png: palette image without PLTE");
	}
	// The raw size, filter bytes included, bounds the decompressed data.
	let expected = if h.interlaced {
		adam7(h.width, h.height)
			.iter()
			.map(|&(w, ht)| if w == 0 || ht == 0 { 0 } else { ht * (1 + h.row_bytes(w)) })
			.sum()
	} else {
		h.height * (1 + h.row_bytes(h.width))
	};
	let raw = inflate::zlib(&idat, expected)?;
	if raw.len() < expected {
		return Err("png: image data too short");
	}

	// Unfiltered samples, row by row, at the full image size.
	let stride = h.row_bytes(h.width);
	let mut samples = vec![0u8; stride * h.height];
	if h.interlaced {
		let mut pos = 0;
		for (pass, &(pw, ph)) in adam7(h.width, h.height).iter().enumerate() {
			if pw == 0 || ph == 0 {
				continue;
			}
			let pstride = h.row_bytes(pw);
			let mut sub = vec![0u8; pstride * ph];
			unfilter(&raw[pos..pos + ph * (1 + pstride)], &mut sub, pstride, ph, h.bits_per_pixel())?;
			pos += ph * (1 + pstride);
			let (x0, y0, dx, dy) = ADAM7[pass];
			for y in 0..ph {
				for x in 0..pw {
					copy_pixel(
						&h,
						&sub[y * pstride..],
						x,
						&mut samples[(y0 + y * dy) * stride..],
						x0 + x * dx,
					);
				}
			}
		}
	} else {
		unfilter(&raw, &mut samples, stride, h.height, h.bits_per_pixel())?;
	}

	if h.color == 3 {
		if let Some(alpha) = &trns {
			for (entry, &a) in palette.iter_mut().zip(alpha) {
				entry[3] = a;
			}
		}
	}
	Ok(convert(&h, &samples, stride, &palette, trns.as_deref()))
}

/// Adam7 pass origins and steps (x0, y0, dx, dy).
const ADAM7: [(usize, usize, usize, usize); 7] = [
	(0, 0, 8, 8),
	(4, 0, 8, 8),
	(0, 4, 4, 8),
	(2, 0, 4, 4),
	(0, 2, 2, 4),
	(1, 0, 2, 2),
	(0, 1, 1, 2),
];

fn adam7(width: usize, height: usize) -> [(usize, usize); 7] {
	ADAM7.map(|(x0, y0, dx, dy)| {
		(width.saturating_sub(x0).div_ceil(dx), height.saturating_sub(y0).div_ceil(dy))
	})
}

/// Copies pixel `sx` of a sub-image row to pixel `dx` of an image row
/// (any bit depth).
fn copy_pixel(h: &Header, src: &[u8], sx: usize, dst: &mut [u8], dx: usize) {
	let bpp = h.bits_per_pixel();
	if bpp >= 8 {
		let n = bpp / 8;
		dst[dx * n..dx * n + n].copy_from_slice(&src[sx * n..sx * n + n]);
	} else {
		let (sbit, dbit) = (sx * bpp, dx * bpp);
		let mask = (1u8 << bpp) - 1;
		let v = (src[sbit / 8] >> (8 - bpp - sbit % 8)) & mask;
		let shift = 8 - bpp - dbit % 8;
		dst[dbit / 8] = (dst[dbit / 8] & !(mask << shift)) | (v << shift);
	}
}

/// Reverses the per-row filters (§9.2) of `rows` rows of `stride` bytes.
fn unfilter(
	raw: &[u8],
	out: &mut [u8],
	stride: usize,
	rows: usize,
	bits_per_pixel: usize,
) -> Result<(), Error> {
	let bpp = bits_per_pixel.div_ceil(8);
	for y in 0..rows {
		let line = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
		let (filter, line) = (line[0], &line[1..]);
		let (prev, cur) = out.split_at_mut(y * stride);
		let up: &[u8] = if y == 0 { &[] } else { &prev[(y - 1) * stride..] };
		let cur = &mut cur[..stride];
		let up_at = |i: usize| up.get(i).copied().unwrap_or(0);
		match filter {
			0 => cur.copy_from_slice(line),
			1 => {
				for i in 0..stride {
					let left = if i >= bpp { cur[i - bpp] } else { 0 };
					cur[i] = line[i].wrapping_add(left);
				}
			}
			2 => {
				for i in 0..stride {
					cur[i] = line[i].wrapping_add(up_at(i));
				}
			}
			3 => {
				for i in 0..stride {
					let left = if i >= bpp { u16::from(cur[i - bpp]) } else { 0 };
					cur[i] = line[i].wrapping_add(((left + u16::from(up_at(i))) / 2) as u8);
				}
			}
			4 => {
				for i in 0..stride {
					let a = if i >= bpp { cur[i - bpp] } else { 0 };
					let b = up_at(i);
					let c = if i >= bpp { up_at(i - bpp) } else { 0 };
					cur[i] = line[i].wrapping_add(paeth(a, b, c));
				}
			}
			_ => return Err("png: unknown filter type"),
		}
	}
	Ok(())
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
	let (ia, ib, ic) = (i16::from(a), i16::from(b), i16::from(c));
	let p = ia + ib - ic;
	let (pa, pb, pc) = ((p - ia).abs(), (p - ib).abs(), (p - ic).abs());
	if pa <= pb && pa <= pc {
		a
	} else if pb <= pc {
		b
	} else {
		c
	}
}

/// Sample `x` of a row of `depth`-bit samples, as a u16.
fn sample(row: &[u8], x: usize, depth: u8) -> u16 {
	match depth {
		16 => u16::from_be_bytes([row[2 * x], row[2 * x + 1]]),
		8 => u16::from(row[x]),
		d => {
			let bit = x * usize::from(d);
			u16::from((row[bit / 8] >> (8 - usize::from(d) - bit % 8)) & ((1 << d) - 1))
		}
	}
}

/// Scales a `depth`-bit sample to 8 bits (high byte for 16-bit samples).
fn to8(v: u16, depth: u8) -> u8 {
	match depth {
		16 => (v >> 8) as u8,
		8 => v as u8,
		d => (u32::from(v) * 255 / ((1u32 << d) - 1)) as u8,
	}
}

fn convert(
	h: &Header,
	samples: &[u8],
	stride: usize,
	palette: &[[u8; 4]],
	trns: Option<&[u8]>,
) -> Image {
	let (w, ht) = (h.width, h.height);
	let rows = samples.chunks_exact(stride).take(ht);
	// tRNS for greyscale / truecolour: one fully transparent colour.
	let key: Option<[u16; 3]> = trns.and_then(|t| match h.color {
		0 if t.len() >= 2 => Some([u16::from_be_bytes([t[0], t[1]]); 3]),
		2 if t.len() >= 6 => Some([
			u16::from_be_bytes([t[0], t[1]]),
			u16::from_be_bytes([t[2], t[3]]),
			u16::from_be_bytes([t[4], t[5]]),
		]),
		_ => None,
	});
	match (h.color, key) {
		(0, None) if h.depth == 16 => {
			let mut data = Vec::with_capacity(w * ht * 2);
			for row in rows {
				for x in 0..w {
					data.extend_from_slice(&sample(row, x, 16).to_le_bytes());
				}
			}
			Image { width: w as u32, height: ht as u32, format: ImageFormat::Gray16, data }
		}
		(0, None) => {
			let mut data = Vec::with_capacity(w * ht);
			for row in rows {
				data.extend((0..w).map(|x| to8(sample(row, x, h.depth), h.depth)));
			}
			Image { width: w as u32, height: ht as u32, format: ImageFormat::Gray, data }
		}
		(3, _) => {
			let alpha = palette.iter().any(|p| p[3] != 255);
			let n = if alpha { 4 } else { 3 };
			let mut data = Vec::with_capacity(w * ht * n);
			for row in rows {
				for x in 0..w {
					// Indices past the palette are black (libpng's choice).
					let p =
						palette.get(usize::from(sample(row, x, h.depth))).copied().unwrap_or([0, 0, 0, 255]);
					data.extend_from_slice(&p[..n]);
				}
			}
			let format = if alpha { ImageFormat::Rgba } else { ImageFormat::Rgb };
			Image { width: w as u32, height: ht as u32, format, data }
		}
		(2, None) => {
			let mut data = Vec::with_capacity(w * ht * 3);
			for row in rows {
				for x in 0..w * 3 {
					data.push(to8(sample(row, x, h.depth), h.depth));
				}
			}
			Image { width: w as u32, height: ht as u32, format: ImageFormat::Rgb, data }
		}
		_ => {
			// Everything with alpha: greyscale + alpha, RGBA, or a colour key.
			let mut data = Vec::with_capacity(w * ht * 4);
			let c = h.channels();
			for row in rows {
				for x in 0..w {
					let s = |i: usize| sample(row, x * c + i, h.depth);
					let px = match h.color {
						0 => {
							let v = s(0);
							let g = to8(v, h.depth);
							[g, g, g, if Some([v; 3]) == key { 0 } else { 255 }]
						}
						2 => {
							let v = [s(0), s(1), s(2)];
							let a = if Some(v) == key { 0 } else { 255 };
							[to8(v[0], h.depth), to8(v[1], h.depth), to8(v[2], h.depth), a]
						}
						4 => {
							let g = to8(s(0), h.depth);
							[g, g, g, to8(s(1), h.depth)]
						}
						_ => [to8(s(0), h.depth), to8(s(1), h.depth), to8(s(2), h.depth), to8(s(3), h.depth)],
					};
					data.extend_from_slice(&px);
				}
			}
			Image { width: w as u32, height: ht as u32, format: ImageFormat::Rgba, data }
		}
	}
}

/// CRC-32 (ISO 3309, as PNG uses it).
pub fn crc32(data: &[u8]) -> u32 {
	static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
	let table = TABLE.get_or_init(|| {
		let mut t = [0u32; 256];
		for (n, e) in t.iter_mut().enumerate() {
			let mut c = n as u32;
			for _ in 0..8 {
				c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
			}
			*e = c;
		}
		t
	});
	!data.iter().fold(!0u32, |c, &b| table[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn crc_matches_the_reference() {
		assert_eq!(crc32(b"IEND"), 0xAE42_6082);
	}

	#[test]
	fn paeth_predictor() {
		assert_eq!(paeth(10, 20, 15), 15);
		assert_eq!(paeth(10, 20, 10), 20);
		assert_eq!(paeth(10, 20, 20), 10);
	}

	#[test]
	fn rejects_garbage() {
		assert!(decode(b"\x89PNG\r\n\x1a\nnot really").is_err());
		assert!(decode(b"JFIF").is_err());
	}
}
