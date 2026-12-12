//! Blu-ray presentation graphics (PGS, `hdmv_pgs_subtitle`): the bitmap
//! subtitles of Blu-ray discs, Matroska `S_HDMV/PGS` tracks and `.sup`
//! files.
//!
//! A display set is a run of segments (`type`, 16-bit length, data):
//! presentation composition (canvas size, which objects go where with
//! which palette), window definition, palette definition (Y'CbCr + alpha
//! per index), object definition (run-length coded bitmap, possibly split
//! over several segments) and end of display set, at which the
//! composition is output. Palettes and objects persist until an epoch
//! start. A composition without objects clears the screen.
//!
//! Packets may hold one segment (M2TS, `.sup`) or a whole display set
//! (Matroska); the decoder keeps its state between them.
//!
//! FFmpeg: `libavcodec/pgssubdec.c`.

use std::collections::HashMap;

use super::bitmap::{Matrix, ycbcr_to_rgb};
use crate::core::{SubtitleBitmap, SubtitleFormat, SubtitleFrame, Time};

const PALETTE: u8 = 0x14;
const OBJECT: u8 = 0x15;
const PRESENTATION: u8 = 0x16;
const WINDOW: u8 = 0x17;
const END: u8 = 0x80;

/// Largest object accepted (4096 × 4096, past any Blu-ray canvas).
const MAX_OBJECT_PIXELS: usize = 4096 * 4096;

#[derive(Debug, Clone)]
struct Object {
	width: u16,
	height: u16,
	/// Run-length data so far, and how much the first fragment announced.
	rle: Vec<u8>,
	expected: usize,
}

#[derive(Debug, Clone, Copy)]
struct Placement {
	object: u16,
	x: u16,
	y: u16,
	forced: bool,
	/// `(x, y, width, height)` within the object, when cropped.
	crop: Option<(u16, u16, u16, u16)>,
}

#[derive(Debug, Clone, Default)]
struct Presentation {
	width: u16,
	height: u16,
	palette: u8,
	objects: Vec<Placement>,
	pts: Option<Time>,
}

/// PGS decoder state: palettes and objects of the current epoch, and the
/// last presentation composition.
#[derive(Debug, Clone, Default)]
pub struct PgsDecoderState {
	palettes: HashMap<u8, Vec<[u8; 4]>>,
	objects: HashMap<u16, Object>,
	presentation: Presentation,
}

impl PgsDecoderState {
	pub fn new() -> Self {
		Self::default()
	}

	/// Decodes the segments in `data`; every end-of-display-set segment
	/// yields a frame (timed by its presentation composition's packet).
	pub fn decode(&mut self, data: &[u8], pts: Option<Time>) -> Vec<SubtitleFrame> {
		let mut out = Vec::new();
		let mut at = 0;
		while let Some(&[kind, h, l]) = data.get(at..at + 3).and_then(|b| <&[u8; 3]>::try_from(b).ok())
		{
			let len = usize::from(u16::from_be_bytes([h, l]));
			let Some(body) = data.get(at + 3..at + 3 + len) else { break };
			match kind {
				PALETTE => self.palette(body),
				OBJECT => self.object(body),
				PRESENTATION => self.presentation(body, pts),
				WINDOW => {}
				END => out.push(self.display()),
				_ => {}
			}
			at += 3 + len;
		}
		out
	}

	fn presentation(&mut self, b: &[u8], pts: Option<Time>) {
		if b.len() < 11 {
			return;
		}
		let width = u16::from_be_bytes([b[0], b[1]]);
		let height = u16::from_be_bytes([b[2], b[3]]);
		let state = b[7];
		let palette = b[9];
		let count = usize::from(b[10]);
		// An epoch start resets everything defined before it.
		if state & 0x80 != 0 {
			self.objects.clear();
			self.palettes.clear();
		}
		let mut objects = Vec::with_capacity(count);
		let mut at = 11;
		for _ in 0..count {
			let Some(o) = b.get(at..at + 8) else { break };
			let flags = o[3];
			let mut p = Placement {
				object: u16::from_be_bytes([o[0], o[1]]),
				x: u16::from_be_bytes([o[4], o[5]]),
				y: u16::from_be_bytes([o[6], o[7]]),
				forced: flags & 0x40 != 0,
				crop: None,
			};
			at += 8;
			if flags & 0x80 != 0 {
				let Some(c) = b.get(at..at + 8) else { break };
				p.crop = Some((
					u16::from_be_bytes([c[0], c[1]]),
					u16::from_be_bytes([c[2], c[3]]),
					u16::from_be_bytes([c[4], c[5]]),
					u16::from_be_bytes([c[6], c[7]]),
				));
				at += 8;
			}
			objects.push(p);
		}
		self.presentation = Presentation { width, height, palette, objects, pts };
	}

	fn palette(&mut self, b: &[u8]) {
		let Some(&id) = b.first() else { return };
		// FFmpeg's choice: BT.709 for HD canvases, BT.601 up to 576 lines.
		let h = self.presentation.height;
		let matrix = if h == 0 || h > 576 { Matrix::Bt709 } else { Matrix::Bt601 };
		let palette = self.palettes.entry(id).or_insert_with(|| vec![[0; 4]; 256]);
		for e in b.get(2..).unwrap_or(&[]).chunks_exact(5) {
			let [r, g, bl] = ycbcr_to_rgb(e[1], e[3], e[2], matrix);
			palette[usize::from(e[0])] = [r, g, bl, e[4]];
		}
	}

	fn object(&mut self, b: &[u8]) {
		if b.len() < 4 {
			return;
		}
		let id = u16::from_be_bytes([b[0], b[1]]);
		let sequence = b[3];
		if sequence & 0x80 != 0 {
			// First fragment: 24-bit length (including the 4 size bytes),
			// width, height.
			let Some(h) = b.get(4..11) else { return };
			let expected =
				(usize::from(h[0]) << 16 | usize::from(h[1]) << 8 | usize::from(h[2])).saturating_sub(4);
			let width = u16::from_be_bytes([h[3], h[4]]);
			let height = u16::from_be_bytes([h[5], h[6]]);
			if usize::from(width) * usize::from(height) > MAX_OBJECT_PIXELS {
				self.objects.remove(&id);
				return;
			}
			let mut rle = Vec::with_capacity(expected.min(1 << 20));
			rle.extend_from_slice(&b[11..]);
			self.objects.insert(id, Object { width, height, rle, expected });
		} else if let Some(o) = self.objects.get_mut(&id) {
			if o.rle.len() < o.expected {
				o.rle.extend_from_slice(&b[4..]);
			}
		}
	}

	fn display(&mut self) -> SubtitleFrame {
		let p = &self.presentation;
		let palette = self.palettes.get(&p.palette).cloned().unwrap_or_else(|| vec![[0; 4]; 256]);
		let mut bitmaps = Vec::new();
		for place in &p.objects {
			let Some(object) = self.objects.get(&place.object) else { continue };
			let (w, h) = (usize::from(object.width), usize::from(object.height));
			let Some(pixels) = decode_rle(&object.rle, w, h) else { continue };
			let (mut x0, mut y0, mut cw, mut ch) = (0, 0, w, h);
			if let Some((cx, cy, cwid, chei)) = place.crop {
				x0 = usize::from(cx).min(w);
				y0 = usize::from(cy).min(h);
				cw = usize::from(cwid).min(w - x0);
				ch = usize::from(chei).min(h - y0);
			}
			let mut indices = Vec::with_capacity(cw * ch);
			for row in pixels.chunks_exact(w).skip(y0).take(ch) {
				indices.extend_from_slice(&row[x0..x0 + cw]);
			}
			bitmaps.push(SubtitleBitmap {
				x: u32::from(place.x),
				y: u32::from(place.y),
				width: cw as u32,
				height: ch as u32,
				indices,
				palette: palette.clone(),
				forced: place.forced,
			});
		}
		SubtitleFrame {
			pts: p.pts,
			duration: None,
			text: String::new(),
			markup: String::new(),
			format: SubtitleFormat::Bitmap,
			ass: None,
			bitmaps,
			canvas: (p.width > 0 && p.height > 0).then_some((u32::from(p.width), u32::from(p.height))),
		}
	}
}

/// Decodes PGS run-length data (FFmpeg `decode_rle`): a non-zero byte is
/// one pixel; `00` starts a code: `00 00` ends the line, `00 0L` / `00
/// 4L LL` are runs of colour 0 (6 / 14 bit length), `00 8L CC` / `00 CL LL
/// CC` runs of colour CC. `None` if the data overruns the picture.
pub fn decode_rle(rle: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
	let mut pixels = vec![0u8; width * height];
	let (mut at, mut filled, mut line) = (0usize, 0usize, 0usize);
	while at < rle.len() && line < height {
		let mut color = rle[at];
		at += 1;
		let mut run = 1usize;
		if color == 0 {
			let flags = *rle.get(at)?;
			at += 1;
			run = usize::from(flags & 0x3F);
			if flags & 0x40 != 0 {
				run = (run << 8) | usize::from(*rle.get(at)?);
				at += 1;
			}
			color = if flags & 0x80 != 0 {
				at += 1;
				*rle.get(at - 1)?
			} else {
				0
			};
		}
		if run > 0 {
			let end = filled.checked_add(run)?;
			if end > pixels.len() {
				return None;
			}
			pixels[filled..end].fill(color);
			filled = end;
		} else {
			// End of line: pad a short line with colour 0 (transparent).
			line += 1;
			filled = filled.max(line * width).min(pixels.len());
		}
	}
	Some(pixels)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Run-length codes a bitmap the way Blu-ray authoring tools do.
	pub(crate) fn encode_rle(pixels: &[u8], width: usize) -> Vec<u8> {
		let mut out = Vec::new();
		for row in pixels.chunks(width) {
			let mut i = 0;
			while i < row.len() {
				let c = row[i];
				let run = row[i..].iter().take(16383).take_while(|&&p| p == c).count();
				match (c, run) {
					(0, n) if n < 64 => out.extend_from_slice(&[0, n as u8]),
					(0, n) => out.extend_from_slice(&[0, 0x40 | (n >> 8) as u8, n as u8]),
					(c, n) if n < 3 => out.extend(std::iter::repeat_n(c, n)),
					(c, n) if n < 64 => out.extend_from_slice(&[0, 0x80 | n as u8, c]),
					(c, n) => out.extend_from_slice(&[0, 0xC0 | (n >> 8) as u8, n as u8, c]),
				}
				i += run;
			}
			out.extend_from_slice(&[0, 0]);
		}
		out
	}

	pub(crate) fn segment(kind: u8, body: &[u8]) -> Vec<u8> {
		let mut v = vec![kind];
		v.extend_from_slice(&(body.len() as u16).to_be_bytes());
		v.extend_from_slice(body);
		v
	}

	/// A display set: a 1920×1080 composition placing one object, a
	/// two-colour palette and the object itself.
	pub(crate) fn display_set(pixels: &[u8], w: u16, h: u16, x: u16, y: u16) -> Vec<u8> {
		let mut pcs = vec![0x07, 0x80, 0x04, 0x38, 0x10, 0x00, 0x01, 0x80, 0x00, 0x00, 0x01];
		pcs.extend_from_slice(&[0x00, 0x00, 0x00, 0x40]);
		pcs.extend_from_slice(&x.to_be_bytes());
		pcs.extend_from_slice(&y.to_be_bytes());
		let pds = [0x00, 0x00, 0x01, 235, 128, 128, 255, 0x02, 16, 128, 128, 128];
		let rle = encode_rle(pixels, usize::from(w));
		let mut ods = vec![0x00, 0x00, 0x00, 0xC0];
		ods.extend_from_slice(&((rle.len() + 4) as u32).to_be_bytes()[1..]);
		ods.extend_from_slice(&w.to_be_bytes());
		ods.extend_from_slice(&h.to_be_bytes());
		ods.extend_from_slice(&rle);
		[segment(PRESENTATION, &pcs), segment(PALETTE, &pds), segment(OBJECT, &ods), segment(END, &[])]
			.concat()
	}

	#[test]
	fn rle_round_trips() {
		let w = 300;
		let pixels: Vec<u8> =
			(0..w * 5).map(|i| if (i / 7) % 3 == 0 { 0 } else { ((i / 100) % 4) as u8 }).collect();
		assert_eq!(decode_rle(&encode_rle(&pixels, w), w, 5).unwrap(), pixels);
		assert!(decode_rle(&[0, 0x7F, 0xFF], 10, 1).is_none()); // overrun
	}

	#[test]
	fn decodes_a_display_set() {
		let pixels: Vec<u8> =
			(0..40 * 10).map(|i| u8::from(i % 40 > 9) + u8::from(i % 40 > 29)).collect();
		let mut dec = PgsDecoderState::new();
		let frames = dec.decode(
			&display_set(&pixels, 40, 10, 100, 900),
			Some(Time::new(9000, crate::core::TimeBase::new(1, 90_000))),
		);
		assert_eq!(frames.len(), 1);
		let f = &frames[0];
		assert_eq!(f.canvas, Some((1920, 1080)));
		assert_eq!(f.bitmaps.len(), 1);
		let b = &f.bitmaps[0];
		assert_eq!((b.x, b.y, b.width, b.height, b.forced), (100, 900, 40, 10, true));
		assert_eq!(b.indices, pixels);
		assert_eq!(b.palette[1], [255, 255, 255, 255]);
		assert_eq!(b.palette[2], [0, 0, 0, 128]);
		assert_eq!(b.palette[0][3], 0);
		// An empty composition clears the screen.
		let mut clear = vec![0x07, 0x80, 0x04, 0x38, 0x10, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00];
		clear.truncate(11);
		let frames = dec.decode(&[segment(PRESENTATION, &clear), segment(END, &[])].concat(), None);
		assert!(frames[0].bitmaps.is_empty());
	}

	#[test]
	fn fragmented_objects_and_hostile_input() {
		let pixels = vec![1u8; 64 * 4];
		let set = display_set(&pixels, 64, 4, 0, 0);
		// Feed one byte at a time and as one buffer: no panics either way.
		let mut dec = PgsDecoderState::new();
		for chunk in set.chunks(1) {
			dec.decode(chunk, None);
		}
		let mut dec = PgsDecoderState::new();
		for n in 0..set.len() {
			let mut bad = set.clone();
			bad[n] ^= 0xA5;
			dec.decode(&bad, None);
		}
	}
}
