//! DVB subtitles (`dvb_subtitle`, ETSI EN 300 743): the bitmap subtitles
//! of DVB broadcasts, carried in MPEG-TS PES packets.
//!
//! A PES payload is `0x20 0x00` (data identifier, stream id) then segments
//! (`0x0F`, type, page id, 16-bit length, data):
//!
//! * page composition — time-out, version, state, the regions shown and
//!   where;
//! * region composition — size, depth (2/4/8 bits), CLUT, background, and
//!   the objects drawn into it;
//! * CLUT definition — Y'CbCr + transparency per entry for 2/4/8-bit
//!   regions;
//! * object data — run-length coded pixel strings for the top and bottom
//!   fields, with optional 2→4/2→8/4→8 bit map tables;
//! * display definition — the canvas size (720×576 when absent);
//! * end of display set — the page is output.
//!
//! Regions, objects and CLUTs persist until a page in "acquisition point"
//! or "mode change" state resets them. Each displayed region is one
//! bitmap; a page without regions clears the screen. The page time-out
//! becomes the frame's duration.
//!
//! Differences from FFmpeg (`libavcodec/dvbsubdec.c`): non-modifying
//! colour pixels leave the region's pixel as it was (FFmpeg's 2/4/8-bit
//! string readers skip writing but forget to advance); a region with the
//! default CLUT keeps the spec's default colours (FFmpeg guesses a palette
//! from the picture); character-coded objects are ignored, as in FFmpeg.

use std::collections::HashMap;

use super::bitmap::{Matrix, ycbcr_to_rgb};
use crate::codecs::bitstream::BitReader;
use crate::core::{SubtitleBitmap, SubtitleFormat, SubtitleFrame, Time, TimeBase};

const PAGE: u8 = 0x10;
const REGION: u8 = 0x11;
const CLUT: u8 = 0x12;
const OBJECT: u8 = 0x13;
const DISPLAY_DEFINITION: u8 = 0x14;
const END_OF_DISPLAY_SET: u8 = 0x80;

/// Largest region accepted (FFmpeg's bound: 320 KiB × 8 / 2 pixels).
const MAX_REGION_PIXELS: usize = 320 * 1024 * 8 / 2;

#[derive(Debug, Clone)]
struct Clut {
	version: Option<u8>,
	c4: [[u8; 4]; 4],
	c16: [[u8; 4]; 16],
	c256: Vec<[u8; 4]>,
}

impl Clut {
	/// The default CLUTs of EN 300 743 §10 (FFmpeg `init_default_clut`).
	fn default_cluts() -> Self {
		let rgba = |r: u8, g: u8, b: u8, a: u8| [r, g, b, a];
		let mut c4 = [[0u8; 4]; 4];
		c4[1] = rgba(255, 255, 255, 255);
		c4[2] = rgba(0, 0, 0, 255);
		c4[3] = rgba(127, 127, 127, 255);
		let mut c16 = [[0u8; 4]; 16];
		for (i, c) in c16.iter_mut().enumerate().skip(1) {
			let v = if i < 8 { 255 } else { 127 };
			*c = rgba(
				if i & 1 != 0 { v } else { 0 },
				if i & 2 != 0 { v } else { 0 },
				if i & 4 != 0 { v } else { 0 },
				255,
			);
		}
		let mut c256 = vec![[0u8; 4]; 256];
		for (i, c) in c256.iter_mut().enumerate().skip(1) {
			let bit = |m: usize, v: u8| if i & m != 0 { v } else { 0 };
			*c = if i < 8 {
				rgba(bit(1, 255), bit(2, 255), bit(4, 255), 63)
			} else {
				match i & 0x88 {
					0x00 => rgba(
						bit(1, 85) + bit(0x10, 170),
						bit(2, 85) + bit(0x20, 170),
						bit(4, 85) + bit(0x40, 170),
						255,
					),
					0x08 => rgba(
						bit(1, 85) + bit(0x10, 170),
						bit(2, 85) + bit(0x20, 170),
						bit(4, 85) + bit(0x40, 170),
						127,
					),
					0x80 => rgba(
						127 + bit(1, 43) + bit(0x10, 85),
						127 + bit(2, 43) + bit(0x20, 85),
						127 + bit(4, 43) + bit(0x40, 85),
						255,
					),
					_ => rgba(
						bit(1, 43) + bit(0x10, 85),
						bit(2, 43) + bit(0x20, 85),
						bit(4, 43) + bit(0x40, 85),
						255,
					),
				}
			};
		}
		Self { version: None, c4, c16, c256 }
	}

	fn table(&self, depth: u8) -> Vec<[u8; 4]> {
		match depth {
			2 => self.c4.to_vec(),
			8 => self.c256.clone(),
			_ => self.c16.to_vec(),
		}
	}
}

#[derive(Debug, Clone)]
struct ObjectPlacement {
	object: u16,
	x: usize,
	y: usize,
}

#[derive(Debug, Clone)]
struct Region {
	width: usize,
	height: usize,
	/// Bits per pixel: 2, 4 or 8.
	depth: u8,
	clut: u8,
	pixels: Vec<u8>,
	objects: Vec<ObjectPlacement>,
	/// Object data was drawn into it (only those are shown).
	dirty: bool,
}

/// DVB subtitle decoder state.
#[derive(Debug, Clone)]
pub struct DvbDecoderState {
	cluts: HashMap<u8, Clut>,
	regions: HashMap<u8, Region>,
	/// `(region, x, y)` of the current page.
	page: Vec<(u8, u32, u32)>,
	page_version: Option<u8>,
	time_out: u8,
	/// Display window `(x, y, width, height)`.
	display: Option<(u32, u32, u32, u32)>,
	display_version: Option<u8>,
	default_clut: Clut,
}

impl Default for DvbDecoderState {
	fn default() -> Self {
		Self::new()
	}
}

impl DvbDecoderState {
	pub fn new() -> Self {
		Self {
			cluts: HashMap::new(),
			regions: HashMap::new(),
			page: Vec::new(),
			page_version: None,
			time_out: 0,
			display: None,
			display_version: None,
			default_clut: Clut::default_cluts(),
		}
	}

	/// Decodes one PES payload (with or without its `0x20 0x00` header).
	/// Returns the page if the payload completes a display set.
	pub fn decode(&mut self, data: &[u8], pts: Option<Time>) -> Vec<SubtitleFrame> {
		let mut data = data;
		if data.starts_with(&[0x20, 0x00]) {
			data = &data[2..];
		}
		let mut out = Vec::new();
		// Page, region, CLUT and object segments seen: some streams send no
		// end-of-display-set segment, FFmpeg outputs once it has all four.
		let mut seen = 0u8;
		let mut shown = false;
		let mut at = 0;
		while data.len() >= at + 6 && data[at] == 0x0F {
			let kind = data[at + 1];
			let len = usize::from(u16::from_be_bytes([data[at + 4], data[at + 5]]));
			let Some(body) = data.get(at + 6..at + 6 + len) else { break };
			match kind {
				PAGE => {
					self.page_segment(body);
					seen |= 1;
				}
				REGION => {
					self.region_segment(body);
					seen |= 2;
				}
				CLUT => {
					self.clut_segment(body);
					seen |= 4;
				}
				OBJECT => {
					self.object_segment(body);
					seen |= 8;
				}
				DISPLAY_DEFINITION => self.display_definition(body),
				END_OF_DISPLAY_SET => {
					out.push(self.page_frame(pts));
					shown = true;
				}
				_ => {}
			}
			at += 6 + len;
		}
		if seen == 15 && !shown {
			out.push(self.page_frame(pts));
		}
		out
	}

	fn page_segment(&mut self, b: &[u8]) {
		if b.len() < 2 {
			return;
		}
		let version = b[1] >> 4;
		if self.page_version == Some(version) {
			return;
		}
		self.page_version = Some(version);
		self.time_out = b[0];
		let state = (b[1] >> 2) & 3;
		// Acquisition point or mode change: everything is redefined.
		if state == 1 || state == 2 {
			self.regions.clear();
			self.cluts.clear();
		}
		self.page.clear();
		for r in b[2..].chunks_exact(6) {
			let id = r[0];
			if self.page.iter().any(|&(i, _, _)| i == id) {
				break;
			}
			self.page.push((
				id,
				u32::from(u16::from_be_bytes([r[2], r[3]])),
				u32::from(u16::from_be_bytes([r[4], r[5]])),
			));
		}
	}

	fn region_segment(&mut self, b: &[u8]) {
		if b.len() < 10 {
			return;
		}
		let id = b[0];
		let mut fill = (b[1] >> 3) & 1 != 0;
		let width = usize::from(u16::from_be_bytes([b[2], b[3]]));
		let height = usize::from(u16::from_be_bytes([b[4], b[5]]));
		if width * height > MAX_REGION_PIXELS {
			self.regions.remove(&id);
			return;
		}
		let depth = match 1u8 << ((b[6] >> 2) & 7) {
			d @ (2 | 4 | 8) => d,
			_ => 4,
		};
		let clut = b[7];
		let background = match depth {
			8 => b[8],
			4 => b[9] >> 4,
			_ => (b[9] >> 2) & 3,
		};
		let region = self.regions.entry(id).or_insert_with(|| Region {
			width: 0,
			height: 0,
			depth,
			clut,
			pixels: Vec::new(),
			objects: Vec::new(),
			dirty: false,
		});
		if region.pixels.len() != width * height {
			region.pixels = vec![0; width * height];
			region.dirty = false;
			fill = true;
		}
		region.width = width;
		region.height = height;
		region.depth = depth;
		region.clut = clut;
		if fill {
			region.pixels.fill(background);
		}
		region.objects.clear();
		let mut at = 10;
		while at + 6 <= b.len() {
			let object = u16::from_be_bytes([b[at], b[at + 1]]);
			let kind = b[at + 2] >> 6;
			let x = usize::from(u16::from_be_bytes([b[at + 2], b[at + 3]]) & 0xFFF);
			let y = usize::from(u16::from_be_bytes([b[at + 4], b[at + 5]]) & 0xFFF);
			at += 6;
			if kind == 1 || kind == 2 {
				at += 2; // foreground / background pixel codes
			}
			if x >= width || y >= height {
				break;
			}
			region.objects.push(ObjectPlacement { object, x, y });
		}
	}

	fn clut_segment(&mut self, b: &[u8]) {
		if b.len() < 2 {
			return;
		}
		let id = b[0];
		let version = b[1] >> 4;
		let clut = self.cluts.entry(id).or_insert_with(|| {
			let mut c = self.default_clut.clone();
			c.version = None;
			c
		});
		if clut.version == Some(version) {
			return;
		}
		clut.version = Some(version);
		let mut at = 2;
		while at + 4 <= b.len() {
			let entry = usize::from(b[at]);
			let flags = b[at + 1];
			let (y, cr, cb, t) = if flags & 1 != 0 {
				let v =
					(b[at + 2], b[at + 3], b[at + 4.min(b.len() - at - 1)], *b.get(at + 5).unwrap_or(&0));
				at += 6;
				v
			} else {
				let (p, q) = (b[at + 2], b[at + 3]);
				at += 4;
				(p & 0xFC, ((p & 3) << 6) | ((q >> 2) & 0x30), (q << 2) & 0xF0, (q << 6) & 0xC0)
			};
			// Y = 0 is fully transparent.
			let t = if y == 0 { 0xFF } else { t };
			let [r, g, bl] = ycbcr_to_rgb(y, cb, cr, Matrix::Bt601);
			let rgba = [r, g, bl, 255 - t];
			if flags & 0x80 != 0 && entry < 4 {
				clut.c4[entry] = rgba;
			} else if flags & 0x40 != 0 && entry < 16 {
				clut.c16[entry] = rgba;
			} else if flags & 0x20 != 0 {
				clut.c256[entry] = rgba;
			}
		}
	}

	fn object_segment(&mut self, b: &[u8]) {
		if b.len() < 3 {
			return;
		}
		let id = u16::from_be_bytes([b[0], b[1]]);
		let coding = (b[2] >> 2) & 3;
		let non_modifying = (b[2] >> 1) & 1 != 0;
		if coding != 0 || b.len() < 7 {
			return; // character strings / progressive coding: not supported
		}
		let top_len = usize::from(u16::from_be_bytes([b[3], b[4]]));
		let bottom_len = usize::from(u16::from_be_bytes([b[5], b[6]]));
		let Some(top) = b.get(7..7 + top_len) else { return };
		// No bottom field data: the top field's lines are repeated.
		let bottom = if bottom_len > 0 {
			let Some(bottom) = b.get(7 + top_len..7 + top_len + bottom_len) else { return };
			bottom
		} else {
			top
		};
		for region in self.regions.values_mut() {
			for place in region.objects.clone().iter().filter(|p| p.object == id) {
				draw_field(region, place, top, 0, non_modifying);
				draw_field(region, place, bottom, 1, non_modifying);
			}
		}
	}

	fn display_definition(&mut self, b: &[u8]) {
		if b.len() < 5 {
			return;
		}
		let version = b[0] >> 4;
		if self.display_version == Some(version) {
			return;
		}
		self.display_version = Some(version);
		let w = u32::from(u16::from_be_bytes([b[1], b[2]])) + 1;
		let h = u32::from(u16::from_be_bytes([b[3], b[4]])) + 1;
		let mut window = (0, 0, w, h);
		if b[0] & 0x08 != 0 && b.len() >= 13 {
			let x0 = u32::from(u16::from_be_bytes([b[5], b[6]]));
			let x1 = u32::from(u16::from_be_bytes([b[7], b[8]]));
			let y0 = u32::from(u16::from_be_bytes([b[9], b[10]]));
			let y1 = u32::from(u16::from_be_bytes([b[11], b[12]]));
			window = (x0, y0, x1.saturating_sub(x0) + 1, y1.saturating_sub(y0) + 1);
		}
		self.display = Some(window);
	}

	fn page_frame(&mut self, pts: Option<Time>) -> SubtitleFrame {
		let (ox, oy, w, h) = self.display.unwrap_or((0, 0, 720, 576));
		let mut bitmaps = Vec::new();
		for &(id, x, y) in &self.page {
			let Some(region) = self.regions.get(&id) else { continue };
			if !region.dirty {
				continue;
			}
			let clut = self.cluts.get(&region.clut).unwrap_or(&self.default_clut);
			bitmaps.push(SubtitleBitmap {
				x: x + ox,
				y: y + oy,
				width: region.width as u32,
				height: region.height as u32,
				indices: region.pixels.clone(),
				palette: clut.table(region.depth),
				forced: false,
			});
		}
		let canvas = match self.display {
			Some(_) => (ox + w, oy + h),
			None => (720, 576),
		};
		SubtitleFrame {
			pts,
			duration: (self.time_out > 0)
				.then(|| Time::new(u64::from(self.time_out), TimeBase::new(1, 1))),
			text: String::new(),
			markup: String::new(),
			format: SubtitleFormat::Bitmap,
			ass: None,
			bitmaps,
			canvas: Some(canvas),
		}
	}
}

/// Draws one field (`parity` 0 top, 1 bottom) of an object's pixel data
/// into `region`: every other line from the object's position.
fn draw_field(
	region: &mut Region,
	place: &ObjectPlacement,
	data: &[u8],
	parity: usize,
	non_modifying: bool,
) {
	let mut map2to4 = [0x0u8, 0x7, 0x8, 0xF];
	let mut map2to8 = [0x00u8, 0x77, 0x88, 0xFF];
	let mut map4to8: [u8; 16] = std::array::from_fn(|i| (i * 0x11) as u8);
	let (width, height) = (region.width, region.height);
	let mut x = place.x;
	let mut y = place.y + parity;
	let mut at = 0;
	while at < data.len() {
		if (data[at] != 0xF0 && x >= width) || y >= height {
			return;
		}
		let kind = data[at];
		at += 1;
		let row = &mut region.pixels[y * width..(y + 1) * width];
		match kind {
			0x10 => {
				let map: Option<&[u8]> = match region.depth {
					8 => Some(&map2to8),
					4 => Some(&map2to4),
					_ => None,
				};
				let (nx, used) = pixel_string(row, x, &data[at..], 2, non_modifying, map);
				(x, at) = (nx, at + used);
				region.dirty = true;
			}
			0x11 => {
				if region.depth < 4 {
					return;
				}
				let map: Option<&[u8]> = if region.depth == 8 { Some(&map4to8) } else { None };
				let (nx, used) = pixel_string(row, x, &data[at..], 4, non_modifying, map);
				(x, at) = (nx, at + used);
				region.dirty = true;
			}
			0x12 => {
				if region.depth < 8 {
					return;
				}
				let (nx, used) = pixel_string(row, x, &data[at..], 8, non_modifying, None);
				(x, at) = (nx, at + used);
				region.dirty = true;
			}
			0x20 => {
				let Some(m) = data.get(at..at + 2) else { return };
				map2to4 = [m[0] >> 4, m[0] & 15, m[1] >> 4, m[1] & 15];
				at += 2;
			}
			0x21 => {
				let Some(m) = data.get(at..at + 4) else { return };
				map2to8.copy_from_slice(m);
				at += 4;
			}
			0x22 => {
				let Some(m) = data.get(at..at + 16) else { return };
				map4to8.copy_from_slice(m);
				at += 16;
			}
			0xF0 => {
				x = place.x;
				y += 2;
			}
			_ => {}
		}
	}
}

/// Decodes one 2-, 4- or 8-bit pixel code string (EN 300 743 §7.2.5.2)
/// into `row` from column `x`. Returns the next column and the bytes used.
fn pixel_string(
	row: &mut [u8],
	mut x: usize,
	data: &[u8],
	bits: u32,
	non_modifying: bool,
	map: Option<&[u8]>,
) -> (usize, usize) {
	let width = row.len();
	let mut put = |x: &mut usize, run: usize, code: u32| {
		// A non-modifying colour leaves the pixels as they are.
		if !(non_modifying && code == 1) {
			let v = map.and_then(|m| m.get(code as usize).copied()).unwrap_or(code as u8);
			let end = (*x + run).min(width);
			if *x < end {
				row[*x..end].fill(v);
			}
		}
		*x += run;
	};
	if bits == 8 {
		let mut at = 0;
		while at < data.len() && x < width {
			let code = data[at];
			at += 1;
			if code != 0 {
				put(&mut x, 1, u32::from(code));
				continue;
			}
			let Some(&flag) = data.get(at) else { break };
			at += 1;
			let run = usize::from(flag & 0x7F);
			if flag & 0x80 == 0 {
				if run == 0 {
					return (x, at);
				}
				put(&mut x, run, 0);
			} else {
				let Some(&c) = data.get(at) else { break };
				at += 1;
				put(&mut x, run, u32::from(c));
			}
		}
		// Past the line end: skip to the end-of-string code.
		return (x, (at + 1).min(data.len()));
	}

	let mut bs = BitReader::new(data);
	let end_bits = data.len() * 8;
	while bs.pos() < end_bits && x < width {
		let code = bs.bits(bits);
		if code != 0 {
			put(&mut x, 1, code);
			continue;
		}
		if bits == 2 {
			if bs.bit() {
				let run = bs.bits(3) as usize + 3;
				let c = bs.bits(2);
				put(&mut x, run, c);
			} else if bs.bit() {
				put(&mut x, 1, 0);
			} else {
				match bs.bits(2) {
					0 => return (x, bs.pos().div_ceil(8)),
					1 => put(&mut x, 2, 0),
					2 => {
						let run = bs.bits(4) as usize + 12;
						let c = bs.bits(2);
						put(&mut x, run, c);
					}
					_ => {
						let run = bs.bits(8) as usize + 29;
						let c = bs.bits(2);
						put(&mut x, run, c);
					}
				}
			}
		} else if !bs.bit() {
			let run = bs.bits(3) as usize;
			if run == 0 {
				return (x, bs.pos().div_ceil(8));
			}
			put(&mut x, run + 2, 0);
		} else if !bs.bit() {
			let run = bs.bits(2) as usize + 4;
			let c = bs.bits(4);
			put(&mut x, run, c);
		} else {
			match bs.bits(2) {
				0 => put(&mut x, 1, 0),
				1 => put(&mut x, 2, 0),
				2 => {
					let run = bs.bits(4) as usize + 9;
					let c = bs.bits(4);
					put(&mut x, run, c);
				}
				_ => {
					let run = bs.bits(8) as usize + 25;
					let c = bs.bits(4);
					put(&mut x, run, c);
				}
			}
		}
	}
	// The line is full: the end-of-string code (all zero bits) follows.
	bs.skip(if bits == 2 { 6 } else { 8 });
	(x, bs.pos().div_ceil(8).min(data.len()))
}

#[cfg(test)]
mod tests {
	use super::*;

	fn seg(kind: u8, body: &[u8]) -> Vec<u8> {
		let mut v = vec![0x0F, kind, 0x00, 0x01];
		v.extend_from_slice(&(body.len() as u16).to_be_bytes());
		v.extend_from_slice(body);
		v
	}

	#[test]
	fn default_cluts_match_the_specification() {
		let c = Clut::default_cluts();
		assert_eq!(c.c4[1], [255, 255, 255, 255]);
		assert_eq!(c.c16[9], [127, 0, 0, 255]);
		assert_eq!(c.c256[3], [255, 255, 0, 63]);
		assert_eq!(c.c256[0x88 | 0x11], [128, 0, 0, 255]);
	}

	#[test]
	fn decodes_a_4bit_page() {
		// 8×2 region at (100, 400) on a 4-bit CLUT: one white run, one
		// transparent run per line.
		let page = [5, 0x04 | (1 << 2), 7, 0, 0, 100, 1, 144];
		let region = [7, 0x08, 0, 8, 0, 2, 2 << 2, 3, 0, 0, 0, 1, 0, 0, 0, 0];
		// CLUT 3: entry 1 = white, 4-bit, full range.
		let clut = [3, 0x00, 1, 0x40 | 1, 235, 128, 128, 0];
		// 4-bit string: 00 1 0 LL CCCC (run 4..7 of colour), end code 0000 0 000.
		let line = [0x11, 0b0000_1000, 0b0001_0000, 0b1000_0000, 0b0000_0000, 0xF0];
		let mut object = vec![0x00, 0x01, 0x00];
		object.extend_from_slice(&(line.len() as u16).to_be_bytes());
		object.extend_from_slice(&0u16.to_be_bytes());
		object.extend_from_slice(&line);
		let pes = [
			vec![0x20, 0x00],
			seg(PAGE, &page),
			seg(REGION, &region),
			seg(CLUT, &clut),
			seg(OBJECT, &object),
			seg(END_OF_DISPLAY_SET, &[]),
			vec![0xFF],
		]
		.concat();
		let mut dec = DvbDecoderState::new();
		let frames = dec.decode(&pes, None);
		assert_eq!(frames.len(), 1);
		let f = &frames[0];
		assert_eq!(f.duration.map(|d| d.as_seconds()), Some(5.0));
		assert_eq!(f.canvas, Some((720, 576)));
		let b = &f.bitmaps[0];
		assert_eq!((b.x, b.y, b.width, b.height), (100, 400, 8, 2));
		// Top line: 4 × colour 1, then 4 × colour 0; the bottom field repeats it.
		assert_eq!(&b.indices[..8], &[1, 1, 1, 1, 0, 0, 0, 0]);
		assert_eq!(&b.indices[8..], &[1, 1, 1, 1, 0, 0, 0, 0]);
		assert_eq!(b.palette[1], [255, 255, 255, 255]);
		assert_eq!(b.palette.len(), 16);
	}

	#[test]
	fn hostile_input_does_not_panic() {
		let mut dec = DvbDecoderState::new();
		let mut seed = 1u32;
		for _ in 0..2000 {
			let len = (seed % 200) as usize;
			let data: Vec<u8> = (0..len)
				.map(|i| {
					seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
					if i % 9 == 0 { 0x0F } else { (seed >> 24) as u8 }
				})
				.collect();
			dec.decode(&data, None);
		}
	}
}
