//! DVD subpictures (VobSub, `dvd_subtitle`): FFmpeg's `dvdsubdec.c`.
//!
//! A subpicture unit (SPU) holds two run-length coded fields of 2-bit
//! pixels and a chain of display control sequences: when to show and hide
//! it (in units of 1024/90000 s after the packet's pts), its rectangle,
//! which 4 of the 16 palette entries the pixel values use, and their
//! alpha. The 16-colour palette comes from the stream's extradata (the
//! `.idx` header, Matroska `S_VOBSUB` CodecPrivate): `palette: rrggbb, ...`.
//! Without one, FFmpeg's greyscale guess is used. HD-DVD subpictures (8-bit
//! pixels, 4-byte offsets, a 256-entry Y'CbCr palette) are decoded too.
//!
//! SPUs larger than one packet (a `.sub` file splits them over PES
//! packets) are reassembled here, as in FFmpeg. The bitmap is cropped to
//! its non-transparent pixels.

use super::bitmap::{Matrix, ycbcr_to_rgb};
use crate::codecs::bitstream::BitReader;
use crate::core::{SubtitleBitmap, SubtitleFormat, SubtitleFrame, Time, TimeBase};

/// Largest SPU (its size field is 16 bits).
const MAX_SPU: usize = 0x10000;

#[derive(Debug, Clone)]
pub struct DvdSubDecoderState {
	palette: Option<[u32; 16]>,
	/// `size:` from the extradata: the canvas the positions refer to.
	canvas: Option<(u32, u32)>,
	colormap: [u8; 4],
	alpha: [u8; 256],
	/// A partial SPU waiting for the rest.
	buf: Vec<u8>,
	/// The timestamp of the first piece of `buf` (later pieces of a split
	/// SPU usually carry none).
	buf_pts: Option<Time>,
	extradata_read: bool,
}

impl Default for DvdSubDecoderState {
	fn default() -> Self {
		Self {
			palette: None,
			canvas: None,
			colormap: [0; 4],
			alpha: [0; 256],
			buf: Vec::new(),
			buf_pts: None,
			extradata_read: false,
		}
	}
}

/// What one SPU decoded to.
struct Spu {
	start_ms: u32,
	end_ms: u32,
	menu: bool,
	bitmap: SubtitleBitmap,
	used: [bool; 256],
}

/// FFmpeg `ff_dvdsub_parse_palette`: 16 hex colours separated by commas
/// or spaces.
pub fn parse_palette(s: &str) -> [u32; 16] {
	let mut out = [0u32; 16];
	let mut words = s.split(|c: char| c == ',' || c.is_whitespace()).filter(|w| !w.is_empty());
	for slot in &mut out {
		*slot = words.next().map_or(0, |w| {
			let hex: String = w.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
			u32::from_str_radix(&hex, 16).unwrap_or(0)
		});
	}
	out
}

impl DvdSubDecoderState {
	pub fn new() -> Self {
		Self::default()
	}

	/// Reads `palette:` and `size:` lines of an `.idx`-style header.
	pub fn set_extradata(&mut self, extradata: &[u8]) {
		self.extradata_read = true;
		let text = String::from_utf8_lossy(extradata);
		for line in text.split(['\n', '\r']) {
			if let Some(p) = line.strip_prefix("palette:") {
				self.palette = Some(parse_palette(p));
			} else if let Some(size) = line.strip_prefix("size:") {
				if let Some((w, h)) = size.trim().split_once('x')
					&& let (Ok(w), Ok(h)) = (w.trim().parse(), h.trim().parse())
				{
					self.canvas = Some((w, h));
				}
			}
		}
	}

	/// Decodes one packet; `extradata` is read on first use.
	pub fn decode(&mut self, data: &[u8], pts: Option<Time>, extradata: &[u8]) -> Vec<SubtitleFrame> {
		if !self.extradata_read {
			self.set_extradata(extradata);
		}
		let appended = !self.buf.is_empty();
		let pts = if appended { self.buf_pts.or(pts) } else { pts };
		if appended {
			if self.buf.len() + data.len() >= MAX_SPU {
				self.buf.clear();
				return Vec::new();
			}
			self.buf.extend_from_slice(data);
		}
		let packet = if appended { std::mem::take(&mut self.buf) } else { data.to_vec() };
		let spu = match self.spu(&packet) {
			Err(Incomplete) => {
				// Wait for the rest (FFmpeg's EAGAIN).
				if packet.len() < MAX_SPU {
					self.buf = packet;
					self.buf_pts = pts;
				}
				return Vec::new();
			}
			Ok(None) => return Vec::new(),
			Ok(Some(spu)) => spu,
		};
		let Some(bitmap) = (if spu.menu { Some(spu.bitmap) } else { crop(spu.bitmap, &spu.used) })
		else {
			return Vec::new();
		};
		let ms = TimeBase::new(1, 1000);
		let rebase = |t: Time| pts.and_then(|p| t.rescale(p.base())).unwrap_or(t);
		let start =
			pts.map(|p| p.checked_add(rebase(Time::new(u64::from(spu.start_ms), ms))).unwrap_or(p));
		let duration = (spu.end_ms > spu.start_ms)
			.then(|| rebase(Time::new(u64::from(spu.end_ms - spu.start_ms), ms)));
		vec![SubtitleFrame {
			pts: start,
			duration,
			text: String::new(),
			markup: String::new(),
			format: SubtitleFormat::Bitmap,
			ass: None,
			bitmaps: vec![bitmap],
			canvas: self.canvas,
		}]
	}

	/// `decode_dvd_subtitles`: `Ok(None)` for an SPU that shows nothing.
	fn spu(&mut self, buf: &[u8]) -> Result<Option<Spu>, Incomplete> {
		if buf.len() < 10 {
			return Ok(None);
		}
		let rb16 =
			|at: usize| buf.get(at..at + 2).map_or(0, |b| usize::from(u16::from_be_bytes([b[0], b[1]])));
		let rb32 = |at: usize| {
			buf.get(at..at + 4).map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
		};
		let big = rb16(0) == 0;
		let (offset_size, read) = if big { (4, true) } else { (2, false) };
		let read_offset = |at: usize| if read { rb32(at) } else { rb16(at) };
		let size = read_offset(if big { 2 } else { 0 });
		let mut cmd_pos = read_offset(if big { 6 } else { 2 });
		if cmd_pos + 2 + offset_size > buf.len() {
			return if cmd_pos > size { Ok(None) } else { Err(Incomplete) };
		}
		let mut result: Option<Spu> = None;
		let (mut start_ms, mut end_ms, mut menu) = (0u32, 0u32, false);
		let mut yuv_palette: Option<&[u8]> = None;
		while cmd_pos > 0 && cmd_pos + 2 + offset_size < buf.len() {
			let date = rb16(cmd_pos) as u32;
			let next_cmd_pos = read_offset(cmd_pos + 2);
			let mut pos = cmd_pos + 2 + offset_size;
			let (mut offset1, mut offset2): (Option<usize>, Option<usize>) = (None, None);
			let (mut x1, mut y1, mut x2, mut y2) = (0usize, 0usize, 0usize, 0usize);
			let mut is_8bit = false;
			while pos < buf.len() {
				let cmd = buf[pos];
				pos += 1;
				let left = buf.len() - pos;
				match cmd {
					0x00 => menu = true,
					0x01 => start_ms = (date << 10) / 90,
					0x02 => end_ms = (date << 10) / 90,
					0x03 | 0x04 => {
						if left < 2 {
							return Ok(None);
						}
						let v = [buf[pos + 1] & 0x0f, buf[pos + 1] >> 4, buf[pos] & 0x0f, buf[pos] >> 4];
						if cmd == 0x03 {
							self.colormap = v;
						} else {
							self.alpha[..4].copy_from_slice(&v);
						}
						pos += 2;
					}
					0x05 | 0x85 => {
						if left < 6 {
							return Ok(None);
						}
						let b = &buf[pos..pos + 6];
						x1 = (usize::from(b[0]) << 4) | usize::from(b[1] >> 4);
						x2 = (usize::from(b[1] & 0x0f) << 8) | usize::from(b[2]);
						y1 = (usize::from(b[3]) << 4) | usize::from(b[4] >> 4);
						y2 = (usize::from(b[4] & 0x0f) << 8) | usize::from(b[5]);
						is_8bit |= cmd & 0x80 != 0;
						pos += 6;
					}
					0x06 => {
						if left < 4 {
							return Ok(None);
						}
						(offset1, offset2) = (Some(rb16(pos)), Some(rb16(pos + 2)));
						pos += 4;
					}
					0x86 => {
						if left < 8 {
							return Ok(None);
						}
						(offset1, offset2) = (Some(rb32(pos)), Some(rb32(pos + 4)));
						pos += 8;
					}
					0x83 => {
						if left < 768 {
							return Ok(None);
						}
						yuv_palette = Some(&buf[pos..pos + 768]);
						pos += 768;
					}
					0x84 => {
						if left < 256 {
							return Ok(None);
						}
						for i in 0..256 {
							self.alpha[i] = 0xff - buf[pos + i];
						}
						pos += 256;
					}
					_ => break, // 0xFF ends the sequence; unknown commands too
				}
			}
			if offset1.is_some_and(|o| o >= buf.len()) || offset2.is_some_and(|o| o >= buf.len()) {
				return Ok(None);
			}
			if let (Some(o1), Some(o2)) = (offset1, offset2) {
				let w = (x2 + 1).saturating_sub(x1);
				let h = (y2 + 1).saturating_sub(y1);
				if w > 0 && h > 1 {
					let mut indices = vec![0u8; w * h];
					let mut used = [false; 256];
					// Top field on even rows, bottom field on odd ones.
					if decode_rle(&mut indices, w, h.div_ceil(2), 0, &mut used, &buf[o1..], is_8bit).is_none()
						|| decode_rle(&mut indices, w, h / 2, 1, &mut used, &buf[o2..], is_8bit).is_none()
					{
						return Ok(None);
					}
					let palette = if is_8bit {
						let Some(yuv) = yuv_palette else { return Ok(None) };
						(0..256)
							.map(|i| {
								let [r, g, b] =
									ycbcr_to_rgb(yuv[i * 3], yuv[i * 3 + 2], yuv[i * 3 + 1], Matrix::Bt601);
								[r, g, b, self.alpha[i]]
							})
							.collect()
					} else {
						self.guess_palette()
					};
					result = Some(Spu {
						start_ms: 0,
						end_ms: 0,
						menu: false,
						bitmap: SubtitleBitmap {
							x: x1 as u32,
							y: y1 as u32,
							width: w as u32,
							height: h as u32,
							indices,
							palette,
							forced: false,
						},
						used,
					});
				}
			}
			if next_cmd_pos <= cmd_pos {
				break;
			}
			cmd_pos = next_cmd_pos;
		}
		Ok(result.map(|mut s| {
			(s.start_ms, s.end_ms, s.menu) = (start_ms, end_ms, menu);
			s.bitmap.forced = menu;
			s
		}))
	}

	/// The 4 colours: from the palette, or FFmpeg's greyscale guess.
	fn guess_palette(&self) -> Vec<[u8; 4]> {
		let alpha = |i: usize| self.alpha[i] * 17;
		if let Some(pal) = &self.palette {
			return (0..4)
				.map(|i| {
					let c = pal[usize::from(self.colormap[i])];
					[(c >> 16) as u8, (c >> 8) as u8, c as u8, alpha(i)]
				})
				.collect();
		}
		const LEVELS: [[u8; 4]; 4] =
			[[0xff, 0, 0, 0], [0, 0xff, 0, 0], [0, 0x80, 0xff, 0], [0, 0x55, 0xaa, 0xff]];
		let mut out = vec![[0u8; 4]; 4];
		let mut used = [false; 16];
		let mut opaque = 0;
		for i in 0..4 {
			let c = usize::from(self.colormap[i]);
			if self.alpha[i] != 0 && !used[c] {
				used[c] = true;
				opaque += 1;
			}
		}
		if opaque == 0 {
			return out;
		}
		let mut first = [0usize; 16]; // colour -> 1 + first index using it
		let mut j = 0;
		for i in 0..4 {
			if self.alpha[i] == 0 {
				continue;
			}
			let c = usize::from(self.colormap[i]);
			if first[c] == 0 {
				let level = LEVELS[opaque - 1][j];
				// White (0xffffff) scaled by the level, `>> 8` as in FFmpeg.
				let v = ((0xff * u32::from(level)) >> 8) as u8;
				out[i] = [v, v, v, alpha(i)];
				first[c] = i + 1;
				j += 1;
			} else {
				let [r, g, b, _] = out[first[c] - 1];
				out[i] = [r, g, b, alpha(i)];
			}
		}
		out
	}
}

/// `EAGAIN`: the SPU continues in the next packet.
struct Incomplete;

/// One field: rows `field`, `field + 2`, ... of the `w`-wide bitmap.
fn decode_rle(
	out: &mut [u8],
	w: usize,
	h: usize,
	field: usize,
	used: &mut [bool; 256],
	data: &[u8],
	is_8bit: bool,
) -> Option<()> {
	if w == 0 || h == 0 {
		return None;
	}
	let mut r = BitReader::new(data);
	let bit_len = data.len() * 8;
	let (mut x, mut y) = (0usize, 0usize);
	loop {
		if r.pos() > bit_len {
			return None;
		}
		let (len, color) = if is_8bit {
			let has_run = r.bit();
			let wide = r.bit();
			let color = r.bits(if wide { 8 } else { 2 }) as u8;
			let len = if !has_run {
				1
			} else if r.bit() {
				match r.bits(7) {
					0 => usize::MAX,
					n => n as usize + 9,
				}
			} else {
				r.bits(3) as usize + 2
			};
			(len, color)
		} else {
			let mut v = 0u32;
			let mut t = 1u32;
			while v < t && t <= 0x40 {
				v = (v << 4) | r.bits(4);
				t <<= 2;
			}
			let color = (v & 3) as u8;
			(if v < 4 { usize::MAX } else { (v >> 2) as usize }, color)
		};
		if len != usize::MAX && len > w - x {
			return None;
		}
		let len = len.min(w - x);
		let row = (y * 2 + field) * w;
		out[row + x..row + x + len].fill(color);
		used[usize::from(color)] = true;
		x += len;
		if x >= w {
			y += 1;
			if y >= h {
				return Some(());
			}
			x = 0;
			r.align();
		}
	}
}

/// `find_smallest_bounding_rectangle`: crops to the pixels whose colour
/// isn't transparent; `None` when nothing visible is used.
fn crop(b: SubtitleBitmap, used: &[bool; 256]) -> Option<SubtitleBitmap> {
	let (w, h) = (b.width as usize, b.height as usize);
	let transp: Vec<bool> = (0..256).map(|i| b.palette.get(i).is_none_or(|c| c[3] == 0)).collect();
	if (0..b.palette.len()).all(|i| transp[i] || !used[i]) {
		return None;
	}
	let px = |x: usize, y: usize| transp[usize::from(b.indices[y * w + x])];
	let row_clear = |y: usize| (0..w).all(|x| px(x, y));
	let col_clear = |x: usize| (0..h).all(|y| px(x, y));
	let mut y1 = 0;
	while y1 < h && row_clear(y1) {
		y1 += 1;
	}
	if y1 == h {
		return None;
	}
	let mut y2 = h - 1;
	while y2 > 0 && row_clear(y2) {
		y2 -= 1;
	}
	let mut x1 = 0;
	while x1 < w - 1 && col_clear(x1) {
		x1 += 1;
	}
	let mut x2 = w - 1;
	while x2 > 0 && col_clear(x2) {
		x2 -= 1;
	}
	let (cw, ch) = (x2 + 1 - x1, y2 + 1 - y1);
	let mut indices = Vec::with_capacity(cw * ch);
	for y in y1..=y2 {
		indices.extend_from_slice(&b.indices[y * w + x1..y * w + x2 + 1]);
	}
	Some(SubtitleBitmap {
		x: b.x + x1 as u32,
		y: b.y + y1 as u32,
		width: cw as u32,
		height: ch as u32,
		indices,
		..b
	})
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn palette_line() {
		let p = parse_palette(" 000000, ffffff,808080 ff0000");
		assert_eq!(&p[..5], &[0, 0xffffff, 0x808080, 0xff0000, 0]);
	}

	/// A 4x2 SPU: colour 1 everywhere, shown at once and hidden 90 units
	/// later; split in two packets, the second without a timestamp (as in
	/// a `.sub` or VOB, where only the first PES of an SPU has one).
	#[test]
	fn split_spu_keeps_the_first_timestamp() {
		let mut spu = vec![0, 0, 0, 0];
		// Field lines: run 4 of colour 1 (8-bit code 0x11), byte aligned.
		spu.extend_from_slice(&[0x11, 0x11]);
		// Unused bytes, so the control sequence is in the second piece.
		spu.extend_from_slice(&[0; 20]);
		let ctrl = spu.len();
		let next = ctrl + 4 + 20;
		spu.extend_from_slice(&[0, 0, (next >> 8) as u8, next as u8]);
		spu.extend_from_slice(&[0x03, 0x00, 0x10, 0x04, 0x00, 0xf0]);
		spu.extend_from_slice(&[0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x01]);
		spu.extend_from_slice(&[0x06, 0x00, 0x04, 0x00, 0x05, 0x01, 0xff]);
		spu.extend_from_slice(&[0, 90, (next >> 8) as u8, next as u8, 0x02, 0xff]);
		let len = spu.len();
		spu[..4].copy_from_slice(&[(len >> 8) as u8, len as u8, (ctrl >> 8) as u8, ctrl as u8]);
		let mut d = DvdSubDecoderState::new();
		let header = b"size: 720x480\npalette: 000000, ff0000\n";
		let pts = Time::new(90_000, TimeBase::new(1, 90_000));
		assert!(d.decode(&spu[..12], Some(pts), header).is_empty());
		let frames = d.decode(&spu[12..], None, header);
		assert_eq!(frames.len(), 1);
		let f = &frames[0];
		assert_eq!(f.pts, Some(pts));
		assert_eq!(f.duration.map(|t| t.ticks()), Some(90 * 1024));
		assert_eq!(f.canvas, Some((720, 480)));
		let b = &f.bitmaps[0];
		assert_eq!((b.width, b.height), (4, 2));
		assert_eq!(b.to_rgba()[..4], [0xff, 0, 0, 0xff]);
	}
}
