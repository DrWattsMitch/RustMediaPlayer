//! JPEG decoding (ITU-T T.81 / JFIF): baseline, extended sequential and
//! progressive Huffman-coded 8-bit images, with restart intervals, any
//! sampling factors, greyscale, Y'CbCr, RGB (Adobe transform 0) and CMYK /
//! YCCK (Adobe). Motion JPEG frames without Huffman tables get the
//! standard ones (T.81 Annex K.3), as FFmpeg's `mjpeg` decoder does.
//!
//! The inverse DCT is FFmpeg's simple IDCT ([`crate::codecs::mpeg2::idct`])
//! with the DC predictor starting at 1024 (the +128 level shift), FFmpeg's
//! `mjpegdec.c` arrangement, so planes match FFmpeg's `yuvj*`/`gray` output.
//!
//! Output: Y'CbCr images whose sampling is 4:2:0, 4:2:2, 4:4:4 or 4:1:1
//! keep their planes (full-range "yuvj" samples); other samplings are
//! upsampled to 4:4:4; RGB and CMYK images become `rgb24`. Not supported:
//! arithmetic coding, lossless and hierarchical JPEG, 12-bit samples
//! (rare outside medical imaging).

use super::{Image, ImageFormat};
use crate::codecs::mpeg2::idct;

pub type Error = &'static str;

/// Largest image accepted, in pixels.
const MAX_PIXELS: u64 = 1 << 28;

/// Zigzag position → natural (raster) index, plus 16 guard entries.
const NATURAL: [usize; 80] = [
	0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
	13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
	45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
	63, 63, 63, 63, 63,
];

// Standard Huffman tables (T.81 K.3), FFmpeg's `jpegtabs.h`.
const STD_DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const STD_DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const STD_DC_VALUES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const STD_AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
const STD_AC_LUMA_VALUES: [u8; 162] = [
	0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
	0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
	0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
	0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
	0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
	0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
	0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
	0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
	0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
	0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
];
const STD_AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const STD_AC_CHROMA_VALUES: [u8; 162] = [
	0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
	0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
	0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
	0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
	0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
	0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
	0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
	0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
	0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
	0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
	0xf9, 0xfa,
];

const FAST_BITS: u32 = 9;

/// A Huffman table: a 9-bit lookup for short codes, canonical decoding
/// (`maxcode`/`valptr`, T.81 F.2.2.3) for the rest.
#[derive(Clone)]
struct Huffman {
	/// `len << 8 | value`, 0 for codes longer than [`FAST_BITS`].
	fast: Vec<u16>,
	maxcode: [i32; 18],
	valptr: [i32; 17],
	mincode: [i32; 17],
	values: Vec<u8>,
}

impl Huffman {
	fn new(bits: &[u8; 16], values: &[u8]) -> Result<Self, Error> {
		let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
		if total > 256 || total > values.len() {
			return Err("jpeg: bad huffman table");
		}
		let mut fast = vec![0u16; 1 << FAST_BITS];
		let (mut maxcode, mut valptr, mut mincode) = ([-1i32; 18], [0i32; 17], [0i32; 17]);
		let (mut code, mut k) = (0i32, 0usize);
		for len in 1..=16usize {
			let n = usize::from(bits[len - 1]);
			valptr[len] = k as i32;
			mincode[len] = code;
			for _ in 0..n {
				// Checked before the code is used: an over-subscribed length
				// would index past the fast table.
				if code >= 1 << len {
					return Err("jpeg: over-subscribed huffman table");
				}
				if len as u32 <= FAST_BITS {
					let shift = FAST_BITS - len as u32;
					let first = (code as usize) << shift;
					for slot in &mut fast[first..first + (1 << shift)] {
						*slot = ((len as u16) << 8) | u16::from(values[k]);
					}
				}
				code += 1;
				k += 1;
			}
			maxcode[len] = if n > 0 { code - 1 } else { -1 };
			code <<= 1;
		}
		maxcode[17] = i32::MAX;
		Ok(Self { fast, maxcode, valptr, mincode, values: values[..total].to_vec() })
	}
}

/// Reads entropy-coded data: removes `FF 00` stuffing and stops at a
/// marker (reads past it return zeros).
struct Bits<'a> {
	data: &'a [u8],
	pos: usize,
	buf: u64,
	count: u32,
	marker: bool,
}

impl<'a> Bits<'a> {
	fn new(data: &'a [u8], pos: usize) -> Self {
		Self { data, pos, buf: 0, count: 0, marker: false }
	}

	#[inline]
	fn fill(&mut self) {
		while self.count <= 56 {
			let mut byte = 0u8;
			if !self.marker {
				match self.data.get(self.pos) {
					Some(&0xFF) => match self.data.get(self.pos + 1) {
						Some(0x00) => {
							byte = 0xFF;
							self.pos += 2;
						}
						_ => self.marker = true,
					},
					Some(&b) => {
						byte = b;
						self.pos += 1;
					}
					None => self.marker = true,
				}
			}
			self.buf |= u64::from(byte) << (56 - self.count);
			self.count += 8;
		}
	}

	#[inline]
	fn bits(&mut self, n: u32) -> u32 {
		if n == 0 {
			return 0;
		}
		if self.count < n {
			self.fill();
		}
		let v = (self.buf >> (64 - n)) as u32;
		self.buf <<= n;
		self.count -= n;
		v
	}

	#[inline]
	fn bit(&mut self) -> bool {
		self.bits(1) == 1
	}

	/// `RECEIVE(s)` + `EXTEND` (T.81 F.2.2.1).
	#[inline]
	fn receive_extend(&mut self, s: u32) -> i32 {
		if s == 0 {
			return 0;
		}
		let v = self.bits(s.min(16)) as i32;
		if v < 1 << (s - 1) { v - (1 << s) + 1 } else { v }
	}

	#[inline]
	fn decode(&mut self, h: &Huffman) -> Result<u8, Error> {
		if self.count < 16 {
			self.fill();
		}
		let entry = h.fast[(self.buf >> (64 - FAST_BITS)) as usize];
		if entry != 0 {
			let len = u32::from(entry >> 8);
			self.buf <<= len;
			self.count -= len;
			return Ok(entry as u8);
		}
		let mut code = 0i32;
		for len in 1..=16usize {
			code = (code << 1) | self.bits(1) as i32;
			if code <= h.maxcode[len] {
				let i = h.valptr[len] + code - h.mincode[len];
				return h.values.get(i as usize).copied().ok_or("jpeg: bad huffman code");
			}
		}
		Err("jpeg: bad huffman code")
	}

	/// At a restart interval boundary: drop buffered bits and skip the
	/// RSTn marker (or resynchronise on the next one).
	fn restart(&mut self) {
		self.buf = 0;
		self.count = 0;
		self.marker = false;
		while self.pos + 1 < self.data.len() {
			if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
				self.pos += 2;
				return;
			}
			if self.data[self.pos] == 0xFF
				&& self.data[self.pos + 1] != 0
				&& self.data[self.pos + 1] != 0xFF
			{
				return; // another marker: let the scan end
			}
			self.pos += 1;
		}
	}
}

#[derive(Clone)]
struct Component {
	id: u8,
	h: usize,
	v: usize,
	tq: usize,
	/// Blocks per row / column (padded to whole MCUs).
	bw: usize,
	bh: usize,
	coefs: Vec<i16>,
	pred: i32,
	dc: usize,
	ac: usize,
}

struct Frame {
	width: usize,
	height: usize,
	progressive: bool,
	comps: Vec<Component>,
	hmax: usize,
	vmax: usize,
	mcux: usize,
	mcuy: usize,
}

struct Decoder {
	qt: [[u16; 64]; 4],
	dc: [Option<Huffman>; 4],
	ac: [Option<Huffman>; 4],
	restart: usize,
	frame: Option<Frame>,
	/// Adobe APP14 colour transform (0 none/RGB/CMYK, 1 YCbCr, 2 YCCK).
	adobe: Option<u8>,
	jfif: bool,
	eobrun: u32,
}

pub fn is_jpeg(data: &[u8]) -> bool {
	data.starts_with(&[0xFF, 0xD8, 0xFF])
}

/// Decodes a JPEG file (or a Motion JPEG frame).
pub fn decode(data: &[u8]) -> Result<Image, Error> {
	if data.get(..2) != Some(&[0xFF, 0xD8]) {
		return Err("jpeg: no start of image");
	}
	let mut d = Decoder {
		qt: [[0; 64]; 4],
		dc: [None, None, None, None],
		ac: [None, None, None, None],
		restart: 0,
		frame: None,
		adobe: None,
		jfif: false,
		eobrun: 0,
	};
	let mut at = 2;
	loop {
		// Markers may be preceded by fill bytes (FF FF ...).
		while data.get(at) == Some(&0xFF) && data.get(at + 1) == Some(&0xFF) {
			at += 1;
		}
		let (Some(&0xFF), Some(&marker)) = (data.get(at), data.get(at + 1)) else {
			break;
		};
		at += 2;
		match marker {
			0xD8 | 0x01 | 0xD0..=0xD7 => continue,
			0xD9 => break,
			_ => {}
		}
		let len = usize::from(u16::from_be_bytes([
			*data.get(at).ok_or("jpeg: truncated")?,
			*data.get(at + 1).ok_or("jpeg: truncated")?,
		]));
		let body = data.get(at + 2..at + len).ok_or("jpeg: truncated segment")?;
		match marker {
			0xC0..=0xC2 => d.sof(body, marker == 0xC2)?,
			0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
				return Err("jpeg: unsupported coding process");
			}
			0xC4 => d.dht(body)?,
			0xDB => d.dqt(body)?,
			0xDD => {
				d.restart = usize::from(u16::from_be_bytes([
					*body.first().ok_or("jpeg: short DRI")?,
					*body.get(1).ok_or("jpeg: short DRI")?,
				]))
			}
			0xE0 => d.jfif |= body.starts_with(b"JFIF\0"),
			0xEE if body.starts_with(b"Adobe") && body.len() >= 12 => d.adobe = Some(body[11]),
			0xDA => {
				at = d.sos(body, data, at + len)?;
				continue;
			}
			_ => {}
		}
		at += len;
	}
	d.finish()
}

impl Decoder {
	fn sof(&mut self, b: &[u8], progressive: bool) -> Result<(), Error> {
		if b.len() < 6 || b[0] != 8 {
			return Err("jpeg: only 8-bit samples are supported");
		}
		let height = usize::from(u16::from_be_bytes([b[1], b[2]]));
		let width = usize::from(u16::from_be_bytes([b[3], b[4]]));
		let n = usize::from(b[5]);
		if width == 0 || height == 0 || (width as u64) * (height as u64) > MAX_PIXELS {
			return Err("jpeg: bad dimensions");
		}
		if !matches!(n, 1 | 3 | 4) || b.len() < 6 + 3 * n {
			return Err("jpeg: unsupported component count");
		}
		let mut comps = Vec::with_capacity(n);
		for c in b[6..6 + 3 * n].chunks_exact(3) {
			let (h, v) = (usize::from(c[1] >> 4), usize::from(c[1] & 15));
			if !(1..=4).contains(&h) || !(1..=4).contains(&v) || c[2] > 3 {
				return Err("jpeg: bad component");
			}
			comps.push(Component {
				id: c[0],
				h,
				v,
				tq: usize::from(c[2]),
				bw: 0,
				bh: 0,
				coefs: Vec::new(),
				pred: 0,
				dc: 0,
				ac: 0,
			});
		}
		let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
		let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
		let mcux = width.div_ceil(8 * hmax);
		let mcuy = height.div_ceil(8 * vmax);
		for c in &mut comps {
			c.bw = mcux * c.h;
			c.bh = mcuy * c.v;
			c.coefs = vec![0; c.bw * c.bh * 64];
		}
		self.frame = Some(Frame { width, height, progressive, comps, hmax, vmax, mcux, mcuy });
		Ok(())
	}

	fn dht(&mut self, mut b: &[u8]) -> Result<(), Error> {
		while b.len() >= 17 {
			let (class, id) = (b[0] >> 4, usize::from(b[0] & 15));
			let bits: [u8; 16] = b[1..17].try_into().map_err(|_| "jpeg: short DHT")?;
			let total: usize = bits.iter().map(|&x| usize::from(x)).sum();
			let values = b.get(17..17 + total).ok_or("jpeg: short DHT")?;
			if id > 3 || class > 1 {
				return Err("jpeg: bad huffman table id");
			}
			let table = Huffman::new(&bits, values)?;
			if class == 0 {
				self.dc[id] = Some(table);
			} else {
				self.ac[id] = Some(table);
			}
			b = &b[17 + total..];
		}
		Ok(())
	}

	fn dqt(&mut self, mut b: &[u8]) -> Result<(), Error> {
		while let Some(&pq) = b.first() {
			let (precision, id) = (pq >> 4, usize::from(pq & 15));
			if id > 3 {
				return Err("jpeg: bad quantisation table id");
			}
			let size = if precision == 0 { 64 } else { 128 };
			let v = b.get(1..1 + size).ok_or("jpeg: short DQT")?;
			for k in 0..64 {
				self.qt[id][NATURAL[k]] = if precision == 0 {
					u16::from(v[k])
				} else {
					u16::from_be_bytes([v[2 * k], v[2 * k + 1]])
				};
			}
			b = &b[1 + size..];
		}
		Ok(())
	}

	/// Decodes one scan; returns where the data after it starts.
	fn sos(&mut self, b: &[u8], data: &[u8], scan_start: usize) -> Result<usize, Error> {
		let frame = self.frame.as_mut().ok_or("jpeg: scan before frame header")?;
		let n = usize::from(*b.first().ok_or("jpeg: short SOS")?);
		if n == 0 || n > 4 || b.len() < 4 + 2 * n {
			return Err("jpeg: bad scan header");
		}
		let mut scan = Vec::with_capacity(n);
		for s in b[1..1 + 2 * n].chunks_exact(2) {
			let ci =
				frame.comps.iter().position(|c| c.id == s[0]).ok_or("jpeg: unknown scan component")?;
			frame.comps[ci].dc = usize::from(s[1] >> 4) & 3;
			frame.comps[ci].ac = usize::from(s[1] & 15) & 3;
			scan.push(ci);
		}
		let p = &b[1 + 2 * n..];
		let (ss, se, ah, al) =
			(usize::from(p[0]), usize::from(p[1]), u32::from(p[2] >> 4), u32::from(p[2] & 15));
		if !frame.progressive {
			// Sequential: the whole block in one scan.
			if ss != 0 || se != 63 {
				// Some encoders write odd values; treat as a full scan.
			}
		} else if ss > se || se > 63 || (ss == 0 && se != 0) || (ss > 0 && n != 1) || al > 13 {
			return Err("jpeg: bad progressive scan");
		}
		// Missing tables: the standard ones (Motion JPEG leaves them out).
		for &ci in &scan {
			let c = &frame.comps[ci];
			let chroma = ci > 0;
			if self.dc[c.dc].is_none() {
				let bits = if chroma { STD_DC_CHROMA_BITS } else { STD_DC_LUMA_BITS };
				self.dc[c.dc] = Some(Huffman::new(&bits, &STD_DC_VALUES)?);
			}
			if self.ac[c.ac].is_none() {
				let (bits, values) = if chroma {
					(STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALUES)
				} else {
					(STD_AC_LUMA_BITS, &STD_AC_LUMA_VALUES)
				};
				self.ac[c.ac] = Some(Huffman::new(&bits, values)?);
			}
		}
		for c in &mut frame.comps {
			c.pred = 0;
		}
		self.eobrun = 0;

		let mut bits = Bits::new(data, scan_start);
		let single = scan.len() == 1;
		let (units_x, units_y) = if single {
			let c = &frame.comps[scan[0]];
			let cw = (frame.width * c.h).div_ceil(frame.hmax);
			let ch = (frame.height * c.v).div_ceil(frame.vmax);
			(cw.div_ceil(8), ch.div_ceil(8))
		} else {
			(frame.mcux, frame.mcuy)
		};
		let total = units_x * units_y;
		let mut result = Ok(());
		'units: for unit in 0..total {
			if self.restart > 0 && unit > 0 && unit % self.restart == 0 {
				bits.restart();
				for c in &mut frame.comps {
					c.pred = 0;
				}
				self.eobrun = 0;
			}
			let (ux, uy) = (unit % units_x, unit / units_x);
			for &ci in &scan {
				let (h, v) = if single { (1, 1) } else { (frame.comps[ci].h, frame.comps[ci].v) };
				for by in 0..v {
					for bx in 0..h {
						let c = &mut frame.comps[ci];
						let (x, y) = if single { (ux, uy) } else { (ux * h + bx, uy * v + by) };
						let at = (y * c.bw + x) * 64;
						let Some(block) = c.coefs.get_mut(at..at + 64) else { continue };
						let block: &mut [i16; 64] = block.try_into().map_err(|_| "jpeg: block")?;
						let (dc, ac) = (self.dc[c.dc].as_ref(), self.ac[c.ac].as_ref());
						let r = match (frame.progressive, ss, ah) {
							(false, _, _) => sequential(&mut bits, dc, ac, &mut c.pred, block),
							(true, 0, 0) => dc_first(&mut bits, dc, &mut c.pred, block, al),
							(true, 0, _) => {
								if bits.bit() {
									block[0] |= 1 << al;
								}
								Ok(())
							}
							(true, _, 0) => ac_first(&mut bits, ac, block, ss, se, al, &mut self.eobrun),
							(true, _, _) => ac_refine(&mut bits, ac, block, ss, se, al, &mut self.eobrun),
						};
						if let Err(e) = r {
							result = Err(e);
							break 'units;
						}
					}
				}
			}
			if bits.marker && bits.count == 0 && unit + 1 < total && self.restart == 0 {
				// Data ran out mid-scan: the rest stays zero (grey).
				break;
			}
		}
		// A damaged scan keeps what was decoded, as FFmpeg does.
		let _ = result;
		// Continue after the scan's data: the next marker.
		let mut at = bits.pos;
		while at + 1 < data.len()
			&& !(data[at] == 0xFF && data[at + 1] != 0 && !(0xD0..=0xD7).contains(&data[at + 1]))
		{
			at += 1;
		}
		Ok(at)
	}

	fn finish(self) -> Result<Image, Error> {
		let frame = self.frame.ok_or("jpeg: no frame")?;
		// Dequantise and transform every block into its component plane.
		let mut planes = Vec::with_capacity(frame.comps.len());
		for c in &frame.comps {
			let (pw, ph) = (c.bw * 8, c.bh * 8);
			let mut plane = vec![0u8; pw * ph];
			let q = &self.qt[c.tq];
			for by in 0..c.bh {
				for bx in 0..c.bw {
					let at = (by * c.bw + bx) * 64;
					let mut block = [0i16; 64];
					for (k, b) in block.iter_mut().enumerate() {
						let v = i32::from(c.coefs[at + k]) * i32::from(q[k]);
						*b = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
					}
					block[0] = (i32::from(block[0]) + 1024).clamp(-32768, 32767) as i16;
					idct::put(&mut block, &mut plane, by * 8 * pw + bx * 8, pw);
				}
			}
			planes.push((plane, pw, c.h, c.v));
		}
		let (w, h) = (frame.width, frame.height);
		let ycc_layout = |comps: &[Component]| -> Option<ImageFormat> {
			if comps.len() != 3
				|| comps[1].h != 1
				|| comps[1].v != 1
				|| comps[2].h != 1
				|| comps[2].v != 1
			{
				return None;
			}
			Some(match (comps[0].h, comps[0].v) {
				(1, 1) => ImageFormat::Yuv444,
				(2, 1) => ImageFormat::Yuv422,
				(2, 2) => ImageFormat::Yuv420,
				(4, 1) => ImageFormat::Yuv411,
				_ => return None,
			})
		};
		match frame.comps.len() {
			1 => {
				let (plane, pw, _, _) = &planes[0];
				let mut data = Vec::with_capacity(w * h);
				for y in 0..h {
					data.extend_from_slice(&plane[y * pw..y * pw + w]);
				}
				Ok(Image { width: w as u32, height: h as u32, format: ImageFormat::Gray, data })
			}
			3 => {
				let ids: Vec<u8> = frame.comps.iter().map(|c| c.id).collect();
				let rgb = self.adobe == Some(0) || (!self.jfif && self.adobe.is_none() && ids == b"RGB");
				if !rgb {
					if let Some(format) = ycc_layout(&frame.comps) {
						let (sx, sy) = format.chroma_shift();
						let mut data = Vec::new();
						for (i, (plane, pw, _, _)) in planes.iter().enumerate() {
							let (cw, ch) =
								if i == 0 { (w, h) } else { (w.div_ceil(1 << sx), h.div_ceil(1 << sy)) };
							for y in 0..ch {
								data.extend_from_slice(&plane[y * pw..y * pw + cw]);
							}
						}
						return Ok(Image { width: w as u32, height: h as u32, format, data });
					}
				}
				let full = upsample(&planes, &frame, w, h);
				if rgb {
					let mut data = Vec::with_capacity(w * h * 3);
					for ((&r, &g), &b) in full[0].iter().zip(&full[1]).zip(&full[2]) {
						data.extend_from_slice(&[r, g, b]);
					}
					return Ok(Image { width: w as u32, height: h as u32, format: ImageFormat::Rgb, data });
				}
				let mut data = Vec::with_capacity(w * h * 3);
				for p in &full {
					data.extend_from_slice(p);
				}
				Ok(Image { width: w as u32, height: h as u32, format: ImageFormat::Yuv444, data })
			}
			_ => {
				// CMYK (Adobe stores it inverted) or YCCK.
				let full = upsample(&planes, &frame, w, h);
				let ycck = self.adobe == Some(2);
				let mut data = Vec::with_capacity(w * h * 3);
				for (((&p0, &p1), &p2), &p3) in full[0].iter().zip(&full[1]).zip(&full[2]).zip(&full[3]) {
					let (c, m, y) = if ycck {
						let [r, g, b] = super::ycbcr_full_to_rgb(p0, p1, p2);
						(r, g, b)
					} else {
						(p0, p1, p2)
					};
					let k = u32::from(p3);
					let mix = |v: u8| ((u32::from(v) * k + 127) / 255) as u8;
					data.extend_from_slice(&[mix(c), mix(m), mix(y)]);
				}
				Ok(Image { width: w as u32, height: h as u32, format: ImageFormat::Rgb, data })
			}
		}
	}
}

/// Every component at full resolution (sample replication).
fn upsample(
	planes: &[(Vec<u8>, usize, usize, usize)],
	frame: &Frame,
	w: usize,
	h: usize,
) -> Vec<Vec<u8>> {
	planes
		.iter()
		.map(|(plane, pw, ch, cv)| {
			let mut out = Vec::with_capacity(w * h);
			for y in 0..h {
				let sy = y * cv / frame.vmax;
				for x in 0..w {
					out.push(plane[sy * pw + x * ch / frame.hmax]);
				}
			}
			out
		})
		.collect()
}

fn sequential(
	bits: &mut Bits,
	dc: Option<&Huffman>,
	ac: Option<&Huffman>,
	pred: &mut i32,
	block: &mut [i16; 64],
) -> Result<(), Error> {
	let (dc, ac) = (dc.ok_or("jpeg: missing table")?, ac.ok_or("jpeg: missing table")?);
	let s = u32::from(bits.decode(dc)?);
	*pred += bits.receive_extend(s.min(16));
	block[0] = (*pred).clamp(-32768, 32767) as i16;
	let mut k = 1;
	while k < 64 {
		let rs = bits.decode(ac)?;
		let (r, s) = (usize::from(rs >> 4), u32::from(rs & 15));
		if s == 0 {
			if r == 15 {
				k += 16;
				continue;
			}
			break;
		}
		k += r;
		if k > 63 {
			return Err("jpeg: coefficient index past 63");
		}
		block[NATURAL[k]] = bits.receive_extend(s) as i16;
		k += 1;
	}
	Ok(())
}

fn dc_first(
	bits: &mut Bits,
	dc: Option<&Huffman>,
	pred: &mut i32,
	block: &mut [i16; 64],
	al: u32,
) -> Result<(), Error> {
	let s = u32::from(bits.decode(dc.ok_or("jpeg: missing table")?)?);
	*pred += bits.receive_extend(s.min(16));
	block[0] = ((*pred).wrapping_shl(al)).clamp(-32768, 32767) as i16;
	Ok(())
}

fn ac_first(
	bits: &mut Bits,
	ac: Option<&Huffman>,
	block: &mut [i16; 64],
	ss: usize,
	se: usize,
	al: u32,
	eobrun: &mut u32,
) -> Result<(), Error> {
	if *eobrun > 0 {
		*eobrun -= 1;
		return Ok(());
	}
	let ac = ac.ok_or("jpeg: missing table")?;
	let mut k = ss;
	while k <= se {
		let rs = bits.decode(ac)?;
		let (r, s) = (u32::from(rs >> 4), u32::from(rs & 15));
		if s == 0 {
			if r < 15 {
				*eobrun = (1 << r) + bits.bits(r) - 1;
				break;
			}
			k += 16;
			continue;
		}
		k += r as usize;
		if k > 63 {
			return Err("jpeg: coefficient index past 63");
		}
		block[NATURAL[k]] = (bits.receive_extend(s) << al) as i16;
		k += 1;
	}
	Ok(())
}

/// Successive approximation refinement of AC coefficients (T.81 G.1.2.3,
/// libjpeg's `decode_mcu_AC_refine`).
fn ac_refine(
	bits: &mut Bits,
	ac: Option<&Huffman>,
	block: &mut [i16; 64],
	ss: usize,
	se: usize,
	al: u32,
	eobrun: &mut u32,
) -> Result<(), Error> {
	let p1 = 1i16 << al;
	let m1 = -1i16 << al;
	let refine = |bits: &mut Bits, coef: &mut i16| {
		if bits.bit() && *coef & p1 == 0 {
			*coef += if *coef >= 0 { p1 } else { m1 };
		}
	};
	let mut k = ss;
	if *eobrun == 0 {
		let ac = ac.ok_or("jpeg: missing table")?;
		while k <= se {
			let rs = bits.decode(ac)?;
			let (mut r, s) = (i32::from(rs >> 4), rs & 15);
			let mut value = 0i16;
			if s != 0 {
				value = if bits.bit() { p1 } else { m1 };
			} else if r != 15 {
				*eobrun = (1 << r) + bits.bits(r as u32);
				break;
			}
			// Skip r zero coefficients (refining non-zero ones on the way),
			// then place the new coefficient.
			while k <= se {
				let coef = &mut block[NATURAL[k]];
				if *coef != 0 {
					refine(bits, coef);
				} else {
					if r == 0 {
						break;
					}
					r -= 1;
				}
				k += 1;
			}
			if value != 0 && k <= se {
				block[NATURAL[k]] = value;
			}
			k += 1;
		}
	}
	if *eobrun > 0 {
		while k <= se {
			let coef = &mut block[NATURAL[k]];
			if *coef != 0 {
				refine(bits, coef);
			}
			k += 1;
		}
		*eobrun -= 1;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn over_subscribed_huffman_table_is_an_error() {
		// Found by `cargo fuzz` (decode_image): three 1-bit codes indexed
		// past the fast table before the over-subscription check.
		let mut bits = [0u8; 16];
		bits[0] = 3;
		assert!(Huffman::new(&bits, &[0, 1, 2]).is_err());
		bits[0] = 2;
		assert!(Huffman::new(&bits, &[0, 1]).is_ok());
	}

	#[test]
	fn standard_tables_build() {
		Huffman::new(&STD_DC_LUMA_BITS, &STD_DC_VALUES).unwrap();
		Huffman::new(&STD_DC_CHROMA_BITS, &STD_DC_VALUES).unwrap();
		Huffman::new(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALUES).unwrap();
		Huffman::new(&STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALUES).unwrap();
	}

	#[test]
	fn rejects_garbage_without_panicking() {
		assert!(decode(b"").is_err());
		assert!(decode(&[0xFF, 0xD8, 0xFF, 0xC0, 0, 2]).is_err());
		let mut seed = 7u32;
		for len in [3usize, 20, 200, 2000] {
			let mut data = vec![0xFF, 0xD8];
			data.extend((0..len).map(|_| {
				seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
				(seed >> 16) as u8
			}));
			let _ = decode(&data);
		}
	}
}
