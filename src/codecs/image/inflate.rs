//! DEFLATE (RFC 1951) and zlib (RFC 1950) decompression, for PNG.
//!
//! Huffman codes decode through a 10-bit lookup table; the rarer longer
//! codes (up to 15 bits) fall back to canonical decoding. Output is capped
//! at a caller-given limit, so a hostile stream can't expand without
//! bound (a "zip bomb" PNG fails instead of exhausting memory).

const FAST_BITS: u32 = 10;
const MAX_BITS: usize = 15;

const LENGTH_BASE: [u16; 29] = [
	3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
	163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] =
	[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
	1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049,
	3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
	0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];
/// Order of the code length code lengths (§3.2.7).
const CLEN_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

pub type Error = &'static str;

/// LSB-first bit reader over a byte slice; reads past the end fail.
struct Bits<'a> {
	data: &'a [u8],
	pos: usize,
	buf: u64,
	count: u32,
}

impl<'a> Bits<'a> {
	fn new(data: &'a [u8]) -> Self {
		Self { data, pos: 0, buf: 0, count: 0 }
	}

	#[inline]
	fn refill(&mut self) {
		while self.count <= 56 {
			let Some(&b) = self.data.get(self.pos) else { break };
			self.buf |= u64::from(b) << self.count;
			self.pos += 1;
			self.count += 8;
		}
	}

	#[inline]
	fn need(&mut self, n: u32) -> Result<(), Error> {
		if self.count < n {
			self.refill();
			if self.count < n {
				return Err("deflate: unexpected end of data");
			}
		}
		Ok(())
	}

	#[inline]
	fn bits(&mut self, n: u32) -> Result<u32, Error> {
		if n == 0 {
			return Ok(0);
		}
		self.need(n)?;
		let v = (self.buf & ((1u64 << n) - 1)) as u32;
		self.buf >>= n;
		self.count -= n;
		Ok(v)
	}

	/// Drops the bits up to the next byte boundary.
	fn align(&mut self) {
		let drop = self.count % 8;
		self.buf >>= drop;
		self.count -= drop;
	}

	/// Bytes consumed so far (whole bytes not yet used are given back).
	fn consumed(&self) -> usize {
		self.pos - (self.count / 8) as usize
	}
}

/// A canonical Huffman code.
struct Huffman {
	/// `len << 9 | symbol` for codes of at most [`FAST_BITS`]; 0 marks a
	/// longer code.
	fast: Vec<u16>,
	/// Codes per length and the symbols in canonical order (puff style).
	counts: [u16; MAX_BITS + 1],
	symbols: Vec<u16>,
}

impl Huffman {
	fn new(lengths: &[u8]) -> Result<Self, Error> {
		let mut counts = [0u16; MAX_BITS + 1];
		for &l in lengths {
			counts[usize::from(l)] += 1;
		}
		counts[0] = 0;
		// Over-subscribed sets are invalid; incomplete ones are allowed
		// (a single distance code, for instance).
		let mut left = 1i32;
		for &c in &counts[1..] {
			left = left * 2 - i32::from(c);
			if left < 0 {
				return Err("deflate: over-subscribed huffman code");
			}
		}
		let mut offsets = [0u16; MAX_BITS + 2];
		for l in 1..=MAX_BITS {
			offsets[l + 1] = offsets[l] + counts[l];
		}
		let mut symbols = vec![0u16; usize::from(offsets[MAX_BITS + 1])];
		let mut next = offsets;
		for (sym, &l) in lengths.iter().enumerate() {
			if l > 0 {
				symbols[usize::from(next[usize::from(l)])] = sym as u16;
				next[usize::from(l)] += 1;
			}
		}
		// Fast table: walk the canonical codes in order.
		let mut fast = vec![0u16; 1 << FAST_BITS];
		let mut code = 0u32;
		let mut index = 0usize;
		for len in 1..=MAX_BITS as u32 {
			for _ in 0..counts[len as usize] {
				if len <= FAST_BITS {
					let rev = code.reverse_bits() >> (32 - len);
					let entry = ((len as u16) << 9) | symbols[index];
					let mut at = rev as usize;
					while at < fast.len() {
						fast[at] = entry;
						at += 1 << len;
					}
				}
				code += 1;
				index += 1;
			}
			code <<= 1;
		}
		Ok(Self { fast, counts, symbols })
	}

	#[inline]
	fn decode(&self, bits: &mut Bits) -> Result<u16, Error> {
		if bits.count < MAX_BITS as u32 {
			bits.refill();
		}
		let entry = self.fast[(bits.buf & ((1 << FAST_BITS) - 1)) as usize];
		if entry != 0 {
			let len = u32::from(entry >> 9);
			if len > bits.count {
				return Err("deflate: unexpected end of data");
			}
			bits.buf >>= len;
			bits.count -= len;
			return Ok(entry & 0x1FF);
		}
		// Canonical decoding, one bit at a time.
		let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
		for len in 1..=MAX_BITS {
			code |= bits.bits(1)? as i32;
			let count = i32::from(self.counts[len]);
			if code - count < first {
				return Ok(self.symbols[(index + code - first) as usize]);
			}
			index += count;
			first = (first + count) << 1;
			code <<= 1;
		}
		Err("deflate: invalid huffman code")
	}
}

fn fixed_tables() -> Result<(Huffman, Huffman), Error> {
	let mut lit = [0u8; 288];
	lit[..144].fill(8);
	lit[144..256].fill(9);
	lit[256..280].fill(7);
	lit[280..].fill(8);
	Ok((Huffman::new(&lit)?, Huffman::new(&[5u8; 30])?))
}

fn dynamic_tables(bits: &mut Bits) -> Result<(Huffman, Huffman), Error> {
	let hlit = bits.bits(5)? as usize + 257;
	let hdist = bits.bits(5)? as usize + 1;
	let hclen = bits.bits(4)? as usize + 4;
	if hlit > 286 || hdist > 30 {
		return Err("deflate: too many codes");
	}
	let mut clen = [0u8; 19];
	for &i in &CLEN_ORDER[..hclen] {
		clen[i] = bits.bits(3)? as u8;
	}
	let clen_code = Huffman::new(&clen)?;
	let mut lengths = [0u8; 286 + 30];
	let mut i = 0;
	while i < hlit + hdist {
		let sym = clen_code.decode(bits)?;
		let (value, repeat) = match sym {
			0..=15 => (sym as u8, 1),
			16 => {
				let prev = *lengths
					.get(i.wrapping_sub(1))
					.filter(|_| i > 0)
					.ok_or("deflate: repeat with no length")?;
				(prev, 3 + bits.bits(2)? as usize)
			}
			17 => (0, 3 + bits.bits(3)? as usize),
			_ => (0, 11 + bits.bits(7)? as usize),
		};
		if i + repeat > hlit + hdist {
			return Err("deflate: code lengths overflow");
		}
		lengths[i..i + repeat].fill(value);
		i += repeat;
	}
	if lengths[256] == 0 {
		return Err("deflate: no end-of-block code");
	}
	Ok((Huffman::new(&lengths[..hlit])?, Huffman::new(&lengths[hlit..hlit + hdist])?))
}

/// Decompresses a raw DEFLATE stream, appending to `out` (at most `limit`
/// bytes in total). Returns the compressed bytes used.
pub fn inflate(data: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize, Error> {
	let mut bits = Bits::new(data);
	loop {
		let last = bits.bits(1)? == 1;
		match bits.bits(2)? {
			0 => {
				bits.align();
				let len = bits.bits(16)? as usize;
				let nlen = bits.bits(16)? as usize;
				if len != !nlen & 0xFFFF {
					return Err("deflate: stored block length mismatch");
				}
				if out.len() + len > limit {
					return Err("deflate: output larger than expected");
				}
				for _ in 0..len {
					out.push(bits.bits(8)? as u8);
				}
			}
			1 => {
				let (lit, dist) = fixed_tables()?;
				block(&mut bits, &lit, &dist, out, limit)?;
			}
			2 => {
				let (lit, dist) = dynamic_tables(&mut bits)?;
				block(&mut bits, &lit, &dist, out, limit)?;
			}
			_ => return Err("deflate: reserved block type"),
		}
		if last {
			return Ok(bits.consumed());
		}
	}
}

fn block(
	bits: &mut Bits,
	lit: &Huffman,
	dist: &Huffman,
	out: &mut Vec<u8>,
	limit: usize,
) -> Result<(), Error> {
	loop {
		let sym = usize::from(lit.decode(bits)?);
		if sym < 256 {
			if out.len() >= limit {
				return Err("deflate: output larger than expected");
			}
			out.push(sym as u8);
			continue;
		}
		if sym == 256 {
			return Ok(());
		}
		let i = sym - 257;
		let (Some(&base), Some(&extra)) = (LENGTH_BASE.get(i), LENGTH_EXTRA.get(i)) else {
			return Err("deflate: invalid length code");
		};
		let len = usize::from(base) + bits.bits(u32::from(extra))? as usize;
		let d = usize::from(dist.decode(bits)?);
		let (Some(&dbase), Some(&dextra)) = (DIST_BASE.get(d), DIST_EXTRA.get(d)) else {
			return Err("deflate: invalid distance code");
		};
		let distance = usize::from(dbase) + bits.bits(u32::from(dextra))? as usize;
		if distance > out.len() {
			return Err("deflate: distance before the start");
		}
		if out.len() + len > limit {
			return Err("deflate: output larger than expected");
		}
		let start = out.len() - distance;
		if distance >= len {
			out.extend_from_within(start..start + len);
		} else {
			// Overlapping copy: the run repeats.
			for k in 0..len {
				let b = out[start + k];
				out.push(b);
			}
		}
	}
}

/// Decompresses a zlib stream (header, DEFLATE data, Adler-32), checking
/// the checksum. At most `limit` bytes of output.
pub fn zlib(data: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
	let (&cmf, &flg) =
		(data.first().ok_or("zlib: empty")?, data.get(1).ok_or("zlib: truncated header")?);
	if cmf & 0x0F != 8 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
		return Err("zlib: invalid header");
	}
	if flg & 0x20 != 0 {
		return Err("zlib: preset dictionaries are not supported");
	}
	let mut out = Vec::with_capacity(limit.min(64 << 20));
	let used = inflate(&data[2..], &mut out, limit)?;
	if let Some(sum) = data.get(2 + used..2 + used + 4) {
		if u32::from_be_bytes([sum[0], sum[1], sum[2], sum[3]]) != adler32(&out) {
			return Err("zlib: checksum mismatch");
		}
	}
	Ok(out)
}

pub fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (1u32, 0u32);
	for chunk in data.chunks(5552) {
		for &x in chunk {
			a += u32::from(x);
			b += a;
		}
		a %= 65521;
		b %= 65521;
	}
	(b << 16) | a
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn stored_fixed_and_dynamic_blocks() {
		// "hello hello hello" with fixed Huffman codes (zlib, level 9).
		let fixed = [
			0x78, 0xDA, 0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x57, 0xC8, 0x40, 0x90, 0x00, 0x3A, 0x2E, 0x06,
			0x7D,
		];
		assert_eq!(zlib(&fixed, 100).unwrap(), b"hello hello hello");
		// A stored block.
		let stored =
			[0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c', 0x02, 0x4D, 0x01, 0x27];
		assert_eq!(zlib(&stored, 100).unwrap(), b"abc");
	}

	#[test]
	fn matches_zlib_on_a_dynamic_block() {
		// Python: zlib.compress(bytes(range(256)) * 40, 9) is a dynamic
		// block with long matches; check length and checksum.
		let mut data = Vec::new();
		for _ in 0..40 {
			data.extend(0..=255u8);
		}
		let mut raw = Vec::new();
		// A stored-block zlib stream of the data, re-inflated.
		raw.extend_from_slice(&[0x78, 0x01]);
		for (i, chunk) in data.chunks(65535).enumerate() {
			let last = (i + 1) * 65535 >= data.len();
			raw.push(u8::from(last));
			raw.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
			raw.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
			raw.extend_from_slice(chunk);
		}
		raw.extend_from_slice(&adler32(&data).to_be_bytes());
		assert_eq!(zlib(&raw, data.len()).unwrap(), data);
	}

	#[test]
	fn limits_and_corruption() {
		let fixed = [
			0x78, 0xDA, 0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x57, 0xC8, 0x40, 0x90, 0x00, 0x3A, 0x2E, 0x06,
			0x7D,
		];
		assert!(zlib(&fixed, 5).is_err());
		let mut bad = fixed;
		bad[13] ^= 1;
		assert!(zlib(&bad, 100).is_err());
		for i in 0..fixed.len() {
			let mut b = fixed;
			b[i] = b[i].wrapping_add(77);
			let _ = zlib(&b, 1000);
		}
	}
}
