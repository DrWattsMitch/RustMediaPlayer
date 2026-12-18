//! The encoder's codebooks and an LSB-first bit writer.
//!
//! Vorbis stores codebooks in the stream, so an encoder may use any it
//! likes. libvorbis ships trained tables; RMP instead derives each book's
//! Huffman lengths from a simple model of the values it codes (geometric
//! for floor corrections, Laplacian per dimension for residue lattices).
//! Codewords come from the decoder's own assignment
//! ([`make_codewords`]), so the two can't disagree.

use super::super::codebook::make_codewords;
use super::super::ilog;

/// LSB-first bit packer (libogg's `oggpack_write`).
#[derive(Debug, Default, Clone)]
pub struct Writer {
	pub out: Vec<u8>,
	bits: usize,
}

impl Writer {
	pub fn new() -> Self {
		Self::default()
	}

	/// Writes the low `n` bits of `value` (n <= 32).
	pub fn put(&mut self, value: u32, n: u32) {
		for i in 0..n {
			if self.bits.is_multiple_of(8) {
				self.out.push(0);
			}
			if (value >> i) & 1 != 0 {
				let last = self.out.len() - 1;
				self.out[last] |= 1 << (self.bits % 8);
			}
			self.bits += 1;
		}
	}

	pub fn flag(&mut self, b: bool) {
		self.put(u32::from(b), 1);
	}

	pub fn bits(&self) -> usize {
		self.bits
	}

	pub fn bytes(&mut self, data: &[u8]) {
		for &b in data {
			self.put(u32::from(b), 8);
		}
	}
}

/// A lattice VQ mapping: value `i` of each dimension is `min + i * delta`.
#[derive(Debug, Clone, Copy)]
pub struct Lattice {
	pub min: i32,
	pub delta: i32,
	pub values: u32,
}

#[derive(Debug, Clone)]
pub struct Book {
	pub dimensions: usize,
	pub lengths: Vec<u8>,
	/// Codewords, MSB-first as the decoder's tree reads them.
	pub words: Vec<u32>,
	pub lattice: Option<Lattice>,
}

impl Book {
	pub fn scalar(weights: &[f64]) -> Self {
		Self::new(1, weights, None)
	}

	/// A `dimensions`-dimensional lattice book over `values` levels per
	/// dimension, `min + i * delta`, with entry weights from `weight(level)`
	/// multiplied across dimensions.
	pub fn lattice(dimensions: usize, min: i32, delta: i32, values: u32, weight: impl Fn(i32) -> f64) -> Self {
		let entries = (values as usize).pow(dimensions as u32);
		let weights: Vec<f64> = (0..entries)
			.map(|e| {
				let mut e = e;
				let mut w = 1.0;
				for _ in 0..dimensions {
					w *= weight(min + (e % values as usize) as i32 * delta);
					e /= values as usize;
				}
				w
			})
			.collect();
		Self::new(dimensions, &weights, Some(Lattice { min, delta, values }))
	}

	fn new(dimensions: usize, weights: &[f64], lattice: Option<Lattice>) -> Self {
		let lengths = huffman_lengths(weights);
		let words = make_codewords(&lengths).expect("complete Huffman code");
		Self { dimensions, lengths, words, lattice }
	}

	pub fn entries(&self) -> usize {
		self.lengths.len()
	}

	pub fn write(&self, w: &mut Writer, entry: usize) {
		let len = u32::from(self.lengths[entry]);
		// The tree reads the codeword's most significant bit first.
		let reversed = self.words[entry].reverse_bits() >> (32 - len);
		w.put(reversed, len);
	}

	/// Entry of the lattice vector `v` (every value on the lattice).
	pub fn entry_of(&self, v: &[i32]) -> usize {
		let l = self.lattice.expect("lattice book");
		let mut entry = 0usize;
		for &x in v.iter().rev() {
			let i = (x - l.min) / l.delta;
			debug_assert!((0..l.values as i32).contains(&i) && (x - l.min) % l.delta == 0);
			entry = entry * l.values as usize + i as usize;
		}
		entry
	}

	/// Serialises the book for the setup header (§3.2.1).
	pub fn header(&self, w: &mut Writer) {
		w.put(0x56_4342, 24);
		w.put(self.dimensions as u32, 16);
		w.put(self.entries() as u32, 24);
		w.flag(false); // not ordered
		w.flag(false); // not sparse
		for &len in &self.lengths {
			w.put(u32::from(len) - 1, 5);
		}
		match self.lattice {
			None => w.put(0, 4),
			Some(l) => {
				w.put(1, 4);
				w.put(float32_pack(l.min), 32);
				w.put(float32_pack(l.delta), 32);
				let bits = ilog(l.values - 1).max(1);
				w.put(bits - 1, 4);
				w.flag(false); // sequence_p
				for i in 0..l.values {
					w.put(i, bits);
				}
			}
		}
	}
}

/// §9.2.2 `float32_pack` for small integers.
fn float32_pack(v: i32) -> u32 {
	let sign = if v < 0 { 0x8000_0000 } else { 0 };
	sign | (788 << 21) | v.unsigned_abs()
}

/// Huffman code lengths for `weights` (all entries get a code; lengths
/// stay within Vorbis' 32 bits by flooring tiny weights).
pub fn huffman_lengths(weights: &[f64]) -> Vec<u8> {
	use std::cmp::Reverse;
	use std::collections::BinaryHeap;
	let n = weights.len();
	if n == 1 {
		return vec![1];
	}
	let total: f64 = weights.iter().sum();
	let mut floor = 1e-7;
	loop {
		// Integer weights keep the heap ordering exact.
		let w: Vec<u64> = weights.iter().map(|&x| ((x / total).max(floor) * 1e12) as u64 + 1).collect();
		let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
		let mut parent = vec![usize::MAX; 2 * n];
		for (i, &x) in w.iter().enumerate() {
			heap.push(Reverse((x, i)));
		}
		let mut next = n;
		while heap.len() > 1 {
			let Reverse((a, i)) = heap.pop().expect("two nodes");
			let Reverse((b, j)) = heap.pop().expect("two nodes");
			parent[i] = next;
			parent[j] = next;
			heap.push(Reverse((a + b, next)));
			next += 1;
		}
		let lengths: Vec<u32> = (0..n)
			.map(|mut i| {
				let mut d = 0;
				while parent[i] != usize::MAX {
					i = parent[i];
					d += 1;
				}
				d
			})
			.collect();
		if lengths.iter().all(|&l| l <= 32) {
			return lengths.iter().map(|&l| l as u8).collect();
		}
		floor *= 10.0;
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn writer_packs_lsb_first() {
		let mut w = Writer::new();
		w.put(0b1100, 4);
		w.put(0b10001, 5);
		assert_eq!(w.out, vec![0b0001_1100, 0b0000_0001]);
	}

	#[test]
	fn lattice_entries_round_trip() {
		let b = Book::lattice(2, -8, 1, 17, |v| (-0.3 * f64::from(v.abs())).exp());
		assert_eq!(b.entries(), 289);
		assert_eq!(b.entry_of(&[-8, -8]), 0);
		assert_eq!(b.entry_of(&[-7, -8]), 1);
		assert_eq!(b.entry_of(&[-8, -7]), 17);
		// Kraft sum 1: a complete code.
		let kraft: f64 = b.lengths.iter().map(|&l| 0.5f64.powi(i32::from(l))).sum();
		assert!((kraft - 1.0).abs() < 1e-9);
	}
}
