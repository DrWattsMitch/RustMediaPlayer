//! Layer III Huffman codes for the encoder, derived from the decoder's
//! tables (`HUFF_TABS`, `HUFF_COUNT1_A/B`) by running the decoder's own
//! lookup on every bit pattern. There is one source of truth for the
//! codes, and the encoder can't disagree with the decoder.

use std::sync::OnceLock;

use crate::codecs::mp3::tables::{HUFF_COUNT1_A, HUFF_COUNT1_B, HUFF_TAB_INDEX, HUFF_TABS};

/// `(code, length)` of each `(x, y)` pair (16 x 16) of a big-values table.
#[derive(Debug, Clone)]
pub struct PairTable {
	pub codes: [[(u32, u8); 16]; 16],
	/// Largest value coded directly (table size - 1).
	#[cfg_attr(not(test), allow(dead_code))]
	pub max: u8,
}

pub struct Tables {
	/// Index: table_select 0..31 (`None` for 0, 4 and 14, which code
	/// nothing).
	pub pairs: Vec<Option<PairTable>>,
	/// count1 tables A and B: `(code, length)` by `v<<3|w<<2|x<<1|y`.
	pub quads: [[(u32, u8); 16]; 2],
}

/// Pattern width explored (longest pair code is 19 bits).
const WIDTH: u32 = 20;

fn peek(pattern: u32, pos: u32, n: u32) -> u32 {
	if n == 0 {
		return 0;
	}
	(pattern << pos) >> (32 - n)
}

/// The decoder's pair lookup on a 32-bit left-aligned pattern: (x, y,
/// bits).
fn decode_pair(base: isize, pattern: u32) -> Option<(u8, u8, u32)> {
	let entry = |off: isize| HUFF_TABS.get(usize::try_from(base + off).ok()?).copied();
	let mut pos = 0u32;
	let mut w = 5u32;
	let mut leaf = entry(peek(pattern, pos, w) as isize)?;
	while leaf < 0 {
		pos += w;
		w = (leaf & 7) as u32;
		if w == 0 {
			return None;
		}
		leaf = entry(peek(pattern, pos, w) as isize - (leaf >> 3) as isize)?;
	}
	pos += (leaf >> 8) as u32;
	Some(((leaf & 15) as u8, ((leaf >> 4) & 15) as u8, pos))
}

fn decode_quad(table: &[u8], pattern: u32) -> Option<(u8, u32)> {
	let mut leaf = u32::from(*table.get(peek(pattern, 0, 4) as usize)?);
	if leaf & 8 == 0 {
		let n = leaf & 3;
		let extra = peek(pattern, 4, n);
		leaf = u32::from(*table.get(((leaf >> 3) + extra) as usize)?);
	}
	Some(((leaf >> 4) as u8 & 0x0F, leaf & 7))
}

impl Tables {
	pub fn get() -> &'static Tables {
		static T: OnceLock<Tables> = OnceLock::new();
		T.get_or_init(Self::derive)
	}

	fn derive() -> Self {
		let mut pairs = Vec::with_capacity(32);
		for t in 0..32usize {
			if matches!(t, 0 | 4 | 14) {
				pairs.push(None);
				continue;
			}
			let base = HUFF_TAB_INDEX[t] as isize;
			let mut codes = [[(0u32, 0u8); 16]; 16];
			let mut max = 0u8;
			let mut p = 0u32;
			while p < 1 << WIDTH {
				let Some((x, y, len)) = decode_pair(base, p << (32 - WIDTH)) else { break };
				if len == 0 || len > WIDTH {
					break;
				}
				let code = p >> (WIDTH - len);
				codes[usize::from(x)][usize::from(y)] = (code, len as u8);
				max = max.max(x).max(y);
				p += 1 << (WIDTH - len);
			}
			pairs.push(Some(PairTable { codes, max }));
		}
		let mut quads = [[(0u32, 0u8); 16]; 2];
		for (q, table) in [&HUFF_COUNT1_A[..], &HUFF_COUNT1_B[..]].iter().enumerate() {
			let mut p = 0u32;
			while p < 1 << 8 {
				let Some((v, len)) = decode_quad(table, p << 24) else { break };
				if len == 0 {
					break;
				}
				// The decoder's leaf has bit 128>>s set for value s
				// (v, w, x, y); (leaf >> 4) & 15 holds them as v=8.. y=1.
				quads[q][usize::from(v)] = (p >> (8 - len), len as u8);
				p += 1 << (8 - len);
			}
		}
		Self { pairs, quads }
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn derived_codes_match_the_standard() {
		let t = Tables::get();
		// ISO 11172-3 Table B.7, table 1: 00→"1", 01→"001", 10→"01", 11→"000".
		let t1 = t.pairs[1].as_ref().unwrap();
		assert_eq!(t1.max, 1);
		assert_eq!(t1.codes[0][0], (1, 1));
		assert_eq!(t1.codes[0][1], (1, 3));
		assert_eq!(t1.codes[1][0], (1, 2));
		assert_eq!(t1.codes[1][1], (0, 3));
		// Sizes of each table.
		let maxes: Vec<u8> = t.pairs.iter().map(|p| p.as_ref().map_or(0, |p| p.max)).collect();
		assert_eq!(&maxes[..16], &[0, 1, 2, 2, 0, 3, 3, 5, 5, 5, 7, 7, 7, 15, 0, 15]);
		assert!(maxes[16..].iter().all(|&m| m == 15));
		// Every code of a table is prefix-free and complete (Kraft sum 1).
		for p in t.pairs.iter().flatten() {
			let n = usize::from(p.max) + 1;
			let kraft: f64 = (0..n)
				.flat_map(|x| (0..n).map(move |y| (x, y)))
				.map(|(x, y)| 0.5f64.powi(i32::from(p.codes[x][y].1)))
				.sum();
			assert!((kraft - 1.0).abs() < 1e-9, "kraft {kraft}");
		}
		// count1 table A: 0000 → "1"; table B is 4-bit, inverted.
		assert_eq!(t.quads[0][0], (1, 1));
		assert_eq!(t.quads[1][0], (15, 4));
		assert_eq!(t.quads[1][15], (0, 4));
	}
}
