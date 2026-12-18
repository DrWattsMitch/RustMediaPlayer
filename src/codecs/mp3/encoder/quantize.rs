//! Quantisation and Huffman bit counting: ISO 11172-3 Annex C's two nested
//! rate loops.
//!
//! * The inner loop finds the smallest `global_gain` (finest step) whose
//!   Huffman-coded size fits the granule's bit budget.
//! * The outer loop measures the quantisation noise of every scalefactor
//!   band against the psychoacoustic model's allowed noise and amplifies
//!   (raises the scalefactor of) each band that is too noisy, then runs
//!   the inner loop again. It keeps the best attempt (fewest bands over
//!   their threshold, then least total excess), as LAME does, rather than
//!   the last one.
//!
//! Bit counting picks, for the big-values region, the best of the 30
//! tables for each of the three regions over every possible region split
//! (prefix sums make the exhaustive search cheap), and the cheaper of the
//! two count1 tables. Quantisation uses `ix = ⌊(|x| / step)^0.75 + 0.4054⌋`
//! with `|x|^0.75` computed once per granule.

use std::sync::OnceLock;

use super::huffman::Tables;
use super::psy::BANDS;
use super::Bands;

/// Largest value a big-values table can code (15 + 13 linbits).
pub const MAX_IX: i32 = 15 + 8191;
/// Bands with a scalefactor (band 21 has none).
pub const SF_BANDS: usize = 21;
/// `pretab` of ISO 11172-3 Table B.6 (bands 11..20 only).
const PRETAB: [u8; SF_BANDS] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2];
/// `(slen1, slen2)` by `scalefac_compress` (Table B.?: MPEG-1).
pub const SLEN: [(u8, u8); 16] = [
	(0, 0),
	(0, 1),
	(0, 2),
	(0, 3),
	(3, 0),
	(1, 1),
	(1, 2),
	(1, 3),
	(2, 1),
	(2, 2),
	(2, 3),
	(3, 1),
	(3, 2),
	(3, 3),
	(4, 2),
	(4, 3),
];
const MAX_OUTER_ITERATIONS: usize = 40;

/// Tables usable for big values: (table, largest direct value). 16 and 24
/// stand for their linbits families.
const CLASSES: [(u8, u8); 15] = [
	(1, 1),
	(2, 2),
	(3, 2),
	(5, 3),
	(6, 3),
	(7, 5),
	(8, 5),
	(9, 5),
	(10, 7),
	(11, 7),
	(12, 7),
	(13, 15),
	(15, 15),
	(16, 15),
	(24, 15),
];
const ESC16: usize = 13;
const ESC24: usize = 14;
const LINBITS16: [u8; 8] = [1, 2, 3, 4, 6, 8, 10, 13];
const LINBITS24: [u8; 8] = [4, 5, 6, 7, 8, 9, 11, 13];

/// `|i|^(4/3)` for every codable value.
fn pow43() -> &'static [f32] {
	static T: OnceLock<Vec<f32>> = OnceLock::new();
	T.get_or_init(|| (0..=MAX_IX).map(|i| (i as f32).powf(4.0 / 3.0)).collect())
}

/// Code lengths of each class, flattened `x * 16 + y`.
fn lengths() -> &'static [[u8; 256]; 15] {
	static T: OnceLock<[[u8; 256]; 15]> = OnceLock::new();
	T.get_or_init(|| {
		let tables = Tables::get();
		std::array::from_fn(|c| {
			let p = tables.pairs[usize::from(CLASSES[c].0)].as_ref().expect("big-values table");
			std::array::from_fn(|i| p.codes[i / 16][i % 16].1)
		})
	})
}

/// How one granule of one channel is coded.
#[derive(Debug, Clone)]
pub struct Coding {
	pub ix: [i32; 576],
	pub global_gain: u8,
	/// Scalefactors as transmitted (after removing `pretab` if `preflag`).
	pub sf: [u8; SF_BANDS],
	pub preflag: bool,
	pub scalefac_compress: u8,
	pub layout: Layout,
	/// Scalefactor bits.
	pub part2: u32,
}

impl Coding {
	pub fn part2_3(&self) -> u32 {
		self.part2 + self.layout.bits
	}

	/// An all-zero granule (silence or no bits).
	pub fn silent() -> Self {
		Self {
			ix: [0; 576],
			global_gain: 0,
			sf: [0; SF_BANDS],
			preflag: false,
			scalefac_compress: 0,
			layout: Layout::default(),
			part2: 0,
		}
	}
}

/// Big-values / count1 partition and table choices.
#[derive(Debug, Clone, Copy, Default)]
pub struct Layout {
	/// Pairs in the big-values region.
	pub big_values: u16,
	/// Quadruples in the count1 region.
	pub count1: u16,
	pub count1_table: bool,
	pub table_select: [u8; 3],
	pub region0_count: u8,
	pub region1_count: u8,
	/// Huffman bits (big values + count1, with signs and linbits).
	pub bits: u32,
}

/// Bits for scalefactors `sf` (already pretab-adjusted), and the cheapest
/// `scalefac_compress`; `None` if they don't fit any.
pub fn scalefactor_bits(sf: &[u8; SF_BANDS]) -> Option<(u32, u8)> {
	let max1 = sf[..11].iter().copied().max().unwrap_or(0);
	let max2 = sf[11..].iter().copied().max().unwrap_or(0);
	SLEN.iter()
		.enumerate()
		.filter(|&(_, &(s1, s2))| u32::from(max1) < 1 << s1 && u32::from(max2) < 1 << s2)
		.map(|(i, &(s1, s2))| (11 * u32::from(s1) + 10 * u32::from(s2), i as u8))
		.min()
}

/// Smallest linbits of a family that codes `max` (> 15).
fn linbits_for(family: &[u8; 8], max: i32) -> Option<(usize, u8)> {
	let need = 32 - ((max - 15) as u32).leading_zeros();
	family.iter().position(|&l| u32::from(l) >= need).map(|i| (i, family[i]))
}

/// Huffman bits and the best region split / tables for quantised `ix`.
pub fn count_bits(bands: &Bands, ix: &[i32; 576]) -> Option<Layout> {
	// Zero region (pairs), then count1 (quads of 0/1).
	let mut end = 576;
	while end >= 2 && ix[end - 1] == 0 && ix[end - 2] == 0 {
		end -= 2;
	}
	// Quads align to the end of the zero region: round it up to a multiple
	// of 4 (zeros are free to include) so a trailing pair can join count1.
	end = end.next_multiple_of(4);
	let mut start = end;
	let mut count1_bits = [0u32; 2];
	let mut count1 = 0u16;
	let tables = Tables::get();
	while start >= 4 && ix[start - 4..start].iter().all(|&v| v <= 1) {
		let q = &ix[start - 4..start];
		let index = (q[0] << 3 | q[1] << 2 | q[2] << 1 | q[3]) as usize;
		let signs = q.iter().sum::<i32>() as u32;
		count1_bits[0] += u32::from(tables.quads[0][index].1) + signs;
		count1_bits[1] += u32::from(tables.quads[1][index].1) + signs;
		count1 += 1;
		start -= 4;
	}
	let big = start; // coefficients in the big-values region
	let count1_table = count1_bits[1] < count1_bits[0];
	let mut layout = Layout {
		big_values: (big / 2) as u16,
		count1,
		count1_table,
		bits: count1_bits[usize::from(count1_table)],
		..Layout::default()
	};
	if big == 0 {
		return Some(layout);
	}

	// Per-band costs of every class (u32::MAX: can't code the band).
	let lens = lengths();
	let mut nb = 0usize;
	let mut cost = [[0u32; 15]; BANDS];
	let mut esc = [0u32; BANDS];
	let mut band_max = [0i32; BANDS];
	let mut signs = 0u32;
	for b in 0..BANDS {
		let (lo, hi) = bands.range(b);
		if lo >= big {
			break;
		}
		nb = b + 1;
		let hi = hi.min(big);
		let vals = &ix[lo..hi];
		let max = vals.iter().copied().max().unwrap_or(0);
		if max > MAX_IX {
			return None;
		}
		band_max[b] = max;
		let mut c = [0u32; 15];
		for pair in vals.chunks_exact(2) {
			let (x, y) = (pair[0], pair[1]);
			signs += u32::from(x != 0) + u32::from(y != 0);
			let (ex, ey) = (x.min(15) as usize, y.min(15) as usize);
			esc[b] += u32::from(x >= 15) + u32::from(y >= 15);
			let i = ex * 16 + ey;
			for (k, ck) in c.iter_mut().enumerate() {
				if i32::from(CLASSES[k].1) >= max.min(15) || k >= ESC16 {
					*ck += u32::from(lens[k][i]);
				}
			}
		}
		for (k, ck) in c.iter_mut().enumerate() {
			if k < ESC16 && i32::from(CLASSES[k].1) < max {
				*ck = u32::MAX;
			}
		}
		cost[b] = c;
	}

	// Cost of coding bands [a, b) with one table: (bits, table_select).
	let region = |a: usize, b: usize| -> (u32, u8) {
		if a >= b {
			return (0, 0);
		}
		let max = band_max[a..b].iter().copied().max().unwrap_or(0);
		if max == 0 {
			return (0, 0);
		}
		let sum = |k: usize| -> u64 { cost[a..b].iter().map(|c| u64::from(c[k])).sum() };
		let mut best = (u64::MAX, 0u8);
		if max <= 15 {
			for (k, &(t, _)) in CLASSES.iter().enumerate().take(ESC16) {
				let s = sum(k);
				if s < best.0 {
					best = (s, t);
				}
			}
			if best.0 != u64::MAX {
				return (best.0 as u32, best.1);
			}
		}
		let escapes: u64 = esc[a..b].iter().map(|&e| u64::from(e)).sum();
		for (k, family, base) in [(ESC16, &LINBITS16, 16u8), (ESC24, &LINBITS24, 24u8)] {
			let (i, l) = if max < 15 {
				(0, family[0])
			} else {
				match linbits_for(family, max.max(16)) {
					Some(v) => v,
					None => continue,
				}
			};
			let s = sum(k) + escapes * u64::from(l);
			if s < best.0 {
				best = (s, base + i as u8);
			}
		}
		(best.0.min(u64::from(u32::MAX)) as u32, best.1)
	};

	let mut best: Option<(u32, [u8; 3], u8, u8)> = None;
	let r0_max = (nb - 1).min(15);
	for r0 in 0..=r0_max {
		let a = r0 + 1;
		let (c0, t0) = region(0, a);
		if best.is_some_and(|b| c0 >= b.0) {
			continue;
		}
		let r1_max = if a >= nb { 0 } else { (nb - a - 1).min(7) };
		for r1 in 0..=r1_max {
			let b = (a + r1 + 1).min(nb);
			let (c1, t1) = region(a, b);
			let (c2, t2) = region(b, nb);
			let total = u64::from(c0) + u64::from(c1) + u64::from(c2);
			if total < best.map_or(u64::MAX, |b| u64::from(b.0)) {
				best = Some((total as u32, [t0, t1, t2], r0 as u8, r1 as u8));
			}
		}
	}
	let (bits, tables, r0, r1) = best?;
	layout.table_select = tables;
	layout.region0_count = r0;
	layout.region1_count = r1;
	layout.bits += bits + signs;
	Some(layout)
}

pub struct Quantizer<'a> {
	bands: &'a Bands,
	xr34: [f32; 576],
	xr_abs: [f32; 576],
}

impl<'a> Quantizer<'a> {
	/// `xr`: coefficients in the standard domain.
	pub fn new(bands: &'a Bands, xr: &[f32; 576]) -> Self {
		let xr_abs = xr.map(f32::abs);
		Self { bands, xr34: xr_abs.map(|v| v.sqrt() * v.sqrt().sqrt()), xr_abs }
	}

	/// Quantises with `global_gain` and band amplifications `amp`
	/// (scalefactor + pretab). Returns the largest value.
	fn quantize(&self, gain: u8, amp: &[u8; BANDS], ix: &mut [i32; 576]) -> i32 {
		let mut max = 0;
		for b in 0..BANDS {
			let (lo, hi) = self.bands.range(b);
			let e = -0.1875 * (f32::from(gain) - 210.0) + 0.375 * f32::from(amp[b]);
			let q = e.exp2();
			for (o, &v) in ix[lo..hi].iter_mut().zip(&self.xr34[lo..hi]) {
				let i = (v * q + 0.4054) as i32;
				*o = i;
				max = max.max(i);
			}
		}
		max
	}

	/// Inner loop: smallest gain whose coding fits `max_bits`.
	fn inner(&self, amp: &[u8; BANDS], max_bits: u32, ix: &mut [i32; 576]) -> (u8, Layout) {
		let fits = |gain: u8, ix: &mut [i32; 576]| -> Option<Layout> {
			if self.quantize(gain, amp, ix) > MAX_IX {
				return None;
			}
			count_bits(self.bands, ix).filter(|l| l.bits <= max_bits)
		};
		// Binary search over 0..=255 (bits fall as the gain rises).
		let (mut lo, mut hi) = (0u16, 255u16);
		while lo < hi {
			let mid = (lo + hi) / 2;
			if fits(mid as u8, ix).is_some() {
				hi = mid;
			} else {
				lo = mid + 1;
			}
		}
		let mut gain = lo as u8;
		loop {
			if let Some(layout) = fits(gain, ix) {
				return (gain, layout);
			}
			if gain == 255 {
				// Can't happen for sane budgets: code nothing.
				ix.fill(0);
				return (255, Layout::default());
			}
			gain += 1;
		}
	}

	/// Noise energy of each band for the quantised values.
	fn noise(&self, gain: u8, amp: &[u8; BANDS], ix: &[i32; 576]) -> [f32; BANDS] {
		let p = pow43();
		let mut out = [0f32; BANDS];
		for (b, o) in out.iter_mut().enumerate() {
			let (lo, hi) = self.bands.range(b);
			let step = ((f32::from(gain) - 210.0) * 0.25 - 0.5 * f32::from(amp[b])).exp2();
			let mut n = 0f32;
			for k in lo..hi {
				let d = self.xr_abs[k] - p[ix[k] as usize] * step;
				n += d * d;
			}
			*o = n;
		}
		out
	}

	/// The outer loop: the best coding within `max_bits` (part 2 + 3),
	/// given the allowed noise energy `thr` of each band.
	pub fn code(&self, thr: &[f32; BANDS], max_bits: u32) -> Coding {
		let mut sf = [0u8; SF_BANDS];
		let mut ix = [0i32; 576];
		let mut best: Option<(usize, f32, Coding)> = None;
		for _ in 0..MAX_OUTER_ITERATIONS {
			let Some((part2, compress)) = scalefactor_bits(&sf) else { break };
			if part2 >= max_bits {
				break;
			}
			let mut amp = [0u8; BANDS];
			amp[..SF_BANDS].copy_from_slice(&sf);
			let (gain, layout) = self.inner(&amp, max_bits - part2, &mut ix);
			let noise = self.noise(gain, &amp, &ix);
			let mut over = 0usize;
			let mut excess = 0f32;
			let mut amplify = [false; SF_BANDS];
			for b in 0..BANDS {
				let ratio = noise[b] / thr[b].max(1e-12);
				if ratio > 1.0 {
					over += 1;
					excess += ratio.log10();
					if b < SF_BANDS {
						amplify[b] = true;
					}
				}
			}
			if best.as_ref().is_none_or(|(o, e, _)| (over, excess) < (*o, *e)) {
				let coding = Coding {
					ix,
					global_gain: gain,
					sf,
					preflag: false,
					scalefac_compress: compress,
					layout,
					part2,
				};
				best = Some((over, excess, coding));
			}
			if over == 0 {
				break;
			}
			// Amplify every band that is too noisy; stop at the limits of
			// the scalefactor field widths (4 bits, then 3).
			let mut changed = false;
			for b in 0..SF_BANDS {
				if amplify[b] {
					let limit = if b < 11 { 15 } else { 7 };
					if sf[b] >= limit {
						changed = false;
						break;
					}
					sf[b] += 1;
					changed = true;
				}
			}
			if !changed || sf.iter().zip(&amplify).all(|(_, &a)| a) {
				break;
			}
		}
		let mut coding = best.map_or_else(Coding::silent, |b| b.2);
		apply_preflag(&mut coding);
		coding
	}
}

/// Moves a common high-band amplification into `preflag`, when that makes
/// the scalefactors cheaper. Lossless: the decoder adds `pretab` back.
fn apply_preflag(c: &mut Coding) {
	if c.layout.bits == 0 && c.layout.big_values == 0 && c.layout.count1 == 0 {
		return;
	}
	if !(11..SF_BANDS).all(|b| c.sf[b] >= PRETAB[b]) {
		return;
	}
	let mut sf = c.sf;
	for b in 11..SF_BANDS {
		sf[b] -= PRETAB[b];
	}
	if let Some((bits, compress)) = scalefactor_bits(&sf) {
		if bits < c.part2 {
			c.sf = sf;
			c.preflag = true;
			c.scalefac_compress = compress;
			c.part2 = bits;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn scalefactor_bits_pick_the_cheapest_widths() {
		let mut sf = [0u8; SF_BANDS];
		assert_eq!(scalefactor_bits(&sf), Some((0, 0)));
		sf[3] = 5; // slen1 3
		assert_eq!(scalefactor_bits(&sf), Some((33, 4)));
		sf[15] = 1; // slen2 1 → (3,1)
		assert_eq!(scalefactor_bits(&sf), Some((43, 11)));
		sf[0] = 16;
		assert_eq!(scalefactor_bits(&sf), None);
	}

	#[test]
	fn count_bits_partitions_regions() {
		let bands = Bands::new(44_100);
		let mut ix = [0i32; 576];
		assert_eq!(count_bits(&bands, &ix).unwrap().bits, 0);
		// One count1 quad: 1 0 0 0 → table A code + 1 sign.
		ix[0] = 1;
		let l = count_bits(&bands, &ix).unwrap();
		assert_eq!((l.big_values, l.count1), (0, 1));
		// A big value forces a pair region.
		ix[1] = 3;
		ix[40] = 20;
		let l = count_bits(&bands, &ix).unwrap();
		assert_eq!(l.big_values, 22);
		assert!(l.table_select.iter().any(|&t| t >= 16));
	}
}
