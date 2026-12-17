//! HEVC CABAC decoding engine (ITU-T H.265 §9.3.4.3; FFmpeg `cabac.h`,
//! `cabac_functions.h`, `hevc/cabac.c`).
//!
//! This is the same engine as H.264's (`h264/cabac.rs`): FFmpeg's
//! `CABAC_BITS == 16` design. `low` holds the 9-bit `ivlOffset` at bits
//! 17..=25, followed by up to 16 not-yet-consumed stream bits and a single
//! sentinel `1` bit marking where they end. Bytes are loaded two at a time
//! when the sentinel leaves the low 16 bits, so most bins never touch the
//! bitstream. A context decision is one table load
//! (`LPS_RANGE[(range & 0xC0) << 1 | state]`, which covers the range
//! quantisation and the context), a mask instead of an MPS/LPS branch, a
//! state update from FFmpeg's `mlps_state` layout, and one shift by
//! `lzcnt(range) - 23` to renormalise. The tables are shared with H.264
//! and built at compile time.
//!
//! The byte position is recoverable after a terminate bin
//! ([`Cabac::reinit_after_terminate`]), which is how PCM samples and new
//! tiles / WPP rows are located without entry point offsets.

use super::tables::{INIT_VALUES, NUM_CTX};
use crate::codecs::h264::cabac::{LPS_RANGE, MLPS_STATE};

const CABAC_BITS: u32 = 16;
const CABAC_MASK: u32 = (1 << CABAC_BITS) - 1;

/// `ceil(2^34 / r)`: `(a * RECIP[r]) >> 34 == a / r` for every `a < 2^25`
/// and `r < 512` (Granlund-Montgomery with N = 25, l = 9).
const RECIP_SHIFT: u32 = 34;
static RECIP: [u32; 512] = {
	let mut t = [0u32; 512];
	let mut r = 1;
	while r < 512 {
		t[r] = (1u64 << RECIP_SHIFT).div_ceil(r as u64) as u32;
		r += 1;
	}
	t
};

/// The next 16 bypass bins ([`Cabac::peek_bypass`]) plus what
/// [`Cabac::skip_bypass`] needs to consume some of them.
pub struct Peek {
	/// The bins, MSB first.
	pub q: u32,
	/// `low` scaled by 2^16 with two more bytes loaded.
	x: u64,
	/// Sentinel bit of `low`.
	t: u32,
}

/// Context states plus the persistent Rice statistics (saved together for
/// WPP). States are `pStateIdx << 1 | valMps`.
#[derive(Clone)]
pub struct Contexts {
	pub states: [u8; NUM_CTX],
	/// StatCoeff (persistent_rice_adaptation_enabled_flag), §9.3.2.2.
	pub stat_coeff: [u8; 4],
}

impl Contexts {
	/// 9.3.2.2: initialise every context for `init_type` and `qp`.
	pub fn new(init_type: usize, qp: i32) -> Self {
		let mut states = [0u8; NUM_CTX];
		let qp = qp.clamp(0, 51);
		for (s, &iv) in states.iter_mut().zip(INIT_VALUES[init_type].iter()) {
			let m = i32::from(iv >> 4) * 5 - 45;
			let n = (i32::from(iv & 15) << 3) - 16;
			let mut pre = 2 * (((m * qp) >> 4) + n) - 127;
			pre ^= pre >> 31;
			if pre > 124 {
				pre = 124 + (pre & 1);
			}
			*s = pre as u8;
		}
		Self { states, stat_coeff: [0; 4] }
	}
}

pub struct Cabac<'a> {
	data: &'a [u8],
	/// Next byte to load.
	pos: usize,
	low: u32,
	/// `ivlCurrRange`, 9 bits (256..=510 between bins).
	range: u32,
	pub ctx: Contexts,
}

impl<'a> Cabac<'a> {
	/// Starts the arithmetic decoder at byte `start` of `data`.
	pub fn new(data: &'a [u8], start: usize, ctx: Contexts) -> Self {
		let mut c = Self { data, pos: start, low: 0, range: 0x1FE, ctx };
		c.init_engine(start);
		c
	}

	#[inline(always)]
	fn byte(&self, at: usize) -> u32 {
		self.data.get(at).copied().map_or(0, u32::from)
	}

	/// The next two stream bytes as `b0 << 9 | b1 << 1` (zeros past the end).
	#[inline(always)]
	fn next_pair(&self) -> u32 {
		match self.data.get(self.pos..self.pos.wrapping_add(2)) {
			Some(&[a, b]) => (u32::from(a) << 9) | (u32::from(b) << 1),
			_ => (self.byte(self.pos) << 9) | (self.byte(self.pos.wrapping_add(1)) << 1),
		}
	}

	/// 9.3.2.5 at byte `start`: nine bits of `ivlOffset`, seven pending and
	/// the sentinel at bit 9 (FFmpeg's two-byte start).
	fn init_engine(&mut self, start: usize) {
		self.low = (self.byte(start) << 18) | (self.byte(start.saturating_add(1)) << 10) | (1 << 9);
		self.pos = start.saturating_add(2);
		self.range = 0x1FE;
	}

	/// `true` once the decoder has consumed bytes past the end of the data.
	pub fn overrun(&self) -> bool {
		self.pos > self.data.len() + 2
	}

	/// Loads two bytes when the sentinel sits exactly at bit 16 (after a
	/// one-bit shift: bypass and terminate bins).
	#[inline(always)]
	fn refill(&mut self) {
		self.low = self.low.wrapping_add(self.next_pair()).wrapping_sub(CABAC_MASK);
		self.pos = self.pos.wrapping_add(2);
	}

	/// Loads two bytes below the sentinel, wherever it is (FFmpeg
	/// `refill2`). Called when the low 16 bits of `low` are empty, i.e. the
	/// sentinel sits at bit 16 + i.
	#[inline(always)]
	fn refill2(&mut self) {
		let i = self.low.trailing_zeros().wrapping_sub(CABAC_BITS);
		let fill = self.next_pair().wrapping_sub(CABAC_MASK);
		self.low = self.low.wrapping_add(fill.wrapping_shl(i));
		self.pos = self.pos.wrapping_add(2);
	}

	/// DecodeDecision with context `idx` (9.3.4.3.2), branch-free apart from
	/// the refill (once per 16 bits): the LPS/MPS choice is a mask,
	/// renormalisation is one shift by `lzcnt(range) - 23` (FFmpeg
	/// `get_cabac_inline`). An out-of-range `idx` (never produced by the
	/// syntax) decodes as 0.
	#[inline(always)]
	pub fn decode(&mut self, idx: usize) -> bool {
		let Some(slot) = self.ctx.states.get_mut(idx) else {
			return false;
		};
		let s = u32::from(*slot);
		let lps = u32::from(LPS_RANGE[(((self.range & 0xC0) << 1) | (s & 0x7F)) as usize]);
		let range = self.range - lps;
		let scaled = range << (CABAC_BITS + 1);
		// All ones when ivlOffset >= ivlCurrRange (LPS). `low` never equals
		// `scaled`: the sentinel keeps a bit set below bit 17.
		let mask = ((scaled.wrapping_sub(self.low) as i32) >> 31) as u32;
		self.low -= scaled & mask;
		let range = range.wrapping_add(lps.wrapping_sub(range) & mask);
		let idx = (s ^ mask).wrapping_add(128) & 0xFF;
		*slot = MLPS_STATE[idx as usize];
		let shift = range.leading_zeros() - 23;
		self.range = range << shift;
		self.low <<= shift;
		if self.low & CABAC_MASK == 0 {
			self.refill2();
		}
		idx & 1 != 0
	}

	/// DecodeBypass (9.3.4.3.4).
	#[inline(always)]
	pub fn bypass(&mut self) -> bool {
		self.low <<= 1;
		if self.low & CABAC_MASK == 0 {
			self.refill();
		}
		let scaled = self.range << (CABAC_BITS + 1);
		let mask = ((scaled.wrapping_sub(self.low) as i32) >> 31) as u32;
		self.low -= scaled & mask;
		mask != 0
	}

	/// The next 16 bypass bins, MSB first, without consuming them.
	///
	/// While the range is constant, bypass bins are steps of restoring
	/// division of `low` by `range << 17`, so a run of them is one division:
	/// the quotient is the bins and the remainder the new `low`. The
	/// division is a multiply by a reciprocal ([`RECIP`]). `low` is first
	/// widened to 64 bits with the next two stream bytes loaded below the
	/// sentinel, so 17 or more pending bits cover the 16 bins.
	#[inline(always)]
	pub fn peek_bypass(&self) -> Peek {
		let t = self.low.trailing_zeros();
		// `low` scaled by 2^16: ivlOffset at bits 33..=41, sentinel at 16 + t.
		// Two more bytes go below it (refill2 at 64 bits): sentinel at t.
		let fill = u64::from(self.next_pair()).wrapping_sub(u64::from(CABAC_MASK));
		let x = (u64::from(self.low) << 16).wrapping_add(fill << t);
		// floor(x * 2^16 / (range << 33)); x >> 17 < range << 16 < 2^25.
		let a = x >> 17;
		let q = ((a * u64::from(RECIP[(self.range & 511) as usize])) >> RECIP_SHIFT) as u32;
		Peek { q, x, t }
	}

	/// Consumes the first `m` (1..=16) bins of `p`, leaving the engine as
	/// `m` calls to [`Cabac::bypass`] would (including when it refills).
	#[inline(always)]
	pub fn skip_bypass(&mut self, p: &Peek, m: u32) {
		debug_assert!((1..=16).contains(&m));
		// `q` has more than 16 bits only from a damaged start (ivlOffset >=
		// ivlCurrRange); the arithmetic wraps the same way then.
		let qm = p.q >> (16 - m);
		if p.t + m < CABAC_BITS {
			// No refill: the sentinel stays below bit 16.
			self.low = (self.low << m).wrapping_sub(qm.wrapping_mul(self.range) << (CABAC_BITS + 1));
		} else {
			let x = (p.x << m)
				.wrapping_sub(u64::from(qm).wrapping_mul(u64::from(self.range)) << (2 * CABAC_BITS + 1));
			self.low = (x >> CABAC_BITS) as u32;
			self.pos = self.pos.wrapping_add(2);
		}
	}

	/// `n` (<= 32) bypass bins, MSB first.
	#[inline(always)]
	pub fn bypass_bits(&mut self, n: u32) -> u32 {
		match n {
			0 => 0,
			1 => u32::from(self.bypass()),
			2..=16 => {
				let p = self.peek_bypass();
				self.skip_bypass(&p, n);
				(p.q >> (16 - n)) & (0xFFFF >> (16 - n))
			}
			_ => {
				let hi = self.bypass_bits(16);
				let lo = self.bypass_bits(n.min(32) - 16);
				hi << (n.min(32) - 16) | lo
			}
		}
	}

	/// coeff_abs_level_remaining (9.3.3.11): a unary prefix of up to 32
	/// bypass ones, then a fixed-length suffix of `rice` (prefix < 3) or
	/// `prefix - 3 + rice` bits. Values that fit in 16 bins (nearly all)
	/// come from one [`Cabac::peek_bypass`].
	#[inline(always)]
	pub fn coeff_abs_level_remaining(&mut self, rice: u32) -> u32 {
		let p = self.peek_bypass();
		// Leading ones of the 16 bins.
		let prefix = (!(p.q << 16)).leading_zeros();
		if prefix < 3 {
			let need = prefix + 1 + rice;
			if need <= 16 {
				self.skip_bypass(&p, need);
				let suffix = (p.q >> (16 - need)) & ((1 << rice) - 1);
				return (prefix << rice) + suffix;
			}
		} else if prefix < 16 {
			let k = prefix - 3 + rice;
			let need = prefix + 1 + k;
			if need <= 16 {
				self.skip_bypass(&p, need);
				let suffix = (p.q >> (16 - need)) & ((1 << k) - 1);
				return (((1 << (prefix - 3)) + 3 - 1) << rice) + suffix;
			}
		}
		self.coeff_abs_level_remaining_slow(rice)
	}

	#[cold]
	fn coeff_abs_level_remaining_slow(&mut self, rice: u32) -> u32 {
		let mut prefix = 0u32;
		while prefix < 32 && self.bypass() {
			prefix += 1;
		}
		if prefix < 3 {
			(prefix << rice) + self.bypass_bits(rice)
		} else {
			let k = (prefix - 3 + rice).min(31);
			let suffix = self.bypass_bits(k);
			(((1u32 << (prefix - 3).min(31)) + 3 - 1) << rice).wrapping_add(suffix)
		}
	}

	/// DecodeTerminate (9.3.4.3.5).
	#[inline]
	pub fn terminate(&mut self) -> bool {
		self.range -= 2;
		if self.low < self.range << (CABAC_BITS + 1) {
			let shift = u32::from(self.range < 0x100);
			self.range <<= shift;
			self.low <<= shift;
			if self.low & CABAC_MASK == 0 {
				self.refill();
			}
			false
		} else {
			true
		}
	}

	/// Byte position of the bitstream right after a terminate bin that
	/// returned 1 (FFmpeg `skip_bytes(c, 0)`).
	pub fn byte_position(&self) -> usize {
		let mut p = self.pos;
		if self.low & 1 != 0 {
			p -= 1;
		}
		if self.low & 0x1FF != 0 {
			p -= 1;
		}
		p
	}

	/// Restarts the engine at byte `start` with contexts `ctx` (a new
	/// substream).
	pub fn restart(&mut self, start: usize, ctx: Contexts) {
		self.ctx = ctx;
		self.init_engine(start);
	}

	/// Restarts the engine at the byte after the last terminate (new
	/// substream: tile or WPP row), keeping the contexts.
	pub fn reinit_after_terminate(&mut self) {
		let p = self.byte_position();
		self.init_engine(p);
	}

	/// Reads `n` raw bytes after a terminate (PCM samples), returning them
	/// and restarting the engine after them.
	pub fn take_raw(&mut self, n: usize) -> &'a [u8] {
		let p = self.byte_position().min(self.data.len());
		let end = (p + n).min(self.data.len());
		let raw = &self.data[p..end];
		self.init_engine(p + n);
		raw
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	use crate::codecs::bitstream::BitWriter;
	use crate::codecs::h264::cabac::NUM_CTX as H264_NUM_CTX;
	use crate::codecs::h264::encoder::cabac::{Bins, CabacWriter};

	#[test]
	fn init_states_are_in_range() {
		for t in 0..3 {
			for qp in [0, 26, 51] {
				let c = Contexts::new(t, qp);
				assert!(c.states.iter().all(|&s| s < 128));
			}
		}
	}

	#[test]
	fn bypass_reads_raw_bits_after_init() {
		// With range 510 the first bypass bins follow the data's top bits
		// closely; this just checks the engine runs off the end safely.
		let data = [0xA5u8; 8];
		let mut c = Cabac::new(&data, 0, Contexts::new(0, 26));
		for _ in 0..200 {
			c.bypass();
		}
		assert!(c.overrun());
	}

	#[derive(Clone, Copy, Debug, PartialEq)]
	enum Op {
		Decision(usize, bool),
		Bypass(bool),
		/// `n` bypass bins through `bypass_bits`.
		Bits(u32, u32),
		Terminate(bool),
		/// pcm_flag / end_of_subset_one_bit: a terminate bin of 1, then raw
		/// bytes, then a fresh engine.
		Raw(u8, usize),
	}

	fn random_ops(seed: u64, n: usize) -> Vec<Op> {
		let mut x = seed;
		let mut next = move || {
			x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			(x >> 33) as u32
		};
		(0..n)
			.map(|_| match next() % 100 {
				0..=64 => {
					let ctx = (next() % 9) as usize * 23 % NUM_CTX;
					// Context-dependent bias: 50% up to ~99% ones.
					let p = 50 + (ctx as u32 % 50);
					Op::Decision(ctx, next() % 100 < p)
				}
				65..=84 => Op::Bypass(next() & 1 != 0),
				85..=95 => {
					let n = next() % 33;
					let v = if n == 0 { 0 } else { next() & (u32::MAX >> (32 - n)) };
					Op::Bits(n, v)
				}
				96..=98 => Op::Terminate(false),
				_ => Op::Raw(next() as u8, (next() % 40) as usize),
			})
			.collect()
	}

	fn writer_states(ctx: &Contexts) -> [u8; H264_NUM_CTX] {
		let mut s = [0u8; H264_NUM_CTX];
		s[..NUM_CTX].copy_from_slice(&ctx.states);
		s
	}

	fn encode(ops: &[Op], ctx: &Contexts) -> Vec<u8> {
		let mut w = CabacWriter::new(BitWriter::new(), writer_states(ctx));
		for &op in ops {
			match op {
				Op::Decision(c, b) => w.decision(c, b),
				Op::Bypass(b) => w.bypass(b),
				Op::Bits(n, v) => {
					for k in (0..n).rev() {
						w.bypass(v >> k & 1 != 0);
					}
				}
				Op::Terminate(b) => w.terminate(b),
				Op::Raw(v, len) => {
					w.terminate(true);
					let (states, mut bw) = (w.states, w.w);
					bw.align_zero();
					bw.put_bytes(&vec![v; len]);
					w = CabacWriter::new(bw, states);
				}
			}
		}
		w.finish()
	}

	/// Every bin the §9.3.4 encoder writes (H.264's encoder: the arithmetic
	/// coder is the same) decodes back, `bypass_bits` agrees with single
	/// bypass bins on every length, the engine lands on the right byte after
	/// a terminate (PCM samples, substream ends) and resumes there.
	#[test]
	fn engine_round_trips_encoder_bins() {
		for seed in 0..40u64 {
			let qp = (seed * 7 % 52) as i32;
			let ctx = Contexts::new((seed % 3) as usize, qp);
			let ops = random_ops(seed, 20_000);
			let data = encode(&ops, &ctx);
			let mut c = Cabac::new(&data, 0, ctx);
			for (k, &op) in ops.iter().enumerate() {
				let got = match op {
					Op::Decision(ctx, _) => Op::Decision(ctx, c.decode(ctx)),
					Op::Bypass(_) => Op::Bypass(c.bypass()),
					Op::Bits(n, _) => Op::Bits(n, c.bypass_bits(n)),
					Op::Terminate(_) => Op::Terminate(c.terminate()),
					Op::Raw(v, len) => {
						assert!(c.terminate(), "seed {seed} bin {k}: terminate");
						let raw = c.take_raw(len);
						assert_eq!(raw.len(), len, "seed {seed} bin {k}");
						assert!(raw.iter().all(|&b| b == v), "seed {seed} bin {k}: raw bytes");
						op
					}
				};
				assert_eq!(got, op, "seed {seed} bin {k}");
			}
			assert!(c.terminate(), "seed {seed}: end_of_slice_segment_flag");
			assert!(!c.overrun(), "seed {seed}: overrun");
		}
	}

	/// The reciprocals divide exactly over the whole range they are used on.
	#[test]
	fn reciprocal_division_is_exact() {
		let mut x = 12345u64;
		for r in 256..512u64 {
			let check = |a: u64| {
				assert_eq!((a * u64::from(RECIP[r as usize])) >> RECIP_SHIFT, a / r, "{a} / {r}");
			};
			for k in 0..(1u64 << 25) / r {
				check(k * r);
				check(k * r + r - 1);
			}
			for _ in 0..2000 {
				x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
				check((x >> 39) & ((1 << 25) - 1));
			}
		}
	}

	/// coeff_abs_level_remaining agrees with the bin-by-bin definition for
	/// every Rice parameter and prefix length, including the slow path.
	#[test]
	fn level_remaining_matches_bins() {
		let ctx = Contexts::new(0, 26);
		let mut w = CabacWriter::new(BitWriter::new(), writer_states(&ctx));
		let mut cases = Vec::new();
		let mut x = 99u64;
		for i in 0..60_000u32 {
			x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			let rice = (x >> 60) as u32 % 6 + if i % 50 == 0 { 10 } else { 0 };
			let prefix = match (x >> 40) % 16 {
				0..=8 => (x >> 33) as u32 % 3,
				9..=13 => 3 + (x >> 33) as u32 % 6,
				_ => 9 + (x >> 33) as u32 % 16,
			};
			let rice = if prefix >= 9 { rice % 6 } else { rice };
			let k = if prefix < 3 { rice } else { prefix - 3 + rice };
			let suffix = if k == 0 { 0 } else { ((x >> 8) as u32) & (u32::MAX >> (32 - k)) };
			for _ in 0..prefix {
				w.bypass(true);
			}
			if prefix < 32 {
				w.bypass(false);
			}
			for b in (0..k).rev() {
				w.bypass(suffix >> b & 1 != 0);
			}
			let v = if prefix < 3 {
				(prefix << rice) + suffix
			} else {
				(((1u32 << (prefix - 3)) + 2) << rice).wrapping_add(suffix)
			};
			cases.push((rice, v));
			// Interleave a context bin so the range moves.
			w.decision(7, i % 3 == 0);
		}
		w.terminate(true);
		let data = w.finish();
		let mut c = Cabac::new(&data, 0, ctx);
		for (i, &(rice, v)) in cases.iter().enumerate() {
			assert_eq!(c.coeff_abs_level_remaining(rice), v, "case {i}");
			assert_eq!(c.decode(7), i % 3 == 0, "case {i}");
		}
		assert!(c.terminate());
	}

	/// Truncated data reads as zeros and is reported, without panicking.
	#[test]
	fn truncated_data_overruns() {
		let ctx = Contexts::new(1, 30);
		let ops = random_ops(7, 5_000);
		let data = encode(&ops, &ctx);
		let cut = &data[..data.len() / 3];
		let mut c = Cabac::new(cut, 0, ctx);
		for _ in 0..cut.len() * 8 + 256 {
			c.decode(5);
			c.bypass_bits(7);
		}
		assert!(c.overrun());
	}
}
