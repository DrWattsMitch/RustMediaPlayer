//! CABAC arithmetic decoding engine and residual decoding (ISO/IEC 14496-10
//! §9.3; FFmpeg `cabac.c`, `h264_cabac.c`).
//!
//! The engine is FFmpeg's `CABAC_BITS == 16` design (`cabac_functions.h`):
//! `codIOffset` is kept scaled by 2^17 with up to 16 pre-loaded stream bits
//! below it, renormalisation is a single variable shift, and the MPS/LPS
//! choice is a mask rather than a branch. It is bit-exact with §9.3.3.2.
//! Context states are stored as `pStateIdx << 1 | valMPS`.

use super::slice::SliceType;
use super::tables::{CABAC_INIT, RANGE_LPS_TABLE, TRANS_IDX_TABLE};
use crate::codecs::bitstream::BitReader;

pub const NUM_CTX: usize = 460;
/// Coefficient levels beyond this cannot occur in conforming streams of
/// any bit depth (the spec bounds them to 8 + 14 bits); damaged data is
/// clamped here.
pub const MAX_LEVEL: u32 = 1 << 22;

/// ctxIdxOffsets (Table 9-34).
pub mod ctx {
	pub const MB_TYPE_I: usize = 3;
	pub const MB_SKIP_P: usize = 11;
	pub const MB_TYPE_P: usize = 14;
	pub const MB_TYPE_P_INTRA: usize = 17;
	pub const SUB_MB_P: usize = 21;
	pub const MB_SKIP_B: usize = 24;
	pub const MB_TYPE_B: usize = 27;
	pub const MB_TYPE_B_INTRA: usize = 32;
	pub const SUB_MB_B: usize = 36;
	pub const MVD_X: usize = 40;
	pub const MVD_Y: usize = 47;
	pub const REF_IDX: usize = 54;
	pub const QP_DELTA: usize = 60;
	pub const CHROMA_PRED: usize = 64;
	pub const PREV_INTRA: usize = 68;
	pub const REM_INTRA: usize = 69;
	pub const CBP_LUMA: usize = 73;
	pub const CBP_CHROMA: usize = 77;
	pub const CBF: usize = 85;
	pub const SIG: usize = 105;
	pub const LAST: usize = 166;
	pub const MB_FIELD: usize = 70;
	pub const SIG_FIELD: usize = 277;
	pub const LAST_FIELD: usize = 338;
	pub const ABS: usize = 227;
	pub const TRANSFORM_8X8: usize = 399;
	pub const SIG_8X8: usize = 402;
	pub const LAST_8X8: usize = 417;
	pub const ABS_8X8: usize = 426;
	pub const SIG_8X8_FIELD: usize = 436;
	pub const LAST_8X8_FIELD: usize = 451;
}

/// Residual block categories (`ctxBlockCat`, Table 9-42).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockCat {
	LumaDc = 0,
	LumaAc = 1,
	Luma4x4 = 2,
	ChromaDc = 3,
	ChromaAc = 4,
	Luma8x8 = 5,
}

const CBF_OFFSET: [usize; 5] = [0, 4, 8, 12, 16];
const SIG_OFFSET: [usize; 5] = [0, 15, 29, 44, 47];
const ABS_OFFSET: [usize; 5] = [0, 10, 20, 30, 39];

/// `low` holds the 9-bit `codIOffset` at bits 17..=25 (as FFmpeg's
/// `CABAC_BITS == 16` engine does), followed by not-yet-consumed stream
/// bits and a single sentinel `1` bit marking where they end. Bytes are
/// loaded two at a time when the sentinel leaves the low 16 bits, so most
/// bins never touch the bitstream.
/// Context increment = scan position (4x4 blocks, 4:2:0 chroma DC).
const IDENTITY_CTX: [u8; 63] = {
	let mut t = [0u8; 63];
	let mut i = 0;
	while i < 63 {
		t[i] = i as u8;
		i += 1;
	}
	t
};

/// 4:2:2 chroma DC (8 coefficients): Min(i / 2, 2).
const CHROMA_DC422_CTX: [u8; 7] = [0, 0, 1, 1, 2, 2, 2];

const CABAC_BITS: u32 = 16;
const CABAC_MASK: u32 = (1 << CABAC_BITS) - 1;

/// `rangeTabLPS` indexed by `(codIRange & 0xC0) << 1 | state`, with
/// `state = pStateIdx << 1 | valMPS`: one load per bin covers both the
/// range quantisation and the context (FFmpeg `ff_h264_lps_range`).
pub(crate) static LPS_RANGE: [u8; 512] = {
	let mut t = [0u8; 512];
	let mut s = 0;
	while s < 64 {
		let mut q = 0;
		while q < 4 {
			let v = RANGE_LPS_TABLE[s][q];
			t[q * 128 + 2 * s] = v;
			t[q * 128 + 2 * s + 1] = v;
			q += 1;
		}
		s += 1;
	}
	t
};

/// Next context state after a bin (FFmpeg `ff_h264_mlps_state`):
/// `MLPS_STATE[128 + state]` after an MPS and `MLPS_STATE[127 - state]`
/// (`128 + !state` in 8 bits) after an LPS, so the decoder picks the row
/// with an XOR instead of a branch. Bit 0 of the index is the decoded bin.
pub(crate) static MLPS_STATE: [u8; 256] = {
	let mut t = [0u8; 256];
	let mut s = 0;
	while s < 64 {
		let (lps, mps) = TRANS_IDX_TABLE[s];
		t[128 + 2 * s] = 2 * mps;
		t[128 + 2 * s + 1] = 2 * mps + 1;
		// pStateIdx 0 swaps valMPS on an LPS.
		let (lps0, lps1) = if s == 0 { (1, 0) } else { (2 * lps, 2 * lps + 1) };
		t[127 - 2 * s] = lps0;
		t[127 - 2 * s - 1] = lps1;
		s += 1;
	}
	t
};

pub struct Cabac<'a> {
	data: &'a [u8],
	/// Next byte to load into `low`.
	pos: usize,
	low: u32,
	/// `codIRange`, 9 bits (256..=510 between bins).
	range: u32,
	states: [u8; NUM_CTX],
	/// The current macroblock is field-coded (field picture or MBAFF field
	/// macroblock): coefficients use the field significance contexts.
	pub field: bool,
}

impl<'a> Cabac<'a> {
	/// Initialises contexts (9.3.1.1) and the decoding engine (9.3.1.2) at
	/// the byte-aligned start of slice data.
	pub fn new(
		data: &'a [u8],
		bit_pos: usize,
		slice_type: SliceType,
		init_idc: usize,
		qp: i32,
	) -> Self {
		let column = if slice_type == SliceType::I { 0 } else { init_idc + 1 };
		let qp = qp.clamp(0, 51);
		let mut states = [0u8; NUM_CTX];
		for (state, init) in states.iter_mut().zip(CABAC_INIT.iter()) {
			let (m, n) = init[column];
			let pre = (((i32::from(m) * qp) >> 4) + i32::from(n)).clamp(1, 126);
			*state = if pre <= 63 { ((63 - pre) << 1) as u8 } else { (((pre - 64) << 1) | 1) as u8 };
		}
		let mut c = Self { data, pos: 0, low: 0, range: 510, states, field: false };
		c.init_engine(bit_pos.div_ceil(8));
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

	/// 9.3.1.2 at byte `start`: nine bits of `codIOffset` and 15 pending.
	fn init_engine(&mut self, start: usize) {
		self.pos = start;
		self.low = (self.byte(start) << 18)
			| (self.byte(start.saturating_add(1)) << 10)
			| (self.byte(start.saturating_add(2)) << 2)
			| 2;
		self.pos = start.saturating_add(3);
		self.range = 510;
	}

	/// Bits of slice data consumed so far (9.3.3.2.2's bit pointer): bytes
	/// loaded, less the pending bits above the sentinel.
	#[inline]
	fn bit_pos(&self) -> usize {
		(self.pos * 8 + self.low.trailing_zeros() as usize).saturating_sub(CABAC_BITS as usize)
	}

	/// `true` once the engine has read past the end of the slice data.
	pub fn overrun(&self) -> bool {
		self.bit_pos() > self.data.len() * 8
	}

	/// Loads two bytes below the sentinel, wherever it is (FFmpeg
	/// `refill2`). Called when the low 16 bits of `low` are empty, i.e. the
	/// sentinel sits at bit 16 + i.
	#[inline(always)]
	fn refill(&mut self) {
		let i = self.low.trailing_zeros().wrapping_sub(CABAC_BITS);
		let fill = self.next_pair().wrapping_sub(CABAC_MASK);
		self.low = self.low.wrapping_add(fill.wrapping_shl(i));
		self.pos = self.pos.wrapping_add(2);
	}

	/// DecodeDecision (9.3.3.2.1), branch-free apart from the refill (once
	/// per 16 bits): the LPS/MPS choice is a mask, renormalisation is one
	/// shift by `lzcnt(range) - 23` (FFmpeg `get_cabac_inline`).
	#[inline(always)]
	pub fn decision(&mut self, ctx_idx: usize) -> bool {
		let Some(slot) = self.states.get_mut(ctx_idx) else {
			return false;
		};
		let s = u32::from(*slot);
		let lps = u32::from(LPS_RANGE[(((self.range & 0xC0) << 1) | (s & 0x7F)) as usize]);
		let range = self.range - lps;
		let scaled = range << (CABAC_BITS + 1);
		// All ones when codIOffset >= codIRange (LPS). `low` never equals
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
			self.refill();
		}
		idx & 1 != 0
	}

	/// DecodeBypass (9.3.3.2.3).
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

	/// DecodeTerminate (9.3.3.2.2).
	pub fn terminate(&mut self) -> bool {
		self.range -= 2;
		if self.low > self.range << (CABAC_BITS + 1) {
			true
		} else {
			let shift = u32::from(self.range < 256);
			self.range <<= shift;
			self.low <<= shift;
			if self.low & CABAC_MASK == 0 {
				self.refill();
			}
			false
		}
	}

	/// A reader at the engine's bit position, for I_PCM samples (which
	/// follow a terminate bin, 7.3.5).
	pub fn pcm_reader(&self) -> BitReader<'a> {
		let mut bs = BitReader::new(self.data);
		bs.skip(self.bit_pos());
		bs
	}

	/// Re-initialises the decoding engine after I_PCM samples (9.3.1.2),
	/// at the (byte-aligned) bit position `bit_pos`.
	pub fn restart(&mut self, bit_pos: usize) {
		self.init_engine(bit_pos.div_ceil(8));
	}

	/// k-th order Exp-Golomb bypass suffix (UEGk, 9.3.2.3).
	pub fn exp_golomb_bypass(&mut self, mut k: u32) -> u32 {
		let mut value = 0u32;
		while self.bypass() {
			value = value.saturating_add(1 << k);
			k += 1;
			if k >= 31 {
				return value;
			}
		}
		while k > 0 {
			k -= 1;
			value = value.saturating_add(u32::from(self.bypass()) << k);
		}
		value
	}

	/// Truncated-unary value with a first-bin context and a shared context
	/// for the remaining bins.
	pub fn unary(&mut self, first: usize, rest: usize, max: u32) -> u32 {
		if !self.decision(first) {
			return 0;
		}
		let mut v = 1;
		while v < max && self.decision(rest) {
			v += 1;
		}
		v
	}

	/// Unary value whose first, second and remaining bins use separate
	/// contexts (ref_idx, mb_qp_delta).
	pub fn unary3(&mut self, first: usize, second: usize, rest: usize, max: u32) -> u32 {
		if !self.decision(first) {
			return 0;
		}
		if max <= 1 || !self.decision(second) {
			return 1;
		}
		let mut v = 2;
		while v < max && self.decision(rest) {
			v += 1;
		}
		v
	}

	/// Decodes one residual block (§7.3.5.3.3 with CABAC).
	///
	/// `cbf_inc` is the coded_block_flag ctxIdxInc, or `None` when the flag
	/// is not coded (8x8 luma blocks outside 4:4:4). Levels are stored at
	/// `out[scan[start + i]]`. Returns the number of non-zero coefficients.
	pub fn residual(
		&mut self,
		cat: BlockCat,
		cbf_inc: Option<usize>,
		scan: &[u8],
		start: usize,
		max: usize,
		out: &mut [i32],
	) -> u8 {
		let c = cat as usize;
		if let Some(inc) = cbf_inc {
			if !self.decision(ctx::CBF + CBF_OFFSET[c.min(4)] + inc) {
				return 0;
			}
		}
		let (sig_base, last_base, abs_base) = match (cat == BlockCat::Luma8x8, self.field) {
			(true, false) => (ctx::SIG_8X8, ctx::LAST_8X8, ctx::ABS_8X8),
			(true, true) => (ctx::SIG_8X8_FIELD, ctx::LAST_8X8_FIELD, ctx::ABS_8X8),
			(false, false) => {
				(ctx::SIG + SIG_OFFSET[c], ctx::LAST + SIG_OFFSET[c], ctx::ABS + ABS_OFFSET[c])
			}
			(false, true) => {
				(ctx::SIG_FIELD + SIG_OFFSET[c], ctx::LAST_FIELD + SIG_OFFSET[c], ctx::ABS + ABS_OFFSET[c])
			}
		};
		// Context increments of significant_coeff_flag and
		// last_significant_coeff_flag by scan position, from tables so the
		// loop below has no per-coefficient branch on the category.
		let (sig_inc, last_inc): (&[u8], &[u8]) = match cat {
			BlockCat::Luma8x8 => (
				if self.field { &super::consts::SIG_8X8_FIELD_CTX } else { &super::consts::SIG_8X8_CTX },
				&super::consts::LAST_8X8_CTX,
			),
			// Chroma DC: NumC8x8 = 1 (4:2:0, 4 coefficients) or 2 (4:2:2, 8).
			BlockCat::ChromaDc if max > 4 => (&CHROMA_DC422_CTX, &CHROMA_DC422_CTX),
			_ => (&IDENTITY_CTX, &IDENTITY_CTX),
		};
		let n = max.saturating_sub(1).min(sig_inc.len()).min(last_inc.len());
		let (sig_inc, last_inc) = (&sig_inc[..n], &last_inc[..n]);
		let mut sig = [0u8; 64];
		let mut count = 0usize;
		let mut i = 0usize;
		while i < n {
			if self.decision(sig_base + usize::from(sig_inc[i])) {
				sig[count] = i as u8;
				count += 1;
				if self.decision(last_base + usize::from(last_inc[i])) {
					break;
				}
			}
			i += 1;
		}
		if i + 1 == max {
			sig[count] = (max - 1) as u8;
			count += 1;
		}
		let gt1_limit = if cat == BlockCat::ChromaDc { 3 } else { 4 };
		let (mut gt1, mut eq1) = (0usize, 0usize);
		for &pos in sig[..count].iter().rev() {
			let first = abs_base + if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
			let mut minus1 = 0u32;
			if self.decision(first) {
				let rest = abs_base + 5 + gt1.min(gt1_limit);
				minus1 = 1;
				while minus1 < 14 && self.decision(rest) {
					minus1 += 1;
				}
				if minus1 == 14 {
					minus1 = minus1.saturating_add(self.exp_golomb_bypass(0));
				}
			}
			let magnitude = minus1.saturating_add(1).min(MAX_LEVEL) as i32;
			let level = if self.bypass() { -magnitude } else { magnitude };
			if magnitude == 1 {
				eq1 += 1;
			} else {
				gt1 += 1;
			}
			if let Some(&raster) = scan.get(start + usize::from(pos)) {
				if let Some(slot) = out.get_mut(usize::from(raster)) {
					*slot = level;
				}
			}
		}
		count as u8
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	use crate::codecs::bitstream::BitWriter;
	use crate::codecs::h264::encoder::cabac::{Bins, CabacWriter, init_states};

	#[test]
	fn contexts_initialise_in_range() {
		let c = Cabac::new(&[0xFF; 8], 0, SliceType::P, 1, 26);
		assert!(c.states.iter().all(|&s| (s >> 1) <= 62));
	}

	#[derive(Clone, Copy, Debug, PartialEq)]
	enum Op {
		Decision(usize, bool),
		Bypass(bool),
		Terminate(bool),
		/// I_PCM: a terminate bin of 1, then raw bytes.
		Pcm(u8),
	}

	/// Random bins: skewed decisions on a few contexts (so states climb to
	/// high pStateIdx and LPS ranges get small), bypass runs, terminate 0s
	/// and the odd I_PCM block.
	fn random_ops(seed: u64, n: usize) -> Vec<Op> {
		let mut x = seed;
		let mut next = move || {
			x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			(x >> 33) as u32
		};
		(0..n)
			.map(|_| match next() % 100 {
				0..=69 => {
					let ctx = (next() % 8) as usize * 57 % NUM_CTX;
					// Context-dependent bias: 50% up to ~99% ones.
					let p = 50 + (ctx as u32 % 50);
					Op::Decision(ctx, next() % 100 < p)
				}
				70..=94 => Op::Bypass(next() & 1 != 0),
				95..=98 => Op::Terminate(false),
				_ => Op::Pcm(next() as u8),
			})
			.collect()
	}

	fn encode(ops: &[Op], qp: i32) -> Vec<u8> {
		let mut w = CabacWriter::new(BitWriter::new(), init_states(false, 1, qp));
		for &op in ops {
			match op {
				Op::Decision(c, b) => w.decision(c, b),
				Op::Bypass(b) => w.bypass(b),
				Op::Terminate(b) => w.terminate(b),
				Op::Pcm(v) => {
					w.terminate(true);
					let (states, mut bw) = (w.states, w.w);
					bw.align_zero();
					bw.put_bytes(&[v; 384]);
					w = CabacWriter::new(bw, states);
				}
			}
		}
		w.finish()
	}

	/// Every bin the encoder of §9.3.4 writes decodes back, the engine
	/// lands on the right byte for I_PCM samples and resumes after them,
	/// and the slice ends without overrunning.
	#[test]
	fn engine_round_trips_encoder_bins() {
		for seed in 0..40u64 {
			let qp = (seed * 7 % 52) as i32;
			let ops = random_ops(seed, 20_000);
			let data = encode(&ops, qp);
			let mut c = Cabac::new(&data, 0, SliceType::P, 1, qp);
			for (k, &op) in ops.iter().enumerate() {
				let got = match op {
					Op::Decision(ctx, _) => Op::Decision(ctx, c.decision(ctx)),
					Op::Bypass(_) => Op::Bypass(c.bypass()),
					Op::Terminate(_) => Op::Terminate(c.terminate()),
					Op::Pcm(_) => {
						assert!(c.terminate(), "seed {seed} bin {k}: I_PCM terminate");
						let mut bs = c.pcm_reader();
						bs.align();
						let v = bs.bits(8) as u8;
						for _ in 1..384 {
							assert_eq!(bs.bits(8) as u8, v, "seed {seed} bin {k}: pcm bytes");
						}
						c.restart(bs.pos());
						Op::Pcm(v)
					}
				};
				assert_eq!(got, op, "seed {seed} bin {k}");
			}
			assert!(c.terminate(), "seed {seed}: end_of_slice_flag");
			assert!(!c.overrun(), "seed {seed}: overrun");
		}
	}

	/// Truncated data reads as zeros and is reported, without panicking.
	#[test]
	fn truncated_data_overruns() {
		let ops = random_ops(7, 5_000);
		let data = encode(&ops, 30);
		let cut = &data[..data.len() / 3];
		let mut c = Cabac::new(cut, 0, SliceType::P, 1, 30);
		// Bypass bins consume one bit each: read well past the end.
		let bits = cut.len() * 8;
		for _ in 0..bits - 64 {
			c.bypass();
		}
		assert!(!c.overrun());
		for _ in 0..128 {
			c.decision(5);
			c.bypass();
		}
		assert!(c.overrun());
	}
}
