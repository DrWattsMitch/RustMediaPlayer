//! HEVC syntax elements coded with CABAC (ITU-T H.265 §7.3.8, §9.3): the
//! decoder's `ctu` parsing turned around.
//!
//! The arithmetic coder and the bit-cost estimator are the H.264
//! encoder's ([`crate::codecs::h264::encoder::cabac`]): HEVC keeps H.264's
//! probability state machine and engine and changes only the context
//! initialisation (9.3.2.2), which is here. Every writer is generic over
//! [`Bins`], so the bits that are priced are the bits that are sent.
//!
//! HM / FFmpeg counterparts: `TEncSbac.cpp` (`codeLastSignificantXY`,
//! `codeCoeffNxN`, `xWriteCoefRemainExGolomb`, `codeMvd`), FFmpeg
//! `hevc/cabac.c` (the decoder side).

use std::sync::OnceLock;

use super::super::tables::{
	ABS_MVD_GREATER0_FLAG, ABS_MVD_GREATER1_FLAG, CBF_CB_CR, CBF_LUMA, COEFF_ABS_LEVEL_GREATER1_FLAG,
	COEFF_ABS_LEVEL_GREATER2_FLAG, INIT_VALUES, INTRA_CHROMA_PRED_MODE,
	LAST_SIGNIFICANT_COEFF_X_PREFIX, LAST_SIGNIFICANT_COEFF_Y_PREFIX, MERGE_FLAG, MVP_LX_FLAG,
	NO_RESIDUAL_DATA_FLAG, NUM_CTX, PART_MODE, PRED_MODE_FLAG, PREV_INTRA_LUMA_PRED_FLAG,
	SIGNIFICANT_COEFF_FLAG, SIGNIFICANT_COEFF_GROUP_FLAG, SKIP_FLAG, SPLIT_CODING_UNIT_FLAG,
};
pub use crate::codecs::h264::encoder::cabac::Bins;
use crate::codecs::h264::encoder::cabac::CabacWriter;

/// The arithmetic encoder with HEVC's contexts.
pub type Writer = CabacWriter<NUM_CTX>;
/// Context states.
pub type States = [u8; NUM_CTX];

/// Scan orders (`scanIdx`, 7.4.9.11).
pub const SCAN_DIAG: usize = 0;
pub const SCAN_HORIZ: usize = 1;
pub const SCAN_VERT: usize = 2;

/// Context states at the start of a slice (9.3.2.2), packed as
/// `pStateIdx << 1 | valMps`. `init_type`: 0 for I slices, 1 for P.
pub fn init_states(init_type: usize, qp: i32) -> States {
	let qp = qp.clamp(0, 51);
	let mut states = [0u8; NUM_CTX];
	for (s, &iv) in states.iter_mut().zip(INIT_VALUES[init_type].iter()) {
		let m = i32::from(iv >> 4) * 5 - 45;
		let n = (i32::from(iv & 15) << 3) - 16;
		let pre = (((m * qp) >> 4) + n).clamp(1, 126);
		*s = if pre <= 63 { ((63 - pre) << 1) as u8 } else { (((pre - 64) << 1) | 1) as u8 };
	}
	states
}

/// Positions (x, y) of a `size`x`size` block in scan order (6.5.3-5).
fn scan_order(size: usize, scan_idx: usize) -> Vec<(u8, u8)> {
	let mut out = Vec::with_capacity(size * size);
	match scan_idx {
		SCAN_HORIZ => {
			for y in 0..size {
				for x in 0..size {
					out.push((x as u8, y as u8));
				}
			}
		}
		SCAN_VERT => {
			for x in 0..size {
				for y in 0..size {
					out.push((x as u8, y as u8));
				}
			}
		}
		_ => {
			// Up-right diagonal: each anti-diagonal from bottom-left.
			for d in 0..2 * size - 1 {
				for y in (0..size).rev() {
					if d >= y && d - y < size {
						out.push(((d - y) as u8, y as u8));
					}
				}
			}
		}
	}
	out
}

/// Scan tables: positions inside a 4x4 sub-block and sub-block orders for
/// transform sizes 4 to 32, per scan.
pub struct Scans {
	/// `sub[scan][k]`: (x, y) of scan position k in a 4x4 sub-block.
	pub sub: [[(u8, u8); 16]; 3],
	/// `cg[scan][log2 - 2]`: (x, y) of the sub-blocks in scan order.
	pub cg: [[Vec<(u8, u8)>; 4]; 3],
}

pub fn scans() -> &'static Scans {
	static S: OnceLock<Scans> = OnceLock::new();
	S.get_or_init(|| {
		let sub = std::array::from_fn(|s| {
			let v = scan_order(4, s);
			std::array::from_fn(|k| v[k])
		});
		let cg = std::array::from_fn(|s| std::array::from_fn(|l| scan_order(1 << l, s)));
		Scans { sub, cg }
	})
}

/// `ctxIdxMap` of 4x4 blocks (9.3.4.2.5).
const CTX_IDX_MAP: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];

/// significant_coeff_flag context increment (9.3.4.2.5) of the
/// coefficient at (`xc`, `yc`) of a `1 << log2` block of component `c`.
/// `prev_csbf`: bit 0 the sub-block to the right is coded, bit 1 the one
/// below.
fn sig_ctx(log2: u32, c: usize, scan_idx: usize, xc: usize, yc: usize, prev_csbf: u8) -> usize {
	let s = if log2 == 2 {
		usize::from(CTX_IDX_MAP[(yc << 2) + xc])
	} else if xc + yc == 0 {
		0
	} else {
		let (xp, yp) = (xc & 3, yc & 3);
		let mut s = match prev_csbf {
			0 => match xp + yp {
				0 => 2,
				1 | 2 => 1,
				_ => 0,
			},
			1 => 2usize.saturating_sub(yp),
			2 => 2usize.saturating_sub(xp),
			_ => 2,
		};
		if c == 0 {
			if (xc >> 2) + (yc >> 2) > 0 {
				s += 3;
			}
			s += if log2 == 3 { if scan_idx == SCAN_DIAG { 9 } else { 15 } } else { 21 };
		} else {
			s += if log2 == 3 { 9 } else { 12 };
		}
		s
	};
	if c == 0 { s } else { 27 + s }
}

/// last_sig_coeff_{x,y}_prefix of a position, and its suffix and suffix
/// length (9.3.3.? / 7.4.9.11).
fn last_prefix(v: usize) -> (u32, u32, u32) {
	if v < 4 {
		return (v as u32, 0, 0);
	}
	let k = usize::BITS - 1 - v.leading_zeros();
	let prefix = 2 * k + u32::from(v >= 3 << (k - 1));
	let len = (prefix >> 1) - 1;
	let min = (2 + (prefix & 1)) << len;
	(prefix, v as u32 - min, len)
}

/// coeff_abs_level_remaining (9.3.3.11): Rice prefix up to 3, then
/// Exp-Golomb (HM `xWriteCoefRemainExGolomb`).
fn level_remaining<B: Bins<NUM_CTX>>(b: &mut B, v: u32, rice: u32) {
	if v < 3 << rice {
		let q = v >> rice;
		for _ in 0..q {
			b.bypass(true);
		}
		b.bypass(false);
		bypass_bits(b, v & ((1 << rice) - 1), rice);
	} else {
		let mut s = v - (3 << rice);
		let mut len = rice;
		while s >= 1 << len {
			s -= 1 << len;
			len += 1;
		}
		for _ in 0..3 + len - rice {
			b.bypass(true);
		}
		b.bypass(false);
		bypass_bits(b, s, len);
	}
}

/// `n` bypass bins, most significant first.
pub fn bypass_bits<B: Bins<NUM_CTX>>(b: &mut B, v: u32, n: u32) {
	for i in (0..n).rev() {
		b.bypass((v >> i) & 1 != 0);
	}
}

/// `residual_coding()` (7.3.8.11) of one transform block: `coeffs` are the
/// quantised levels in raster order (`coeffs[y * n + x]`), at least one
/// non-zero. No sign hiding, transform skip or range extensions.
pub fn residual<B: Bins<NUM_CTX>>(b: &mut B, coeffs: &[i32], log2: u32, c: usize, scan_idx: usize) {
	let n = 1usize << log2;
	let tabs = scans();
	let sub = &tabs.sub[scan_idx];
	let cgs = &tabs.cg[scan_idx][(log2 - 2) as usize];
	let w_cg = n >> 2;
	let at = |cg: (u8, u8), p: (u8, u8)| {
		let (x, y) =
			(usize::from(cg.0) * 4 + usize::from(p.0), usize::from(cg.1) * 4 + usize::from(p.1));
		(x, y, coeffs[y * n + x])
	};
	// Last significant coefficient in scan order.
	let mut last = None;
	'find: for i in (0..cgs.len()).rev() {
		for k in (0..16).rev() {
			if at(cgs[i], sub[k]).2 != 0 {
				last = Some((i, k));
				break 'find;
			}
		}
	}
	let Some((last_cg, last_pos)) = last else {
		debug_assert!(false, "residual() needs a non-zero coefficient");
		return;
	};
	let (lx, ly, _) = at(cgs[last_cg], sub[last_pos]);
	let (cx, cy) = if scan_idx == SCAN_VERT { (ly, lx) } else { (lx, ly) };
	let (ctx_off, ctx_shift) =
		if c == 0 { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
	let max = (log2 << 1) - 1;
	let (px, sx, lenx) = last_prefix(cx);
	let (py, sy, leny) = last_prefix(cy);
	for (base, p) in [(LAST_SIGNIFICANT_COEFF_X_PREFIX, px), (LAST_SIGNIFICANT_COEFF_Y_PREFIX, py)] {
		for i in 0..p {
			b.decision(base + ((i >> ctx_shift) + ctx_off) as usize, true);
		}
		if p < max {
			b.decision(base + ((p >> ctx_shift) + ctx_off) as usize, false);
		}
	}
	bypass_bits(b, sx, lenx);
	bypass_bits(b, sy, leny);

	let gt1_base = COEFF_ABS_LEVEL_GREATER1_FLAG + if c > 0 { 16 } else { 0 };
	let gt2_base = COEFF_ABS_LEVEL_GREATER2_FLAG + if c > 0 { 4 } else { 0 };
	let csbf_base = SIGNIFICANT_COEFF_GROUP_FLAG + if c > 0 { 2 } else { 0 };
	// coded_sub_block_flag with a zero border right and below.
	let mut csbf = [0u8; 9 * 9];
	let mut greater1_ctx_prev_zero = false;
	let mut first_subblock = true;
	for i in (0..=last_cg).rev() {
		let (xs, ys) = (usize::from(cgs[i].0), usize::from(cgs[i].1));
		let cell = ys * 9 + xs;
		let (right, below) = (csbf[cell + 1], csbf[cell + 9]);
		let prev_csbf = right | (below << 1);
		let vals: [i32; 16] = std::array::from_fn(|k| at(cgs[i], sub[k]).2);
		let any = vals.iter().any(|&v| v != 0);
		let mut infer_dc = false;
		if i < last_cg && i > 0 {
			b.decision(csbf_base + usize::from((right | below) != 0), any);
			infer_dc = true;
		}
		let coded = any || i == last_cg || i == 0;
		csbf[cell] = u8::from(coded);
		debug_assert!(w_cg == 0 || xs < w_cg);
		if !any {
			// A coded first sub-block may hold only zeros: its flags are
			// all sent as 0 (DC included).
			if i == 0 && i != last_cg {
				for k in (0..16).rev() {
					let (xp, yp) = sub[k];
					let (xc, yc) = (xs * 4 + usize::from(xp), ys * 4 + usize::from(yp));
					b.decision(SIGNIFICANT_COEFF_FLAG + sig_ctx(log2, c, scan_idx, xc, yc, prev_csbf), false);
				}
			}
			continue;
		}
		// Significance flags in reverse scan order.
		let start = if i == last_cg { last_pos } else { 16 };
		let mut nsig = usize::from(i == last_cg);
		for k in (0..start).rev() {
			if k == 0 && infer_dc && nsig == 0 {
				break; // inferred significant
			}
			let (xp, yp) = sub[k];
			let (xc, yc) = (xs * 4 + usize::from(xp), ys * 4 + usize::from(yp));
			let nz = vals[k] != 0;
			b.decision(SIGNIFICANT_COEFF_FLAG + sig_ctx(log2, c, scan_idx, xc, yc, prev_csbf), nz);
			nsig += usize::from(nz);
		}
		// Levels in reverse scan order.
		let levels: Vec<i32> = (0..16).rev().map(|k| vals[k]).filter(|&v| v != 0).collect();
		let mut ctx_set = if i == 0 || c > 0 { 0 } else { 2 };
		if !first_subblock && greater1_ctx_prev_zero {
			ctx_set += 1;
		}
		first_subblock = false;
		let g1_ctx = gt1_base + ctx_set * 4;
		let mut greater1_ctx = 1usize;
		let mut first_g1 = None;
		for (m, &v) in levels.iter().enumerate().take(8) {
			let g1 = v.unsigned_abs() > 1;
			b.decision(g1_ctx + greater1_ctx, g1);
			if g1 {
				greater1_ctx = 0;
				first_g1.get_or_insert(m);
			} else if greater1_ctx > 0 && greater1_ctx < 3 {
				greater1_ctx += 1;
			}
		}
		greater1_ctx_prev_zero = greater1_ctx == 0;
		if let Some(m) = first_g1 {
			b.decision(gt2_base + ctx_set, levels[m].unsigned_abs() > 2);
		}
		for &v in &levels {
			b.bypass(v < 0);
		}
		let mut rice = 0u32;
		for (m, &v) in levels.iter().enumerate() {
			let a = v.unsigned_abs();
			let base = if m >= 8 {
				1
			} else if Some(m) == first_g1 {
				3
			} else {
				2
			};
			// The flags cover levels below `base`; a remainder follows
			// once every flag that could be set was set.
			let full = m >= 8 || (Some(m) == first_g1 && a > 2) || (a > 1 && Some(m) != first_g1);
			if full && a >= base {
				level_remaining(b, a - base, rice);
				if a > 3 << rice {
					rice = (rice + 1).min(4);
				}
			}
		}
	}
}

// ---------------------------------------------------------------------
// Coding unit syntax.
// ---------------------------------------------------------------------

pub fn split_cu<B: Bins<NUM_CTX>>(b: &mut B, inc: usize, split: bool) {
	b.decision(SPLIT_CODING_UNIT_FLAG + inc, split);
}

pub fn skip_flag<B: Bins<NUM_CTX>>(b: &mut B, inc: usize, skip: bool) {
	b.decision(SKIP_FLAG + inc, skip);
}

pub fn pred_mode_intra<B: Bins<NUM_CTX>>(b: &mut B, intra: bool) {
	b.decision(PRED_MODE_FLAG, intra);
}

/// part_mode 2Nx2N (the only partition the encoder uses).
pub fn part_2nx2n<B: Bins<NUM_CTX>>(b: &mut B) {
	b.decision(PART_MODE, true);
}

/// The three most probable modes (8.4.2) from the left and above modes
/// (DC where unavailable or not intra).
pub fn mpm_candidates(left: u32, up: u32) -> [u32; 3] {
	if left == up {
		if left < 2 { [0, 1, 26] } else { [left, 2 + ((left + 29) % 32), 2 + ((left - 2 + 1) % 32)] }
	} else {
		let third = if left != 0 && up != 0 {
			0
		} else if left != 1 && up != 1 {
			1
		} else {
			26
		};
		[left, up, third]
	}
}

/// Bits of a luma mode given the candidates (for decisions).
pub fn intra_mode_bits(mode: u32, mpm: &[u32; 3]) -> u32 {
	match mpm.iter().position(|&m| m == mode) {
		Some(0) => 2,
		Some(_) => 3,
		None => 6,
	}
}

/// prev_intra_luma_pred_flag, mpm_idx / rem_intra_luma_pred_mode and
/// intra_chroma_pred_mode 4 (the luma mode) of a 2Nx2N intra CU.
pub fn intra_modes<B: Bins<NUM_CTX>>(b: &mut B, mode: u32, mpm: [u32; 3]) {
	let idx = mpm.iter().position(|&m| m == mode);
	b.decision(PREV_INTRA_LUMA_PRED_FLAG, idx.is_some());
	match idx {
		Some(i) => {
			b.bypass(i > 0);
			if i > 0 {
				b.bypass(i > 1);
			}
		}
		None => {
			let mut sorted = mpm;
			sorted.sort_unstable();
			let rem = mode - sorted.iter().filter(|&&m| m < mode).count() as u32;
			bypass_bits(b, rem, 5);
		}
	}
	b.decision(INTRA_CHROMA_PRED_MODE, false);
}

pub fn merge_flag<B: Bins<NUM_CTX>>(b: &mut B, merge: bool) {
	b.decision(MERGE_FLAG, merge);
}

/// mvd_coding() (7.3.8.9) and mvp_l0_flag.
pub fn mvd<B: Bins<NUM_CTX>>(b: &mut B, d: [i32; 2], mvp_idx: usize) {
	let a = [d[0].unsigned_abs(), d[1].unsigned_abs()];
	b.decision(ABS_MVD_GREATER0_FLAG, a[0] > 0);
	b.decision(ABS_MVD_GREATER0_FLAG, a[1] > 0);
	for &v in &a {
		if v > 0 {
			b.decision(ABS_MVD_GREATER1_FLAG + 1, v > 1);
		}
	}
	for (k, &v) in a.iter().enumerate() {
		if v > 0 {
			if v > 1 {
				exp_golomb1(b, v - 2);
			}
			b.bypass(d[k] < 0);
		}
	}
	b.decision(MVP_LX_FLAG, mvp_idx == 1);
}

/// First-order Exp-Golomb in bypass bins (abs_mvd_minus2).
fn exp_golomb1<B: Bins<NUM_CTX>>(b: &mut B, mut v: u32) {
	let mut k = 1;
	while v >= 1 << k {
		b.bypass(true);
		v -= 1 << k;
		k += 1;
	}
	b.bypass(false);
	bypass_bits(b, v, k);
}

/// Approximate bits of a motion vector difference (for motion search).
pub fn mvd_bits(d: [i32; 2]) -> u32 {
	d.iter()
		.map(|&v| {
			let a = v.unsigned_abs();
			match a {
				0 => 1,
				1 => 3,
				_ => 4 + 2 * (32 - ((a - 2 + 2) >> 1).leading_zeros()),
			}
		})
		.sum()
}

pub fn rqt_root_cbf<B: Bins<NUM_CTX>>(b: &mut B, cbf: bool) {
	b.decision(NO_RESIDUAL_DATA_FLAG, cbf);
}

/// cbf_cb / cbf_cr of a transform tree at depth 0.
pub fn cbf_chroma<B: Bins<NUM_CTX>>(b: &mut B, cbf: bool) {
	b.decision(CBF_CB_CR, cbf);
}

/// cbf_luma at depth 0.
pub fn cbf_luma<B: Bins<NUM_CTX>>(b: &mut B, cbf: bool) {
	b.decision(CBF_LUMA + 1, cbf);
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn diagonal_scan_matches_the_standard() {
		// 6.5.3, 4x4: the first positions of the up-right diagonal scan.
		let s = scan_order(4, SCAN_DIAG);
		assert_eq!(&s[..6], &[(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]);
		assert_eq!(s[15], (3, 3));
		assert_eq!(scan_order(2, SCAN_HORIZ), vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
	}

	#[test]
	fn last_position_binarisation_round_trips() {
		for v in 0..32usize {
			let (p, s, len) = last_prefix(v);
			let back = if p > 3 { (((2 + (p & 1)) << ((p >> 1) - 1)) + s) as usize } else { p as usize };
			assert_eq!(back, v);
			assert!(len == 0 || s < 1 << len);
		}
	}
}
