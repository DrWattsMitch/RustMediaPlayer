//! The Layer III analysis side: the 32-band polyphase filterbank and the
//! 18-line MDCT, each the exact transpose of the decoder's synthesis
//! (`synth.rs`) and IMDCT (`layer3.rs`).
//!
//! Instead of copying ISO 11172-3's analysis window table, the encoder
//! measures the decoder: the response of the synthesis filterbank to an
//! impulse in each subband gives the 32 synthesis filters g_k (512 taps),
//! and the IMDCT's response to each unit coefficient gives the 36x18
//! synthesis matrix A of one subband. MPEG's filterbanks are (near)
//! orthogonal, so analysis is the transpose of synthesis, scaled: subband
//! sample `s_k[m] = Σ x[32m + n] g_k[n] / c` and `X = Aᵀ y / s`. The
//! encoder's transform is therefore matched to RMP's decoder by
//! construction, and reconstruction through it is within float rounding
//! of perfect (MDCT) or of MPEG's pseudo-QMF error (the polyphase bank,
//! about -90 dB). The cost is a direct 512-tap convolution per subband
//! sample (FFmpeg's `mpegaudioenc` uses a fast DCT); it is still a small
//! part of encoding time next to quantisation.
//!
//! Alignment: with these transposes the decoder's output sample `n` is
//! input sample `n` (no encoder delay), so no gapless padding is needed.

use std::sync::OnceLock;

use crate::codecs::mp3::layer3::{GRANULE_SIZE, imdct_granule};
use crate::codecs::mp3::synth::{QMF_STATE_LEN, SYNTH_SCRATCH_LEN, synth_granule};

/// Taps of each synthesis filter.
pub const TAPS: usize = 512;

pub struct Filterbank {
	/// Synthesis filters, `g[k][n]`, divided by the analysis gain.
	pub analysis: Vec<[f32; TAPS]>,
	/// Forward MDCT of one subband: 18 rows of 36 taps.
	pub mdct: [[f32; 36]; 18],
}

/// Impulse amplitude: large enough to keep 16-bit rounding of the
/// measured responses near -90 dB, small enough not to clip.
const IMPULSE: f32 = 0.25;

impl Filterbank {
	pub fn get() -> &'static Filterbank {
		static FB: OnceLock<Filterbank> = OnceLock::new();
		FB.get_or_init(Self::measure)
	}

	fn measure() -> Self {
		// Polyphase synthesis responses.
		let mut g = vec![[0f64; TAPS]; 32];
		for (k, gk) in g.iter_mut().enumerate() {
			let mut state = [0.0f32; QMF_STATE_LEN];
			let mut scratch = [0.0f32; SYNTH_SCRATCH_LEN];
			let mut out = Vec::with_capacity(3 * GRANULE_SIZE);
			for gr in 0..2 {
				let mut buf = [0.0f32; 2 * GRANULE_SIZE];
				if gr == 0 {
					buf[k * 18] = IMPULSE;
				}
				let mut pcm = [0i16; GRANULE_SIZE];
				synth_granule(&mut state, &mut buf, 1, &mut pcm, &mut scratch);
				out.extend_from_slice(&pcm);
			}
			for (n, v) in gk.iter_mut().enumerate() {
				*v = f64::from(out[n]) / f64::from(IMPULSE);
			}
		}
		// Analysis gain: the filters' mean energy (each bank row is a
		// cosine-modulated copy of one prototype).
		let c: f64 = g.iter().map(|gk| gk.iter().map(|v| v * v).sum::<f64>()).sum::<f64>() / 32.0;
		let analysis =
			g.iter().map(|gk| std::array::from_fn(|n| (gk[n] / c) as f32)).collect::<Vec<[f32; TAPS]>>();

		// IMDCT of one subband: columns of A (36 x 18).
		let mut a = [[0f64; 18]; 36];
		for j in 0..18 {
			let mut buf = [0.0f32; GRANULE_SIZE];
			let mut overlap = [0.0f32; 9 * 32];
			buf[j] = 1.0;
			imdct_granule(&mut buf, &mut overlap, 0, 0);
			for i in 0..18 {
				a[i][j] = f64::from(buf[i]);
			}
			let mut next = [0.0f32; GRANULE_SIZE];
			imdct_granule(&mut next, &mut overlap, 0, 0);
			for i in 0..18 {
				a[18 + i][j] = f64::from(next[i]);
			}
		}
		let s: f64 = (0..18).map(|j| (0..36).map(|i| a[i][j] * a[i][j]).sum::<f64>()).sum::<f64>() / 18.0;
		let mut mdct = [[0f32; 36]; 18];
		for (j, row) in mdct.iter_mut().enumerate() {
			for (i, v) in row.iter_mut().enumerate() {
				*v = (a[i][j] / s) as f32;
			}
		}
		Self { analysis, mdct }
	}

	/// The 32 subband samples of time slot starting at `x[0]` (`x` holds at
	/// least [`TAPS`] samples).
	pub fn analyse_slot(&self, x: &[f32], out: &mut [f32; 32]) {
		let x = &x[..TAPS];
		for (o, g) in out.iter_mut().zip(&self.analysis) {
			// Four partial sums vectorise well.
			let mut acc = [0.0f32; 8];
			for (xc, gc) in x.chunks_exact(8).zip(g.chunks_exact(8)) {
				for i in 0..8 {
					acc[i] += xc[i] * gc[i];
				}
			}
			*o = acc.iter().sum();
		}
	}

	/// MDCT of one subband from this granule's and the next granule's
	/// 18 samples.
	pub fn mdct(&self, cur: &[f32], next: &[f32], out: &mut [f32]) {
		for (o, row) in out.iter_mut().zip(&self.mdct) {
			let mut s = 0.0f32;
			for i in 0..18 {
				s += row[i] * cur[i] + row[18 + i] * next[i];
			}
			*o = s;
		}
	}
}

/// Undoes the decoder's alias-reduction butterflies (`layer3::antialias`
/// is a rotation per pair; this is its transpose).
pub fn unalias(x: &mut [f32]) {
	use crate::codecs::mp3::tables::ANTIALIAS;
	for band in 0..31 {
		let base = band * 18;
		for i in 0..8 {
			let (c0, c1) = (ANTIALIAS[0][i], ANTIALIAS[1][i]);
			// Normalise: the table is rounded, the rotation should be exact.
			let n = (c0 * c0 + c1 * c1).sqrt();
			let (c0, c1) = (c0 / n, c1 / n);
			let u = x[base + 18 + i];
			let d = x[base + 17 - i];
			x[base + 18 + i] = u * c0 + d * c1;
			x[base + 17 - i] = -u * c1 + d * c0;
		}
	}
}

/// Frequency inversion (its own inverse): `layer3::change_sign`.
pub fn change_sign(x: &mut [f32]) {
	for band in (1..32).step_by(2) {
		for i in (1..18).step_by(2) {
			x[band * 18 + i] = -x[band * 18 + i];
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::codecs::mp3::layer3::{antialias, change_sign as dec_change_sign};

	/// Analysis then the decoder's own synthesis chain reproduces the input.
	#[test]
	fn analysis_synthesis_reconstructs() {
		let fb = Filterbank::get();
		let n = 576 * 8;
		let x: Vec<f32> = (0..n + 2048)
			.map(|i| {
				let t = i as f32;
				4000.0 * (t * 0.031).sin() + 2500.0 * (t * 0.47).sin() + 900.0 * (t * 1.9).cos()
			})
			.collect();
		// Subband samples per granule, after frequency inversion.
		let granules = n / 576 + 1;
		let mut sb = vec![[0f32; 576]; granules];
		let mut slot = [0f32; 32];
		for (g, buf) in sb.iter_mut().enumerate() {
			for t in 0..18 {
				fb.analyse_slot(&x[g * 576 + t * 32..], &mut slot);
				for k in 0..32 {
					buf[k * 18 + t] = slot[k];
				}
			}
			change_sign(buf);
		}
		// MDCT + unalias; then decode.
		let mut state = [0.0f32; QMF_STATE_LEN];
		let mut scratch = [0.0f32; SYNTH_SCRATCH_LEN];
		let mut overlap = [0.0f32; 9 * 32];
		let mut out = Vec::new();
		for g in 0..granules - 1 {
			let mut xr = [0f32; 2 * GRANULE_SIZE];
			for k in 0..32 {
				let (cur, next) = (&sb[g][k * 18..k * 18 + 18], &sb[g + 1][k * 18..k * 18 + 18]);
				fb.mdct(cur, next, &mut xr[k * 18..k * 18 + 18]);
			}
			unalias(&mut xr[..576]);
			antialias(&mut xr[..576], 31);
			imdct_granule(&mut xr[..576], &mut overlap, 0, 0);
			dec_change_sign(&mut xr[..576]);
			let mut pcm = [0i16; 576];
			synth_granule(&mut state, &mut xr, 1, &mut pcm, &mut scratch);
			out.extend_from_slice(&pcm);
		}
		// Skip the first two granules: the decoder starts with an empty
		// IMDCT overlap and synthesis history.
		let (mut err, mut sig) = (0f64, 0f64);
		for i in 1152..out.len() {
			let d = f64::from(out[i]) - f64::from(x[i]);
			err += d * d;
			sig += f64::from(x[i]) * f64::from(x[i]);
		}
		let snr = 10.0 * (sig / err.max(1e-9)).log10();
		assert!(snr > 60.0, "SNR {snr:.1} dB");
	}
}
