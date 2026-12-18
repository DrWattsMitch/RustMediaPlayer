//! A compact psychoacoustic model for long blocks: per scalefactor band
//! allowed-noise energies from spreading, tonality and the absolute
//! threshold of hearing.
//!
//! This follows the structure of ISO 11172-3's psychoacoustic model 2 (and
//! LAME's `psymodel.c`, which descends from it) at scalefactor-band
//! resolution, computed on the MDCT lines the encoder quantises rather than
//! on a separate FFT:
//!
//! 1. band energies `e_b`;
//! 2. spreading across bands on the Bark scale (27 dB/Bark towards lower
//!    frequencies, 15 dB/Bark towards higher ones);
//! 3. a masking offset between 6 dB (noise-like bands) and 18 dB (tonal
//!    bands), from each band's spectral flatness;
//! 4. the result never below the absolute threshold of hearing (Terhardt's
//!    formula, full scale taken as 96 dB SPL).
//!
//! Energies are in the "standard" coefficient domain of ISO's
//! requantisation formula, the same domain the quantiser measures noise in.

use super::Bands;

pub const BANDS: usize = 22;

#[derive(Debug, Clone)]
pub struct Psy {
	/// `spread[i][j]`: fraction of band j's energy that masks band i.
	spread: [[f32; BANDS]; BANDS],
	/// Absolute threshold per band, as an energy.
	ath: [f32; BANDS],
}

/// Terhardt's threshold in quiet, dB SPL (as in LAME's `ATHformula`).
fn ath_db(f_hz: f32) -> f32 {
	let f = (f_hz / 1000.0).clamp(0.02, 20.0);
	let db = 3.64 * f.powf(-0.8) - 6.5 * (-0.6 * (f - 3.3) * (f - 3.3)).exp() + 0.001 * f.powi(4);
	db.min(96.0)
}

fn bark(f_hz: f32) -> f32 {
	13.0 * (0.00076 * f_hz).atan() + 3.5 * (f_hz / 7500.0).powi(2).atan()
}

impl Psy {
	/// `full_scale` is the energy of a full-scale sine over one granule in
	/// the standard domain.
	pub fn new(bands: &Bands, sample_rate: u32, full_scale: f32) -> Self {
		let line_hz = sample_rate as f32 / 1152.0;
		let mut z = [0f32; BANDS];
		let mut ath = [0f32; BANDS];
		for b in 0..BANDS {
			let (lo, hi) = bands.range(b);
			z[b] = bark((lo + hi) as f32 * 0.5 * line_hz);
			let min_db = (lo..hi).map(|k| ath_db((k as f32 + 0.5) * line_hz)).fold(f32::MAX, f32::min);
			ath[b] = full_scale * 10f32.powf((min_db - 96.0) / 10.0);
		}
		let mut spread = [[0f32; BANDS]; BANDS];
		for (i, row) in spread.iter_mut().enumerate() {
			for (j, s) in row.iter_mut().enumerate() {
				let dz = z[i] - z[j];
				let db = if dz >= 0.0 { -15.0 * dz } else { 27.0 * dz };
				*s = 10f32.powf(db / 10.0);
			}
		}
		Self { spread, ath }
	}

	/// Allowed noise energy per band for coefficients `xr`, and the band
	/// energies.
	pub fn analyse(&self, bands: &Bands, xr: &[f32; 576]) -> ([f32; BANDS], [f32; BANDS]) {
		let mut energy = [0f32; BANDS];
		let mut offset = [0f32; BANDS];
		for b in 0..BANDS {
			let (lo, hi) = bands.range(b);
			let lines = &xr[lo..hi];
			let e: f32 = lines.iter().map(|v| v * v).sum();
			energy[b] = e;
			// Spectral flatness (geometric / arithmetic mean), in dB.
			let n = lines.len() as f32;
			let floor = e / n * 1e-6 + 1e-9;
			let log_mean = lines.iter().map(|v| (v * v + floor).ln()).sum::<f32>() / n;
			let sfm_db = 10.0 / std::f32::consts::LN_10 * (log_mean - (e / n + floor).ln());
			let tonality = ((-sfm_db - 6.0) / 20.0).clamp(0.0, 1.0);
			offset[b] = 10f32.powf(-(6.0 + 12.0 * tonality) / 10.0);
		}
		let mut thr = [0f32; BANDS];
		for i in 0..BANDS {
			let spread: f32 = (0..BANDS).map(|j| energy[j] * self.spread[i][j]).sum();
			thr[i] = (spread * offset[i]).max(self.ath[i]);
		}
		(thr, energy)
	}
}

/// Perceptual entropy: roughly the bits needed to code `energy` with
/// noise at `thr` (half a bit per line per 3 dB of signal-to-mask ratio).
pub fn perceptual_entropy(bands: &Bands, energy: &[f32; BANDS], thr: &[f32; BANDS]) -> f32 {
	(0..BANDS)
		.filter(|&b| energy[b] > thr[b])
		.map(|b| {
			let (lo, hi) = bands.range(b);
			(hi - lo) as f32 * 0.5 * (energy[b] / thr[b]).log2()
		})
		.sum()
}
