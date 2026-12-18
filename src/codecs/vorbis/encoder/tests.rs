use super::*;
use crate::codecs::vorbis::VorbisDecoderState;

fn signal(rate: u32, channels: usize, seconds: f32) -> Vec<f32> {
	let n = (rate as f32 * seconds) as usize;
	let mut noise = 0x1234_5678u32;
	let mut out = Vec::with_capacity(n * channels);
	for i in 0..n {
		let t = i as f32 / rate as f32;
		let tone = 0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
			+ 0.12 * (2.0 * std::f32::consts::PI * 1750.0 * t).sin()
			+ 0.05 * (2.0 * std::f32::consts::PI * 6100.0 * t).sin();
		for ch in 0..channels {
			noise ^= noise << 13;
			noise ^= noise >> 17;
			noise ^= noise << 5;
			let n = (noise as f32 / u32::MAX as f32 - 0.5) * 0.01;
			out.push(tone * if ch == 0 { 1.0 } else { 0.7 } + n);
		}
	}
	out
}

/// Encodes and decodes with RMP's decoder; returns the decoded
/// interleaved signal (trimmed to the input) and the coded bytes.
fn round_trip(pcm: &[f32], rate: u32, channels: u8, q: Option<f32>, b: Option<u32>) -> (Vec<f32>, usize) {
	let mut enc = VorbisEncoderState::new(rate, channels, q, b).expect("encoder");
	let ch = usize::from(channels);
	let mut packets = Vec::new();
	for chunk in pcm.chunks(700 * ch) {
		enc.push(chunk);
		packets.extend(enc.encode_ready());
	}
	packets.extend(enc.flush());
	for (i, p) in packets.iter().enumerate() {
		assert_eq!(p.1, i as u64);
	}
	let mut dec = VorbisDecoderState::from_extradata(&enc.extradata()).expect("decoder accepts headers");
	let order = CHANNEL_ORDER[ch - 1];
	let mut out = Vec::new();
	let mut bytes = 0;
	for (data, _) in &packets {
		bytes += data.len();
		let planes = dec.decode_packet(data).expect("decode");
		if planes.is_empty() {
			continue;
		}
		for i in 0..planes[0].len() {
			for c in 0..ch {
				out.push(planes[order[c]][i]);
			}
		}
	}
	assert!(out.len() >= pcm.len(), "decoded {} of {}", out.len(), pcm.len());
	out.truncate(pcm.len());
	(out, bytes)
}

fn snr(a: &[f32], b: &[f32]) -> f64 {
	let (mut s, mut e) = (0f64, 0f64);
	for (x, y) in a.iter().zip(b) {
		s += f64::from(*x).powi(2);
		e += f64::from(x - y).powi(2);
	}
	10.0 * (s / e.max(1e-20)).log10()
}

#[test]
fn coupling_is_lossless() {
	for a in -40..=40 {
		for b in -40..=40 {
			let (m, ang) = couple(a, b);
			// The decoder's inverse (§4.3.5).
			let (l, r) = if m > 0 {
				if ang > 0 { (m, m - ang) } else { (m + ang, m) }
			} else if ang > 0 {
				(m, m + ang)
			} else {
				(m - ang, m)
			};
			assert_eq!((l, r), (a, b));
		}
	}
}

#[test]
fn mdct_scale_matches_the_decoder() {
	// A round trip at high quality reproduces the input closely, so the
	// forward transform's scale and window are the decoder's inverse.
	let pcm = signal(44_100, 1, 0.5);
	let (out, _) = round_trip(&pcm, 44_100, 1, Some(10.0), None);
	let q = snr(&pcm, &out);
	assert!(q > 20.0, "SNR {q:.1} dB");
}

#[test]
fn stereo_round_trip() {
	let pcm = signal(48_000, 2, 1.0);
	let (out, bytes) = round_trip(&pcm, 48_000, 2, None, None);
	let q = snr(&pcm, &out);
	let kbps = bytes as f64 * 8.0 / 1000.0;
	eprintln!("q3 stereo: {q:.1} dB, {kbps:.0} kb/s");
	assert!(q > 15.0, "SNR {q:.1} dB");
}

#[test]
fn quality_trades_size_for_fidelity() {
	let pcm = signal(44_100, 2, 1.0);
	let (lo, lo_bytes) = round_trip(&pcm, 44_100, 2, Some(0.0), None);
	let (hi, hi_bytes) = round_trip(&pcm, 44_100, 2, Some(8.0), None);
	assert!(hi_bytes > lo_bytes);
	assert!(snr(&pcm, &hi) > snr(&pcm, &lo) + 6.0);
}

#[test]
fn average_bit_rate_tracks_the_target() {
	let pcm = signal(44_100, 2, 4.0);
	for target in [64_000u32, 160_000] {
		let (_, bytes) = round_trip(&pcm, 44_100, 2, None, Some(target));
		let rate = bytes as f64 * 8.0 / 4.0;
		eprintln!("abr {target}: {rate:.0} b/s");
		assert!((rate / f64::from(target) - 1.0).abs() < 0.25, "{rate} vs {target}");
	}
}

#[test]
fn silence_multichannel_and_short_input() {
	let pcm = vec![0.0f32; 6 * 100];
	let (out, _) = round_trip(&pcm, 44_100, 6, None, None);
	assert!(out.iter().all(|&s| s == 0.0));
	let pcm = signal(22_050, 1, 0.01);
	let (out, _) = round_trip(&pcm, 22_050, 1, None, None);
	assert_eq!(out.len(), pcm.len());
}
