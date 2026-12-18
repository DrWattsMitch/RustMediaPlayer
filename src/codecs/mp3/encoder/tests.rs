use super::*;
use crate::codecs::mp3::Mp3DecoderState;

fn signal(rate: u32, channels: usize, seconds: f32, seed: u32) -> Vec<f32> {
	let n = (rate as f32 * seconds) as usize;
	let mut noise = seed.wrapping_mul(2_654_435_761).max(1);
	let mut out = Vec::with_capacity(n * channels);
	for i in 0..n {
		let t = i as f32 / rate as f32;
		let base = 6000.0 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
			+ 3000.0 * (2.0 * std::f32::consts::PI * 1250.0 * t).sin()
			+ 1500.0 * (2.0 * std::f32::consts::PI * 5300.0 * t).sin();
		for ch in 0..channels {
			noise ^= noise << 13;
			noise ^= noise >> 17;
			noise ^= noise << 5;
			let n = (noise as f32 / u32::MAX as f32 - 0.5) * 400.0;
			let pan = if ch == 0 { 1.0 } else { 0.8 };
			out.push(base * pan + n);
		}
	}
	out
}

/// Encodes `pcm` and decodes it again with RMP's decoder, trimming the
/// priming and padding. Returns (decoded, frames).
fn round_trip(pcm: &[f32], rate: u32, channels: u8, bitrate: u32) -> (Vec<f32>, Vec<Vec<u8>>) {
	let mut enc = Mp3EncoderState::new(rate, channels, bitrate).expect("encoder");
	let mut frames = Vec::new();
	// Feed in uneven pieces.
	for chunk in pcm.chunks(1000 * usize::from(channels)) {
		enc.push(chunk);
		frames.extend(enc.encode_ready());
	}
	frames.extend(enc.flush());
	for (i, (_, index)) in frames.iter().enumerate() {
		assert_eq!(*index, i as u64, "frames in order");
	}
	let frames: Vec<Vec<u8>> = frames.into_iter().map(|f| f.0).collect();
	let mut dec = Mp3DecoderState::new();
	let mut out = Vec::new();
	for f in &frames {
		let h = crate::codecs::mp3::FrameHeader::parse(f).expect("header");
		assert_eq!(h.frame_size, f.len());
		let d = dec.decode_frame(f).expect("decode");
		assert!(d.complete, "frame decodes completely");
		out.extend(d.pcm.iter().map(|&s| f32::from(s)));
	}
	let skip = ENCODER_DELAY as usize * usize::from(channels);
	assert!(out.len() >= skip + pcm.len());
	(out[skip..skip + pcm.len()].to_vec(), frames)
}

fn snr(reference: &[f32], decoded: &[f32]) -> f64 {
	let (mut s, mut e) = (0f64, 0f64);
	for (a, b) in reference.iter().zip(decoded) {
		s += f64::from(*a).powi(2);
		e += f64::from(a - b).powi(2);
	}
	10.0 * (s / e.max(1e-9)).log10()
}

#[test]
fn stereo_round_trip_is_close_and_constant_rate() {
	let pcm = signal(44_100, 2, 1.5, 1);
	let (decoded, frames) = round_trip(&pcm, 44_100, 2, 128_000);
	let q = snr(&pcm, &decoded);
	eprintln!("stereo 128k SNR {q:.1} dB");
	assert!(q > 20.0, "SNR {q:.1} dB");
	// 128 kb/s at 44.1 kHz: 417 or 418 bytes, averaging 417.96.
	let bytes: usize = frames.iter().map(Vec::len).sum();
	assert!(frames.iter().all(|f| f.len() == 417 || f.len() == 418));
	let avg = bytes as f64 / frames.len() as f64;
	assert!((avg - 417.96).abs() < 0.6, "average frame {avg}");
	// Correlated channels → mid/side frames.
	let h = crate::codecs::mp3::FrameHeader::parse(&frames[5]).unwrap();
	assert_eq!(h.mode_extension & 2, 2);
}

#[test]
fn quality_rises_with_bit_rate() {
	let pcm = signal(48_000, 2, 1.0, 7);
	let low = snr(&pcm, &round_trip(&pcm, 48_000, 2, 64_000).0);
	let high = snr(&pcm, &round_trip(&pcm, 48_000, 2, 256_000).0);
	eprintln!("64k {low:.1} dB, 256k {high:.1} dB");
	assert!(high > low + 6.0, "64k {low:.1} dB, 256k {high:.1} dB");
}

#[test]
fn mono_and_low_rates_stay_valid() {
	let pcm = signal(32_000, 1, 1.0, 3);
	let (decoded, frames) = round_trip(&pcm, 32_000, 1, 32_000);
	assert!(frames.iter().all(|f| f.len() == 144));
	assert!(snr(&pcm, &decoded) > 8.0);
}

#[test]
fn silence_and_short_input() {
	let pcm = vec![0.0f32; 2 * 300];
	let (decoded, frames) = round_trip(&pcm, 44_100, 2, 128_000);
	assert!(decoded.iter().all(|&s| s == 0.0));
	// 1152 priming + 300 samples fit in two frames.
	assert_eq!(frames.len(), 2);
}

#[test]
fn rate_and_channel_checks() {
	assert!(Mp3EncoderState::new(22_050, 2, 128_000).is_err());
	assert!(Mp3EncoderState::new(44_100, 3, 128_000).is_err());
	// Rounded to the nearest MPEG-1 rate.
	assert_eq!(Mp3EncoderState::new(44_100, 2, 150_000).unwrap().bitrate, 160_000);
}

#[test]
fn packets_carry_gapless_durations() {
	use crate::core::Encoder as _;
	let enc = Mp3Encoder::new(StreamId(0));
	let params =
		crate::core::Stream::audio(StreamId(0), 44_100, 1, crate::core::CodecId::new("mp3")).parameters;
	let mut state = enc.create_state(&params);
	let mut enc_state = Mp3EncoderState::new(44_100, 1, 128_000).unwrap();
	enc_state.push(&vec![100.0; 5000]);
	let mut packets: Vec<Packet> =
		enc_state.encode_ready().into_iter().map(|(d, i)| enc.packet(d, i, &enc_state)).collect();
	packets.extend(enc_state.flush().into_iter().map(|(d, i)| enc.packet(d, i, &enc_state)));
	let total: u64 = packets.iter().map(|p| p.duration.unwrap().ticks()).sum();
	assert_eq!(total, 5000 + u64::from(ENCODER_DELAY));
	assert!(matches!(&state, State::Audio(_)));
	let _ = enc.flush(&mut state).unwrap();
}
