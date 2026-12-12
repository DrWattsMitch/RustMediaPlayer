//! MPEG audio Layer I and II (`mp1`, `mp2`) against FFmpeg's float
//! decoders (`mp1float`, `mp2float`): every sample within one LSB.
//! Fixtures: `tools/make_fixtures.sh` (MP2 section).

use crate::common::{fixture, memory};
use rmp::codecs::mp3::{Mp3DecoderState, decoder::decode_packet};
use rmp::container::mp3::demuxer::Mp3Demuxer;
use rmp::core::{Demuxer, Frame, Resolver};

fn pcm(path: &str) -> Vec<i16> {
	fixture(path).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

fn assert_matches_ffmpeg(stream: &str, layer: u8, channels: u8, sample_rate: u32) {
	let mut decoder = Mp3DecoderState::new();
	let frames = decode_packet(&mut decoder, &fixture(stream)).unwrap();
	assert!(frames.iter().all(|f| f.header.layer == layer && f.complete));
	assert!(
		frames.iter().all(|f| f.header.channels() == channels && f.header.sample_rate == sample_rate)
	);
	let ours: Vec<i16> = frames.iter().flat_map(|f| f.pcm.iter().copied()).collect();
	let reference = pcm(&format!("{}.ffmpeg.s16le", stream.rsplit_once('.').unwrap().0));
	assert_eq!(ours.len(), reference.len(), "{stream}");

	let (mut signal, mut noise) = (0f64, 0f64);
	for (&a, &b) in ours.iter().zip(&reference) {
		let diff = i32::from(a) - i32::from(b);
		assert!(diff.abs() <= 1, "{stream}: sample differs by {diff}");
		signal += f64::from(b).powi(2);
		noise += f64::from(diff).powi(2);
	}
	let snr = 10.0 * (signal / noise.max(1.0)).log10();
	assert!(snr > 85.0, "{stream}: SNR {snr:.1} dB");
	assert_eq!(decoder.concealed_frames, 0);
}

#[test]
fn layer2_joint_stereo_matches_ffmpeg() {
	// twolame, 128 kbit/s; the last frame is joint stereo (intensity bound).
	assert_matches_ffmpeg("mp2/joint_48k.mp2", 2, 2, 48_000);
}

#[test]
fn layer2_mpeg2_low_sample_rate_matches_ffmpeg() {
	// MPEG-2 LSF Layer II (ISO 13818-3 allocation table).
	assert_matches_ffmpeg("mp2/lsf_24k.mp2", 2, 2, 24_000);
}

#[test]
fn layer2_low_bitrate_table_matches_ffmpeg() {
	// 48 kbit/s mono at 32 kHz selects the 12-band table B.2d.
	assert_matches_ffmpeg("mp2/lowrate_32k_mono.mp2", 2, 1, 32_000);
}

#[test]
fn layer1_matches_ffmpeg() {
	// Random allocations, scalefactors and samples in joint stereo
	// (tools/gen_layer1_stream.py): every Layer I code path.
	assert_matches_ffmpeg("mp2/random_layer1_joint.mp1", 1, 2, 48_000);
}

#[test]
fn demuxes_and_resolves_mp2_files() {
	let mut demuxer = Mp3Demuxer::new(memory(fixture("mp2/joint_48k.mp2"))).unwrap();
	let stream = demuxer.streams().streams[0].clone();
	assert_eq!(stream.parameters.codec.id, "mp2");
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut samples = 0;
	while let Some(packet) = demuxer.read().unwrap() {
		for frame in decoder.decode(&mut state, packet).unwrap().value {
			let Frame::Audio(frame) = frame else { panic!("audio expected") };
			assert_eq!(frame.nb_samples, 1152);
			samples += frame.nb_samples;
		}
	}
	assert_eq!(samples * 2 * 2, fixture("mp2/joint_48k.ffmpeg.s16le").len());
}

#[test]
fn truncated_layer2_stream_decodes_its_complete_frames() {
	let mut data = fixture("mp2/lsf_24k.mp2");
	// Cut the stream mid-frame: the complete frames still decode.
	let len = data.len();
	data.truncate(len - 100);
	let mut decoder = Mp3DecoderState::new();
	let frames = decode_packet(&mut decoder, &data).unwrap();
	assert!(!frames.is_empty());
}
