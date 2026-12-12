//! MPEG-1/2 video decoder tests. References are FFmpeg `framecrc` dumps of
//! its C decoding path (`ffmpeg -cpuflags 0 -idct simple -i X -f framecrc`),
//! so a match is bit-exact. Streams (see `tools/make_fixtures.sh`) cover
//! progressive B frames, interlaced 4:2:2 frame pictures with field
//! prediction / field DCT / alternate scan / non-linear quantiser /
//! intra VLC table / 10-bit DC, field pictures with B fields and 16×8
//! prediction, dual prime in frame and field pictures, MPEG-1, and MPEG-2
//! in a transport stream next to MP2 audio.

use crate::common::{Rng, fixture, memory};
use rmp::codecs::mpeg2::Mpeg2DecoderState;
use rmp::codecs::resilience::ErrorPolicy;
use rmp::container::mkv::demuxer::MkvDemuxer;
use rmp::container::mpegts::TsDemuxer;
use rmp::core::{Demuxer, Frame, Keyframe, Packet, Resolver, Stream, StreamKind, VideoFrame};

/// framecrc's adler32 (`av_adler32_update` seeded with 0, not 1).
fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

/// `(size, adler32)` of each frame in a framecrc file.
fn reference(path: &str) -> Vec<(usize, u32)> {
	String::from_utf8(fixture(path))
		.unwrap()
		.lines()
		.filter(|l| !l.starts_with('#'))
		.map(|l| {
			let f: Vec<&str> = l.split(',').map(str::trim).collect();
			(f[4].parse().unwrap(), u32::from_str_radix(f[5].trim_start_matches("0x"), 16).unwrap())
		})
		.collect()
}

fn open(path: &str) -> Box<dyn Demuxer> {
	if path.ends_with(".ts") {
		Box::new(TsDemuxer::new(memory(fixture(path))).unwrap())
	} else {
		Box::new(MkvDemuxer::new(memory(fixture(path))).unwrap())
	}
}

fn video_packets(path: &str) -> (Stream, Vec<Packet>) {
	let mut demuxer = open(path);
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let mut packets = Vec::new();
	while let Some(packet) = demuxer.read().unwrap() {
		if packet.stream_id == stream.id {
			packets.push(packet);
		}
	}
	(stream, packets)
}

fn decode(stream: &Stream, packets: Vec<Packet>) -> Vec<VideoFrame> {
	let decoder = Resolver::new().decoder_for(stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut frames = Vec::new();
	for packet in packets {
		for frame in decoder.decode(&mut state, packet).unwrap().value {
			let Frame::Video(v) = frame else { panic!("video expected") };
			frames.push(v);
		}
	}
	for frame in decoder.flush(&mut state).unwrap().value {
		let Frame::Video(v) = frame else { panic!("video expected") };
		frames.push(v);
	}
	frames
}

fn assert_bit_exact(path: &str, codec: &str) -> Vec<VideoFrame> {
	let (stream, packets) = video_packets(path);
	assert_eq!(stream.parameters.codec.id, codec);
	let frames = decode(&stream, packets);
	let want = reference(&format!("{}.framecrc", path.rsplit_once('.').unwrap().0));
	assert_eq!(frames.len(), want.len(), "{path}: frame count");
	for (i, (frame, &(size, crc))) in frames.iter().zip(&want).enumerate() {
		let data = frame.data();
		assert_eq!(data.len(), size, "{path}: frame {i} size");
		assert_eq!(adler32(&data), crc, "{path}: frame {i} differs from FFmpeg");
		assert!(!frame.corrupt, "{path}: frame {i} concealed");
	}
	frames
}

#[test]
fn progressive_b_frames_match_ffmpeg() {
	let frames = assert_bit_exact("mpeg2/progressive_bframes.mkv", "mpeg2video");
	// Display order: timestamps rise, the first frame is the key frame.
	assert_eq!(frames[0].keyframe, Keyframe::Key);
	let pts: Vec<f64> = frames.iter().map(|f| f.pts.unwrap().as_seconds()).collect();
	assert!(pts.windows(2).all(|w| w[1] > w[0]), "pts not in display order: {pts:?}");
}

#[test]
fn interlaced_422_frame_pictures_match_ffmpeg() {
	let frames = assert_bit_exact("mpeg2/interlaced_422.mkv", "mpeg2video");
	assert_eq!(frames[0].pixel.format, rmp::core::PixelFormat::YUV422);
}

#[test]
fn field_pictures_with_b_fields_match_ffmpeg() {
	assert_bit_exact("mpeg2/fields_bframes.mkv", "mpeg2video");
}

#[test]
fn dual_prime_field_pictures_match_ffmpeg() {
	assert_bit_exact("mpeg2/fields_dualprime.mkv", "mpeg2video");
}

#[test]
fn dual_prime_frame_pictures_match_ffmpeg() {
	assert_bit_exact("mpeg2/frame_dualprime.mkv", "mpeg2video");
}

#[test]
fn mpeg1_matches_ffmpeg() {
	assert_bit_exact("mpeg2/mpeg1_bframes.mkv", "mpeg1video");
}

#[test]
fn transport_stream_video_and_mp2_audio_decode() {
	assert_bit_exact("mpegts/mpeg2_mp2.ts", "mpeg2video");
	// The broadcast pairing: MP2 audio next to the video decodes too.
	let mut demuxer = open("mpegts/mpeg2_mp2.ts");
	let audio = demuxer.streams().by_kind(StreamKind::Audio)[0].clone();
	assert_eq!(audio.parameters.codec.id, "mp2");
	let decoder = Resolver::new().decoder_for(&audio).unwrap();
	let mut state = decoder.create_state(&audio.parameters);
	let mut samples = 0;
	while let Some(packet) = demuxer.read().unwrap() {
		if packet.stream_id == audio.id {
			for frame in decoder.decode(&mut state, packet).unwrap().value {
				let Frame::Audio(a) = frame else { panic!("audio expected") };
				samples += a.nb_samples;
			}
		}
	}
	assert!(samples >= 44_100 / 2, "only {samples} samples");
}

#[test]
fn flush_restarts_at_the_next_i_picture() {
	let (stream, packets) = video_packets("mpeg2/progressive_bframes.mkv");
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	for packet in packets.iter().take(4).cloned() {
		decoder.decode(&mut state, packet).unwrap();
	}
	// A seek: flush, then continue from a P picture. Nothing may come out
	// until the next I picture, and that one must be a clean key frame.
	decoder.flush(&mut state).unwrap();
	let mut first = None;
	for packet in packets.iter().skip(4).cloned() {
		for frame in decoder.decode(&mut state, packet).unwrap().value {
			let Frame::Video(v) = frame else { panic!() };
			first.get_or_insert(v);
		}
	}
	let first = first.expect("frames after the next I picture");
	assert_eq!(first.keyframe, Keyframe::Key);
	assert!(!first.corrupt);
}

#[test]
fn damaged_packets_are_concealed_without_panicking() {
	let (stream, packets) = video_packets("mpeg2/fields_bframes.mkv");
	let clean = decode(&stream, packets.clone()).len();
	let mut rng = Rng::new(7);
	for round in 0..20 {
		let mut damaged = packets.clone();
		for packet in damaged.iter_mut() {
			let mut data = packet.data.to_vec();
			for _ in 0..1 + round % 4 {
				let at = (rng.next() as usize) % data.len();
				data[at] ^= 1 << (rng.next() % 8);
			}
			if round % 5 == 4 {
				data.truncate(data.len() * 3 / 4);
			}
			packet.data = data;
		}
		let decoder = Resolver::new().decoder_for(&stream).unwrap();
		let mut state = decoder.create_state(&stream.parameters);
		let mut out = 0;
		for packet in damaged {
			out += decoder.decode(&mut state, packet).map(|o| o.value.len()).unwrap_or(0);
		}
		out += decoder.flush(&mut state).unwrap().value.len();
		// Each packet holds a field pair; a damaged picture_structure can
		// split a pair into two frames, but never more.
		assert!(out <= 2 * clean, "round {round}: {out} frames from {clean} packets");
	}
}

#[test]
fn strict_policy_reports_damaged_slices() {
	let (_, packets) = video_packets("mpeg2/progressive_bframes.mkv");
	let mut dec = Mpeg2DecoderState::new().with_policy(ErrorPolicy::Strict);
	let mut data = packets[0].data.to_vec();
	// Corrupt the middle of the I picture's slice data.
	let mid = data.len() / 2;
	for b in &mut data[mid..mid + 16] {
		*b = 0xFF;
	}
	assert!(dec.decode(&data, None).is_err());

	let mut dec = Mpeg2DecoderState::new().with_policy(ErrorPolicy::Conceal);
	let frames = dec.decode(&data, None).unwrap();
	let frames: Vec<_> = frames.into_iter().chain(dec.flush()).collect();
	assert_eq!(frames.len(), 1);
	assert!(frames[0].corrupt);
	assert!(dec.concealed_macroblocks > 0);
}
