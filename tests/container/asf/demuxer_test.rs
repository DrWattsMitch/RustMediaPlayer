//! ASF demuxer and WMA v1/v2 decoder tests against ffprobe packet dumps,
//! FFmpeg `framecrc` (MPEG-4 video, bit-exact) and FFmpeg's WMA output as
//! s16 PCM (WMA is floating point: within one step).

use crate::avi_demuxer_test::{assert_packets_match, assert_video_matches};
use crate::common::{Rng, fixture, memory, read_all};
use rmp::container::asf::AsfDemuxer;
use rmp::container::detect;
use rmp::core::{Demuxer, Frame, Resolver};

fn open(path: &str) -> AsfDemuxer {
	AsfDemuxer::new(memory(fixture(path))).unwrap()
}

#[test]
fn mpeg4_and_wmav2_in_small_packets() {
	let mut demuxer = open("asf/mpeg4_wmav2.asf");
	let codecs: Vec<&str> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.as_str()).collect();
	assert_eq!(codecs, ["mpeg4", "wmav2"]);
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "asf/mpeg4_wmav2.packets.csv", 0);
	assert_packets_match(&packets, 1, "asf/mpeg4_wmav2.packets.csv", 1);
	assert_video_matches(&demuxer, &packets, "asf/mpeg4_wmav2.framecrc");
}

#[test]
fn wmv2_and_wmav1() {
	let mut demuxer = open("asf/wmv2_wmav1.wmv");
	let codecs: Vec<&str> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.as_str()).collect();
	assert_eq!(codecs, ["wmv2", "wmav1"]);
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "asf/wmv2_wmav1.packets.csv", 0);
	assert_packets_match(&packets, 1, "asf/wmv2_wmav1.packets.csv", 1);
}

/// Decodes a WMA-only file and compares with FFmpeg's s16 output.
fn assert_wma_matches(path: &str, reference: &str) {
	let mut demuxer = open(path);
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, &path.replace(".wma", ".packets.csv"), 0);
	let stream = demuxer.streams().streams[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut frames = Vec::new();
	for p in packets {
		frames.extend(decoder.decode(&mut state, p).unwrap().value);
	}
	frames.extend(decoder.flush(&mut state).unwrap().value);
	let channels = usize::from(stream.parameters.channels.unwrap());
	let mut got = Vec::new();
	for f in frames {
		let Frame::Audio(a) = f else { panic!() };
		let n = a.nb_samples;
		let plane = |ch: usize, i: usize| {
			let at = (ch * n + i) * 4;
			f32::from_le_bytes(a.data[at..at + 4].try_into().unwrap())
		};
		for i in 0..n {
			for ch in 0..channels {
				got.push(plane(ch, i));
			}
		}
	}
	let want: Vec<i16> =
		fixture(reference).chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
	assert_eq!(got.len(), want.len());
	for (i, (g, w)) in got.iter().zip(&want).enumerate() {
		let g = (g * 32768.0).round().clamp(-32768.0, 32767.0) as i32;
		assert!((g - i32::from(*w)).abs() <= 1, "sample {i}: {g} vs {w}");
	}
}

#[test]
fn wmav2_128k() {
	assert_wma_matches("asf/wmav2_128k.wma", "asf/wmav2_128k.s16");
}

#[test]
fn wmav2_with_noise_coding() {
	assert_wma_matches("asf/wmav2_32k_noise.wma", "asf/wmav2_32k_noise.s16");
}

#[test]
fn wmav1_22khz() {
	assert_wma_matches("asf/wmav1_22k.wma", "asf/wmav1_22k.s16");
}

#[test]
fn seeking() {
	// With the simple index (coarse: one entry per second, preroll
	// included, as FFmpeg's muxer writes it).
	let mut demuxer = open("asf/mpeg4_wmav2.asf");
	demuxer.seek(1.0).unwrap();
	let packets = read_all(&mut demuxer);
	let video: Vec<_> = packets.iter().filter(|p| p.stream_id.0 == 0).collect();
	assert!(video[0].keyframe, "video resumes at a keyframe");
	assert!(video[0].pts.unwrap().as_seconds() <= 1.0);
	demuxer.seek(0.0).unwrap();
	assert_eq!(read_all(&mut demuxer).len(), read_all(&mut open("asf/mpeg4_wmav2.asf")).len());

	// Without it (file cut before the index): binary search on packet
	// send times.
	let mut data = fixture("asf/mpeg4_wmav2.asf");
	data.truncate(32855);
	let mut demuxer = AsfDemuxer::new(memory(data)).unwrap();
	demuxer.seek(0.8).unwrap();
	let packets = read_all(&mut demuxer);
	let video: Vec<_> = packets.iter().filter(|p| p.stream_id.0 == 0).collect();
	assert!(video[0].keyframe);
	let t = video[0].pts.unwrap().as_seconds();
	assert!(t > 0.3 && t <= 0.8, "resumed at {t}");
}

#[test]
fn corrupted_input_does_not_panic() {
	let clean = fixture("asf/mpeg4_wmav2.asf");
	let mut rng = Rng::new(11);
	for _ in 0..200 {
		let mut data = clean.clone();
		for _ in 0..1 + rng.below(20) {
			let at = rng.below(data.len());
			data[at] = rng.next() as u8;
		}
		if rng.below(4) == 0 {
			data.truncate(rng.below(data.len()));
		}
		if let Ok(mut demuxer) = AsfDemuxer::new(memory(data)) {
			let streams = demuxer.streams().streams.clone();
			let resolver = Resolver::new();
			let mut decoders: Vec<_> = streams
				.iter()
				.map(|s| {
					resolver.decoder_for(s).ok().map(|d| {
						let st = d.create_state(&s.parameters);
						(d, st)
					})
				})
				.collect();
			let mut n = 0;
			while let Ok(Some(p)) = demuxer.read() {
				if let Some(Some((d, st))) = decoders.get_mut(p.stream_id.0) {
					let _ = d.decode(st, p);
				}
				n += 1;
				if n > 10_000 {
					break;
				}
			}
			let _ = demuxer.seek(0.5);
			while let Ok(Some(_)) = demuxer.read() {}
		}
	}
}

#[test]
fn detection_picks_asf() {
	let data = fixture("asf/wmav2_128k.wma");
	let demuxer = detect(&data[..64], memory(data.clone())).unwrap();
	assert_eq!(demuxer.streams().streams[0].parameters.codec.id, "wmav2");
}
