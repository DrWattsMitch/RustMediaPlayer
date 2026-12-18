//! Dolby TrueHD and MLP decoder and raw-stream demuxer tests. Both codecs
//! are lossless, so FFmpeg's `framecrc` (interleaved `s32` / `s16`) must
//! match exactly; packets are compared with ffprobe's dump
//! (`tools/make_fixtures.sh`).

use crate::common::{Rng, fixture, memory};
use rmp::container::detect;
use rmp::container::mlp::MlpDemuxer;
use rmp::core::{Demuxer, Frame, Packet, Resolver};

fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

fn framecrc(path: &str) -> Vec<u32> {
	String::from_utf8(fixture(path))
		.unwrap()
		.lines()
		.filter(|l| !l.starts_with('#'))
		.map(|l| {
			u32::from_str_radix(l.rsplit(',').next().unwrap().trim().trim_start_matches("0x"), 16)
				.unwrap()
		})
		.collect()
}

/// Decodes `packets`, returning one checksum per output frame and all the
/// sample bytes.
fn decode(path: &str, packets: Vec<Packet>) -> (Vec<u32>, Vec<u8>) {
	let demuxer = MlpDemuxer::new(memory(fixture(path))).unwrap();
	let stream = demuxer.streams().streams[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let (mut crcs, mut all) = (Vec::new(), Vec::new());
	for p in packets {
		for f in decoder.decode(&mut state, p).unwrap().value {
			let Frame::Audio(a) = f else { panic!() };
			crcs.push(adler32(&a.data));
			all.extend_from_slice(&a.data);
		}
	}
	(crcs, all)
}

fn packets(path: &str) -> Vec<Packet> {
	let mut demuxer = MlpDemuxer::new(memory(fixture(path))).unwrap();
	let mut out = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		out.push(p);
	}
	out
}

fn assert_matches_ffmpeg(path: &str, reference: &str, codec: &str, channels: u8) {
	let demuxer = MlpDemuxer::new(memory(fixture(path))).unwrap();
	let stream = &demuxer.streams().streams[0];
	assert_eq!(stream.parameters.codec.id, codec);
	assert_eq!(stream.parameters.channels, Some(channels));
	let (crcs, _) = decode(path, packets(path));
	assert_eq!(crcs, framecrc(reference));
}

#[test]
fn truehd_5_1_two_substreams() {
	assert_matches_ffmpeg("mlp/ffmpeg_5.1.thd", "mlp/ffmpeg_5.1.framecrc", "truehd", 6);
}

#[test]
fn truehd_4_1_at_44_1_khz() {
	assert_matches_ffmpeg("mlp/ffmpeg_4.1_44k.thd", "mlp/ffmpeg_4.1_44k.framecrc", "truehd", 5);
}

#[test]
fn mlp_16_bit_5_1() {
	assert_matches_ffmpeg("mlp/ffmpeg_5.1_s16.mlp", "mlp/ffmpeg_5.1_s16.framecrc", "mlp", 6);
}

#[test]
fn several_access_units_per_packet() {
	// Matroska blocks may carry more than one access unit.
	let path = "mlp/ffmpeg_5.1.thd";
	let single = packets(path);
	let mut merged: Vec<Packet> = Vec::new();
	for chunk in single.chunks(3) {
		let mut p = chunk[0].clone();
		for q in &chunk[1..] {
			p.data.extend_from_slice(&q.data);
		}
		merged.push(p);
	}
	assert_eq!(decode(path, merged).1, decode(path, single).1);
}

#[test]
fn packets_match_ffprobe() {
	let got = packets("mlp/ffmpeg_5.1.thd");
	let want: Vec<(f64, usize, bool)> = String::from_utf8(fixture("mlp/ffmpeg_5.1.packets.csv"))
		.unwrap()
		.lines()
		.map(|l| {
			let f: Vec<&str> = l.split(',').collect();
			(f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].starts_with('K'))
		})
		.collect();
	assert_eq!(got.len(), want.len());
	for (p, (pts, size, key)) in got.iter().zip(want) {
		assert!((p.pts.unwrap().as_seconds() - pts).abs() < 1e-6);
		assert_eq!(p.data.len(), size);
		assert_eq!(p.keyframe, key);
	}
}

#[test]
fn seeking_lands_on_major_sync() {
	let mut demuxer = MlpDemuxer::new(memory(fixture("mlp/ffmpeg_5.1.thd"))).unwrap();
	assert!((demuxer.duration().as_seconds() - 0.12).abs() < 0.03);
	demuxer.seek(0.06).unwrap();
	let p = demuxer.read().unwrap().unwrap();
	assert!(p.keyframe);
	assert!((p.pts.unwrap().as_seconds() - 0.06).abs() < 0.03);
	demuxer.seek(0.0).unwrap();
	assert_eq!(demuxer.read().unwrap().unwrap().pts.unwrap().ticks(), 0);
}

#[test]
fn detection_picks_mlp_and_truehd() {
	for (path, codec) in [("mlp/ffmpeg_5.1.thd", "truehd"), ("mlp/ffmpeg_5.1_s16.mlp", "mlp")] {
		let data = fixture(path);
		let demuxer = detect(&data[..4096], memory(data.clone())).unwrap();
		assert_eq!(demuxer.streams().streams[0].parameters.codec.id, codec);
	}
}

#[test]
fn damaged_units_do_not_panic() {
	let path = "mlp/ffmpeg_5.1.thd";
	let demuxer = MlpDemuxer::new(memory(fixture(path))).unwrap();
	let stream = demuxer.streams().streams[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut rng = Rng::new(7);
	for p in packets(path) {
		for _ in 0..50 {
			let mut bad = p.clone();
			for _ in 0..1 + rng.below(6) {
				let at = rng.below(bad.data.len());
				bad.data[at] = rng.next() as u8;
			}
			let _ = decoder.decode(&mut state, bad);
		}
		let _ = decoder.decode(&mut state, p);
	}
}
