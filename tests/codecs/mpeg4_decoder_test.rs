//! MPEG-4 Part 2 video decoder tests. References are FFmpeg `framecrc`
//! dumps of its C decoding path with one thread (`ffmpeg -cpuflags 0
//! -threads 1`; FFmpeg's frame threads can decode interlaced direct-mode
//! B macroblocks differently), so a match is bit-exact. The AVI fixtures
//! cover packed B frames (Xvid) and quarter-pel with 4MV; these cover
//! interlaced field DCT / field prediction and global motion compensation.

use crate::common::{fixture, memory};
use rmp::container::avi::AviDemuxer;
use rmp::container::mkv::demuxer::MkvDemuxer;
use rmp::core::{Demuxer, Frame, Resolver, StreamKind};

fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

fn assert_decodes_like_ffmpeg(mut demuxer: Box<dyn Demuxer>, framecrc: &str) {
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	assert_eq!(stream.parameters.codec.id, "mpeg4");
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut frames = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		if p.stream_id == stream.id {
			frames.extend(decoder.decode(&mut state, p).unwrap().value);
		}
	}
	frames.extend(decoder.flush(&mut state).unwrap().value);
	let want: Vec<u32> = String::from_utf8(fixture(framecrc))
		.unwrap()
		.lines()
		.filter(|l| !l.starts_with('#'))
		.map(|l| {
			u32::from_str_radix(l.rsplit(',').next().unwrap().trim().trim_start_matches("0x"), 16)
				.unwrap()
		})
		.collect();
	assert_eq!(frames.len(), want.len(), "frame count");
	for (i, (frame, crc)) in frames.iter().zip(want).enumerate() {
		let Frame::Video(v) = frame else { panic!() };
		assert_eq!(adler32(&v.data()), crc, "frame {i}");
	}
}

#[test]
fn interlaced_field_dct_and_field_prediction() {
	let demuxer = MkvDemuxer::new(memory(fixture("mpeg4/interlaced.mkv"))).unwrap();
	assert_decodes_like_ffmpeg(Box::new(demuxer), "mpeg4/interlaced.framecrc");
}

#[test]
fn xvid_global_motion_compensation() {
	let demuxer = AviDemuxer::new(memory(fixture("mpeg4/xvid_gmc.avi"))).unwrap();
	assert_decodes_like_ffmpeg(Box::new(demuxer), "mpeg4/xvid_gmc.framecrc");
}

#[test]
fn damaged_streams_do_not_panic() {
	let data = fixture("mpeg4/xvid_gmc.avi");
	let demuxer = AviDemuxer::new(memory(data)).unwrap();
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let mut demuxer: Box<dyn Demuxer> = Box::new(demuxer);
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut rng = crate::common::Rng::new(11);
	let mut state = decoder.create_state(&stream.parameters);
	while let Some(mut p) = demuxer.read().unwrap() {
		for _ in 0..rng.below(8) {
			let at = rng.below(p.data.len());
			p.data[at] = rng.next() as u8;
		}
		let _ = decoder.decode(&mut state, p);
	}
	let _ = decoder.flush(&mut state);
}
