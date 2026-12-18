//! DTS core decoder tests. References are FFmpeg `framecrc` dumps of its
//! bit-exact fixed-point decode (`-flags +bitexact -core_only 1`, output as
//! interleaved `s32`), so a match is exact. Besides FFmpeg's own encoder
//! (which uses few coding tools), two streams come from
//! `tools/gen_dts_stream.py`: random but valid frames that exercise
//! joint intensity, VQ high frequencies, transients, Huffman-coded scale
//! factors and bit allocation, block codes, ADPCM prediction, sum /
//! difference coding, both filter banks, CRC words and per-subsubframe
//! DSYNC, one of them packed into 14-bit little-endian words.

use crate::common::{fixture, memory};
use rmp::container::dts::DtsDemuxer;
use rmp::core::{Demuxer, Frame, Resolver};

fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

fn assert_matches_ffmpeg(path: &str, framecrc: &str, channels: usize) {
	let mut demuxer = DtsDemuxer::new(memory(fixture(path))).unwrap();
	let stream = demuxer.streams().streams[0].clone();
	assert_eq!(stream.parameters.codec.id, "dts");
	assert_eq!(stream.parameters.channels, Some(channels as u8));
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut crcs = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		for f in decoder.decode(&mut state, p).unwrap().value {
			let Frame::Audio(a) = f else { panic!() };
			// Planar to interleaved, as FFmpeg's pcm_s32le packs it.
			let n = a.nb_samples;
			let mut interleaved = Vec::with_capacity(a.data.len());
			for i in 0..n {
				for ch in 0..channels {
					let at = (ch * n + i) * 4;
					interleaved.extend_from_slice(&a.data[at..at + 4]);
				}
			}
			crcs.push(adler32(&interleaved));
		}
	}
	let want: Vec<u32> = String::from_utf8(fixture(framecrc))
		.unwrap()
		.lines()
		.filter(|l| !l.starts_with('#'))
		.map(|l| {
			u32::from_str_radix(l.rsplit(',').next().unwrap().trim().trim_start_matches("0x"), 16)
				.unwrap()
		})
		.collect();
	assert_eq!(crcs, want);
}

#[test]
fn ffmpeg_encoded_5_1() {
	assert_matches_ffmpeg("dts/ffmpeg_5.1.dts", "dts/ffmpeg_5.1.framecrc", 6);
}

#[test]
fn joint_intensity_vq_and_lfe() {
	assert_matches_ffmpeg("dts/random_joint_lfe.dts", "dts/random_joint_lfe.framecrc", 6);
}

#[test]
fn crc_dsync_and_14_bit_packing() {
	assert_matches_ffmpeg("dts/random_crc_le14.dts", "dts/random_crc_le14.framecrc", 4);
}

#[test]
fn damaged_frames_do_not_panic() {
	let data = fixture("dts/random_joint_lfe.dts");
	let mut demuxer = DtsDemuxer::new(memory(data)).unwrap();
	let stream = demuxer.streams().streams[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut rng = crate::common::Rng::new(5);
	while let Some(p) = demuxer.read().unwrap() {
		for _ in 0..200 {
			let mut bad = p.clone();
			for _ in 0..1 + rng.below(6) {
				let at = 4 + rng.below(bad.data.len() - 4);
				bad.data[at] = rng.next() as u8;
			}
			let _ = decoder.decode(&mut state, bad);
		}
	}
}
