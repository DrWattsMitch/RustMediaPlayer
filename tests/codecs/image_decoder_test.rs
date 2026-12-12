//! JPEG and PNG decoding. JPEG planes must equal FFmpeg's (C IDCT) byte for
//! byte; PNG pixels must equal Pillow's (8-bit) or FFmpeg's (16-bit, high
//! bytes). Fixtures: `tests/fixtures/image/reference.txt` and
//! `tools/make_fixtures.sh` (image section). 60×36 pixels, so JPEG MCUs and
//! PNG rows are partial.

use crate::common::{fixture, memory};
use rmp::codecs::image::{self, ImageFormat};
use rmp::container::mp4::demuxer::Mp4Demuxer;
use rmp::core::{Demuxer, Frame, Packet, Resolver, StreamId, StreamKind};

/// zlib's Adler-32 (seeded with 1).
fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (1u32, 0u32);
	for &x in data {
		a = (a + u32::from(x)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

fn reference(name: &str) -> u32 {
	let text = String::from_utf8(fixture("image/reference.txt")).unwrap();
	let line = text.lines().find(|l| l.starts_with(name)).unwrap();
	u32::from_str_radix(line.rsplit(' ').next().unwrap().trim_start_matches("0x"), 16).unwrap()
}

#[test]
fn jpeg_planes_match_ffmpeg() {
	for (name, format) in [
		("baseline_420.jpg", ImageFormat::Yuv420),
		("progressive_444.jpg", ImageFormat::Yuv444),
		("gray.jpg", ImageFormat::Gray),
		("restart_420.jpg", ImageFormat::Yuv420),
	] {
		let img = image::decode(&fixture(&format!("image/{name}"))).unwrap();
		assert_eq!((img.width, img.height, img.format), (60, 36, format), "{name}");
		assert_eq!(adler32(&img.data), reference(name), "{name} differs from FFmpeg");
	}
}

#[test]
fn png_pixels_match_the_references() {
	for name in ["palette_4bit.png", "palette_trns.png", "rgb.png", "gray16.png", "adam7_rgba16.png"]
	{
		let img = image::decode(&fixture(&format!("image/{name}"))).unwrap();
		assert_eq!((img.width, img.height), (60, 36), "{name}");
		assert_eq!(adler32(&img.to_rgba()), reference(name), "{name}");
	}
	let img = image::decode(&fixture("image/palette_trns.png")).unwrap();
	assert_eq!(img.format, ImageFormat::Rgba);
	let img = image::decode(&fixture("image/gray16.png")).unwrap();
	assert_eq!(img.format, ImageFormat::Gray16);
}

#[test]
fn adobe_cmyk_jpeg_becomes_rgb() {
	let cmyk = image::decode(&fixture("image/cmyk.jpg")).unwrap();
	assert_eq!(cmyk.format, ImageFormat::Rgb);
	let rgb = image::decode(&fixture("image/rgb.png")).unwrap();
	let (a, b) = (cmyk.to_rgba(), rgb.to_rgba());
	let mean =
		a.iter().zip(&b).map(|(&x, &y)| f64::from(x.abs_diff(y))).sum::<f64>() / a.len() as f64;
	assert!(mean < 6.0, "mean difference {mean}");
}

#[test]
fn cover_art_decodes() {
	let demuxer = Mp4Demuxer::new(memory(fixture("mp4/aac_tagged_cover.m4a"))).unwrap();
	let cover = &demuxer.metadata().images[0];
	let img = cover.decode().unwrap();
	assert_eq!((img.width, img.height), (16, 16));
	// lavfi's "blue", through FFmpeg's YUV round trip.
	assert!(
		img.to_rgba().chunks_exact(4).all(|p| p[0] < 8 && p[1] < 8 && p[2] > 240 && p[3] == 255),
		"{:?}",
		&img.to_rgba()[..4]
	);
}

#[test]
fn mjpeg_and_png_streams_decode_through_the_resolver() {
	for (codec, name, format) in
		[("mjpeg", "baseline_420.jpg", "yuv420p"), ("png", "rgb.png", "rgb24")]
	{
		let mut stream =
			rmp::core::Stream::video(StreamId(0), 60, 36, format, rmp::core::CodecId::new(codec));
		stream.kind = StreamKind::Video;
		let decoder = Resolver::new().decoder_for(&stream).unwrap();
		let mut state = decoder.create_state(&stream.parameters);
		let frames = decoder
			.decode(&mut state, Packet::new(StreamId(0), fixture(&format!("image/{name}"))))
			.unwrap()
			.value;
		let Frame::Video(v) = &frames[0] else { panic!("video expected") };
		assert_eq!((v.width, v.height), (60, 36));
		assert_eq!(v.pixel.name(), format);
	}
}

#[test]
fn damaged_images_fail_cleanly() {
	let mut seed = 99u64;
	for name in [
		"baseline_420.jpg",
		"progressive_444.jpg",
		"restart_420.jpg",
		"palette_trns.png",
		"adam7_rgba16.png",
	] {
		let data = fixture(&format!("image/{name}"));
		for round in 0..300 {
			let mut bad = data.clone();
			seed ^= seed << 13;
			seed ^= seed >> 7;
			seed ^= seed << 17;
			match round % 3 {
				0 => bad.truncate(seed as usize % data.len()),
				_ => {
					for k in 0..1 + round % 8 {
						let at = (seed as usize).wrapping_add(k * 7919) % bad.len();
						bad[at] ^= (seed >> 8) as u8 | 1;
					}
				}
			}
			let _ = image::decode(&bad);
		}
	}
}
