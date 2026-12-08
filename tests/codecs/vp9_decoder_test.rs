//! VP9 decoder tests. References are FFmpeg `framecrc` dumps (adler32 of
//! every shown frame, `ffmpeg -c:v vp9 -i X -f framecrc`), so a match is
//! bit-exact. Streams are libvpx encodes covering hidden alt-ref frames and
//! superframes, compound prediction, odd sizes, profile 1 (4:2:2, sRGB
//! 4:4:4), lossless, tiles, segmentation, error resilience,
//! frame-parallel mode, profiles 2 and 3 (10 and 12 bits) and frame size
//! changes without key frames (prediction from scaled references).

use crate::common::{fixture, memory};
use rmp::codecs::vp9::Vp9DecoderState;
use rmp::container::mkv::demuxer::MkvDemuxer;
use rmp::core::{Demuxer, Frame, Keyframe, PixelFormat, Resolver, StreamKind, VideoFrame};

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
fn reference(name: &str) -> Vec<(usize, u32)> {
	String::from_utf8(fixture(&format!("vp9/{name}.framecrc")))
		.unwrap()
		.lines()
		.filter(|l| !l.starts_with('#'))
		.map(|l| {
			let f: Vec<&str> = l.split(',').map(str::trim).collect();
			(f[4].parse().unwrap(), u32::from_str_radix(f[5].trim_start_matches("0x"), 16).unwrap())
		})
		.collect()
}

fn decode(name: &str) -> Vec<VideoFrame> {
	let mut demuxer = MkvDemuxer::new(memory(fixture(&format!("vp9/{name}.webm")))).unwrap();
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	assert_eq!(stream.parameters.codec.id, "vp9");
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut frames = Vec::new();
	while let Some(packet) = demuxer.read().unwrap() {
		if packet.stream_id != stream.id {
			continue;
		}
		for frame in decoder.decode(&mut state, packet).unwrap().value {
			let Frame::Video(v) = frame else { panic!("video expected") };
			frames.push(v);
		}
	}
	// Frame threading holds the last pictures back until the flush.
	for frame in decoder.flush(&mut state).unwrap().value {
		let Frame::Video(v) = frame else { panic!("video expected") };
		frames.push(v);
	}
	frames
}

/// FFmpeg's planar layout of a frame (sRGB streams come out as packed
/// RGB24; FFmpeg's `gbrp` stores G, B, R planes).
fn planar(frame: &VideoFrame) -> Vec<u8> {
	if frame.pixel.format != PixelFormat::RGB24 {
		return frame.data().into_owned();
	}
	let data = frame.data();
	let px = data.chunks_exact(3);
	let mut out: Vec<u8> = px.clone().map(|p| p[1]).collect();
	out.extend(px.clone().map(|p| p[2]));
	out.extend(px.map(|p| p[0]));
	out
}

fn assert_bit_exact(name: &str, size: (u32, u32), format: PixelFormat) {
	assert_bit_exact_at(name, &[size], format, 8);
}

/// Like [`assert_bit_exact`] for a stream of `depth` bits whose frames take
/// the sizes of `sizes` in turn (one entry: every frame has that size).
fn assert_bit_exact_at(name: &str, sizes: &[(u32, u32)], format: PixelFormat, depth: u8) {
	let frames = decode(name);
	let reference = reference(name);
	assert_eq!(frames.len(), reference.len(), "{name}: frame count");
	let mut seen = Vec::new();
	for (i, (frame, &(bytes, hash))) in frames.iter().zip(&reference).enumerate() {
		let size = (frame.width, frame.height);
		if seen.last() != Some(&size) {
			seen.push(size);
		}
		assert_eq!((frame.pixel.format, frame.pixel.depth), (format, depth), "{name}");
		let data = planar(frame);
		assert_eq!(data.len(), bytes, "{name} frame {i}: size");
		assert_eq!(adler32(&data), hash, "{name} frame {i} differs from FFmpeg");
	}
	assert_eq!(seen, sizes, "{name}: frame sizes");
	assert_eq!(frames[0].keyframe, Keyframe::Key);
	// Every frame keeps its packet's timestamp, in order.
	let pts: Vec<u64> = frames.iter().map(|f| f.pts.unwrap().ticks()).collect();
	assert!(pts.windows(2).all(|w| w[0] < w[1]), "{name}: pts {pts:?}");
}

#[test]
fn hidden_altref_superframes_are_bit_exact() {
	assert_bit_exact("altref_176x144", (176, 144), PixelFormat::YUV420);
}

#[test]
fn profile_1_srgb_444_with_odd_size_is_bit_exact() {
	assert_bit_exact("odd_444_99x61", (99, 61), PixelFormat::RGB24);
}

#[test]
fn profile_1_422_is_bit_exact() {
	assert_bit_exact("p1_422_96x64", (96, 64), PixelFormat::YUV422);
}

#[test]
fn lossless_is_bit_exact() {
	assert_bit_exact("lossless_64x48", (64, 48), PixelFormat::YUV420);
}

#[test]
fn tile_columns_and_rows_are_bit_exact() {
	assert_bit_exact("tiles_512x128", (512, 128), PixelFormat::YUV420);
}

#[test]
fn segmentation_and_error_resilience_are_bit_exact() {
	assert_bit_exact("rt_aq_errres_160x96", (160, 96), PixelFormat::YUV420);
}

#[test]
fn frame_parallel_mode_is_bit_exact() {
	assert_bit_exact("frame_parallel_128x72", (128, 72), PixelFormat::YUV420);
}

#[test]
fn profile_2_10bit_with_altrefs_is_bit_exact() {
	assert_bit_exact_at("p2_420_10bit_176x144", &[(176, 144)], PixelFormat::YUV420, 10);
}

#[test]
fn profile_2_12bit_with_odd_size_is_bit_exact() {
	assert_bit_exact_at("p2_420_12bit_99x61", &[(99, 61)], PixelFormat::YUV420, 12);
}

#[test]
fn profile_3_444_10bit_is_bit_exact() {
	assert_bit_exact_at("p3_444_10bit_96x64", &[(96, 64)], PixelFormat::YUV444, 10);
}

#[test]
fn profile_3_422_12bit_is_bit_exact() {
	assert_bit_exact_at("p3_422_12bit_96x64", &[(96, 64)], PixelFormat::YUV422, 12);
}

#[test]
fn lossless_10bit_is_bit_exact() {
	assert_bit_exact_at("lossless_10bit_64x48", &[(64, 48)], PixelFormat::YUV420, 10);
}

#[test]
fn tiles_10bit_are_bit_exact() {
	assert_bit_exact_at("tiles_10bit_512x128", &[(512, 128)], PixelFormat::YUV420, 10);
}

/// One key frame, then inter frames of new sizes predicted from the
/// references of the old ones: down by 3/4 and 1/2, back up 2x (to the
/// key frame's size, whose golden reference is unscaled again), then an
/// odd size.
#[test]
fn resolution_changes_without_key_frames_are_bit_exact() {
	let sizes = [(176, 144), (132, 108), (88, 72), (176, 144), (131, 77)];
	assert_bit_exact_at("resize_420_176x144", &sizes, PixelFormat::YUV420, 8);
	let frames = decode("resize_420_176x144");
	assert_eq!(frames.iter().filter(|f| f.keyframe == Keyframe::Key).count(), 1);
}

#[test]
fn resolution_changes_in_444_are_bit_exact() {
	let sizes = [(128, 96), (96, 72), (64, 48), (100, 75)];
	assert_bit_exact_at("resize_444_128x96", &sizes, PixelFormat::YUV444, 8);
}

#[test]
fn resolution_changes_at_10bit_are_bit_exact() {
	let sizes = [(160, 96), (120, 72), (80, 48), (160, 96), (104, 60)];
	assert_bit_exact_at("resize_10bit_160x96", &sizes, PixelFormat::YUV420, 10);
}

#[test]
fn webm_fixture_matches_ffmpeg_and_needs_a_key_frame() {
	let mut demuxer = MkvDemuxer::new(memory(fixture("mkv/vp9_opus_vtt.webm"))).unwrap();
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let packets: Vec<_> = crate::common::read_all(&mut demuxer)
		.into_iter()
		.filter(|p| p.stream_id == stream.id)
		.collect();
	// Starting mid-stream (no key frame yet) is an error, not garbage.
	let mut dec = Vp9DecoderState::new();
	assert!(dec.decode_packet(&packets[1].data).is_err());
	// From the start, every packet shows one 64x48 frame.
	let mut dec = Vp9DecoderState::new();
	let shown: usize = packets.iter().map(|p| dec.decode_packet(&p.data).unwrap().len()).sum();
	assert_eq!(shown, packets.len());
}

/// Every shown picture of a fixture, decoded by `dec`.
fn decode_with(name: &str, mut dec: Vp9DecoderState) -> Vec<Vec<u8>> {
	let mut demuxer = MkvDemuxer::new(memory(fixture(&format!("vp9/{name}.webm")))).unwrap();
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let mut out = Vec::new();
	while let Some(packet) = demuxer.read().unwrap() {
		if packet.stream_id == stream.id {
			out.extend(dec.decode_packet(&packet.data).unwrap().iter().map(|p| p.to_bytes()));
		}
	}
	// Frame threading returns pictures `threads - 1` packets late.
	out.extend(dec.drain().iter().map(|p| p.to_bytes()));
	out
}

#[test]
fn tile_and_row_threading_are_bit_exact() {
	for name in [
		"tiles_512x128",
		"altref_176x144",
		"frame_parallel_128x72",
		"lossless_64x48",
		"odd_444_99x61",
		"p1_422_96x64",
		"rt_aq_errres_160x96",
		"p2_420_10bit_176x144",
		"p3_422_12bit_96x64",
		"tiles_10bit_512x128",
		"resize_420_176x144",
		"resize_10bit_160x96",
	] {
		let serial = decode_with(name, Vp9DecoderState::new());
		assert_eq!(serial.len(), reference(name).len(), "{name}");
		for threads in [2, 3, 8] {
			for pipeline in [false, true] {
				let dec = Vp9DecoderState::with_threads(threads).with_row_pipeline(pipeline);
				assert_eq!(dec.threads(), threads);
				let threaded = decode_with(name, dec);
				assert!(threaded == serial, "{name}: {threads} threads, row pipeline {pipeline}");
			}
		}
	}
}

#[test]
fn tile_threading_fails_like_single_threaded_decoding_on_damage() {
	let mut demuxer = MkvDemuxer::new(memory(fixture("vp9/tiles_512x128.webm"))).unwrap();
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let packets: Vec<_> = crate::common::read_all(&mut demuxer)
		.into_iter()
		.filter(|p| p.stream_id == stream.id)
		.collect();
	for cut in [3, 2] {
		let mut serial = Vp9DecoderState::new();
		let mut threaded = Vp9DecoderState::with_threads(4).with_row_pipeline(true);
		for (i, p) in packets.iter().enumerate() {
			let data = if i % 2 == 1 { &p.data[..p.data.len() * (cut - 1) / cut] } else { &p.data[..] };
			let a = serial.decode_packet(data);
			let b = threaded.decode_packet(data);
			assert_eq!(a.is_ok(), b.is_ok(), "packet {i}");
			if let (Ok(a), Ok(b)) = (a, b) {
				let a: Vec<_> = a.iter().map(|p| p.to_bytes()).collect();
				let b: Vec<_> = b.iter().map(|p| p.to_bytes()).collect();
				assert!(a == b, "packet {i}");
			}
		}
	}
}

/// Frame threading (one tile column, no row pipeline): every damaged
/// packet fails in the same call as without threads, and the pictures,
/// delayed but in order, are the same.
#[test]
fn frame_threading_fails_like_single_threaded_decoding_on_damage() {
	for name in ["altref_176x144", "p2_420_10bit_176x144", "resize_420_176x144"] {
		let mut demuxer = MkvDemuxer::new(memory(fixture(&format!("vp9/{name}.webm")))).unwrap();
		let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
		let packets: Vec<_> = crate::common::read_all(&mut demuxer)
			.into_iter()
			.filter(|p| p.stream_id == stream.id)
			.collect();
		for threads in [2, 3, 8] {
			for cut in [3, 2] {
				let mut serial = Vp9DecoderState::new();
				let mut threaded = Vp9DecoderState::with_threads(threads);
				let (mut a_out, mut b_out) = (Vec::new(), Vec::new());
				for (i, p) in packets.iter().enumerate() {
					let data =
						if i % 5 == 3 { &p.data[..p.data.len() * (cut - 1) / cut] } else { &p.data[..] };
					let a = serial.decode_packet(data);
					let b = threaded.decode_packet(data);
					assert_eq!(a.is_ok(), b.is_ok(), "{name} packet {i}, {threads} threads");
					a_out.extend(a.unwrap_or_default().iter().map(|p| p.to_bytes()));
					b_out.extend(b.unwrap_or_default().iter().map(|p| p.to_bytes()));
				}
				b_out.extend(threaded.drain().iter().map(|p| p.to_bytes()));
				assert!(a_out == b_out, "{name}: {threads} threads, cut {cut}");
			}
		}
	}
}

/// Shown frames are views into the decoder's reference pictures (no copy)
/// and the planes are recycled once no slot or frame holds them.
#[test]
fn output_frames_share_and_recycle_decoder_buffers() {
	let mut demuxer = MkvDemuxer::new(memory(fixture("vp9/altref_176x144.webm"))).unwrap();
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let mut packets = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		if p.stream_id == stream.id {
			packets.push(p);
		}
	}
	let want: Vec<(usize, u32)> = reference("altref_176x144");
	let mut dec = Vp9DecoderState::new();
	let mut shown = 0;
	for p in &packets {
		for pic in dec.decode_packet(&p.data).unwrap() {
			let pixel = rmp::core::Pixel { depth: 8, format: PixelFormat::YUV420 };
			let frame = pic.to_frame(pixel, None);
			let data = frame.data();
			assert_eq!((data.len(), adler32(&data)), want[shown], "frame {shown}");
			// Superblock-aligned stride, visible width.
			let y = frame.plane(0).unwrap();
			assert_eq!((y.row_bytes(), y.stride() % 64), (176, 0));
			shown += 1;
		}
	}
	assert_eq!(shown, want.len());
	let stats = dec.pool_stats();
	// 8 reference slots + the frame being decoded, 3 planes each.
	assert!(stats.allocated <= 3 * 9, "{stats:?}");
	assert!(stats.reused > 0, "{stats:?}");
}

mod error_policy {
	use super::*;
	use rmp::codecs::resilience::ErrorPolicy;
	use rmp::codecs::vp9::{Vp9Decoder, header};
	use rmp::core::{Decoder, Packet};

	fn packets(name: &str) -> (rmp::core::Stream, Vec<Packet>) {
		let mut demuxer = MkvDemuxer::new(memory(fixture(&format!("vp9/{name}.webm")))).unwrap();
		let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
		let packets = crate::common::read_all(&mut demuxer)
			.into_iter()
			.filter(|p| p.stream_id == stream.id)
			.collect();
		(stream, packets)
	}

	/// The pictures each packet yields, then those of the final flush (with
	/// frame threading, pictures come out a fixed number of packets late).
	fn run(
		policy: ErrorPolicy,
		stream: &rmp::core::Stream,
		packets: &[Packet],
	) -> rmp::Result<Vec<Vec<VideoFrame>>> {
		let decoder = Vp9Decoder::with_error_policy(policy);
		let mut state = decoder.create_state(&stream.parameters);
		let mut out = Vec::new();
		for p in packets {
			let frames = decoder.decode(&mut state, p.clone())?.value;
			out.push(
				frames
					.into_iter()
					.map(|f| match f {
						Frame::Video(v) => v,
						_ => panic!("video expected"),
					})
					.collect(),
			);
		}
		let flushed = decoder.flush(&mut state)?.value;
		out.push(
			flushed
				.into_iter()
				.map(|f| match f {
					Frame::Video(v) => v,
					_ => panic!("video expected"),
				})
				.collect(),
		);
		Ok(out)
	}

	#[test]
	fn key_frames_are_found_from_the_first_bytes() {
		let (_, packets) = packets("altref_176x144");
		assert!(header::is_key_frame(&packets[0].data));
		assert!(packets[1..].iter().all(|p| !header::is_key_frame(&p.data)));
		assert!(!header::is_key_frame(&packets[0].data[..3]));
	}

	#[test]
	fn a_bad_packet_is_concealed_until_the_next_key_frame() {
		for name in ["altref_176x144", "tiles_512x128", "p2_420_12bit_99x61"] {
			let (stream, packets) = packets(name);
			let n = packets.len();
			let clean = run(ErrorPolicy::Conceal, &stream, &packets).unwrap();
			assert!(clean.iter().flatten().all(|f| !f.corrupt));
			// The stream twice: the second copy starts with a key frame.
			let bad = 3;
			let mut damaged: Vec<Packet> = packets.iter().chain(&packets).cloned().collect();
			damaged[bad].data.truncate(3);
			let out: Vec<VideoFrame> =
				run(ErrorPolicy::Conceal, &stream, &damaged).unwrap().into_iter().flatten().collect();
			// The packets before the bad one, by timestamp (output can lag the
			// packets that produced it).
			let clean: Vec<VideoFrame> = clean.into_iter().flatten().collect();
			let cut = damaged[bad].pts.unwrap();
			let before = clean.iter().take_while(|f| f.pts.unwrap() < cut).count();
			let last_good = clean[before - 1].data();
			assert_eq!(out.len(), before + (n - bad) + clean.len(), "{name}");
			for (i, f) in out.iter().enumerate() {
				if i < before || i >= before + n - bad {
					let want = &clean[if i < before { i } else { i - before - (n - bad) }];
					assert!(!f.corrupt, "{name} frame {i}");
					assert!(f.data() == want.data(), "{name} frame {i}");
				} else {
					// One repeat of the last good picture per lost packet.
					assert!(f.corrupt && f.keyframe == Keyframe::NonKey, "{name} frame {i}");
					assert_eq!(f.pts, damaged[bad + i - before].pts);
					assert!(f.data() == last_good, "{name} frame {i}: last good picture");
				}
			}
			// Strict stops at the bad packet.
			assert!(run(ErrorPolicy::Strict, &stream, &damaged).is_err());
		}
	}

	#[test]
	fn a_stream_starting_mid_gop_waits_for_a_key_frame() {
		let (stream, packets) = packets("altref_176x144");
		let mut late: Vec<Packet> = packets[2..].to_vec();
		late.extend(packets.iter().cloned());
		let out = run(ErrorPolicy::Conceal, &stream, &late).unwrap();
		// Nothing decoded yet means nothing to repeat.
		assert!(out[..packets.len() - 2].iter().all(Vec::is_empty));
		let clean = run(ErrorPolicy::Conceal, &stream, &packets).unwrap();
		assert_eq!(out[packets.len() - 2..].iter().flatten().count(), clean.iter().flatten().count());
	}
}
