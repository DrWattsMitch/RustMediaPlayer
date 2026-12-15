//! HDR static metadata (mastering display colour volume, content light
//! level) from the bitstream and the container to decoded frames.
//!
//! The fixtures (`tests/fixtures/hdr`, see `tools/make_fixtures.sh`) were
//! made with FFmpeg 6.1. Every frame's metadata matches
//! `ffprobe -show_frames` side data except H.264, where RMP keeps the SEI
//! for the whole coded video sequence (H.264 D.2.29) and FFmpeg attaches
//! it only to the access unit that carries it.

use crate::common::{fixture, memory};
use rmp::container::mkv::demuxer::MkvDemuxer;
use rmp::container::mkv::muxer::MkvMuxer;
use rmp::container::mp4::demuxer::Mp4Demuxer;
use rmp::container::mp4::muxer::Mp4Muxer;
use rmp::core::{
	ContentLight, Demuxer, DisplayPrimaries, Frame, HdrMetadata, Keyframe, LuminanceRange,
	MasteringDisplay, Muxer, Parameters, Ratio, Resolver, StreamKind, VideoFrame,
};
use rmp::io::MemoryIo;

fn decode_with(demuxer: &mut dyn Demuxer, edit: impl FnOnce(&mut Parameters)) -> Vec<VideoFrame> {
	let mut stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	edit(&mut stream.parameters);
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut frames = Vec::new();
	let mut push = |out: Vec<Frame>| {
		frames.extend(out.into_iter().filter_map(|f| match f {
			Frame::Video(v) => Some(v),
			_ => None,
		}))
	};
	while let Some(packet) = demuxer.read().unwrap() {
		if packet.stream_id == stream.id {
			push(decoder.decode(&mut state, packet).unwrap().value);
		}
	}
	push(decoder.flush(&mut state).unwrap().value);
	frames
}

fn mp4(name: &str) -> Mp4Demuxer {
	Mp4Demuxer::new(memory(fixture(&format!("hdr/{name}")))).unwrap()
}

/// `master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)
/// L(10000000,50)`, `max-cll=1000,400`, as the SEI codes it.
fn p3_sei() -> HdrMetadata {
	let q = |v| Ratio::new(v, 50_000);
	HdrMetadata {
		mastering_display: Some(MasteringDisplay {
			primaries: Some(DisplayPrimaries {
				rgb: [[q(34000), q(16000)], [q(13250), q(34500)], [q(7500), q(3000)]],
				white_point: [q(15635), q(16450)],
			}),
			luminance: Some(LuminanceRange {
				min: Ratio::new(50, 10_000),
				max: Ratio::new(10_000_000, 10_000),
			}),
		}),
		content_light: Some(ContentLight { max_cll: 1000, max_fall: 400 }),
	}
}

/// The same display as AV1 metadata OBUs code it (0.16, 24.8, 18.14).
fn p3_av1() -> HdrMetadata {
	let q = |v| Ratio::new(v, 1 << 16);
	HdrMetadata {
		mastering_display: Some(MasteringDisplay {
			primaries: Some(DisplayPrimaries {
				rgb: [[q(44564), q(20972)], [q(17367), q(45220)], [q(9830), q(3932)]],
				white_point: [q(20493), q(21561)],
			}),
			luminance: Some(LuminanceRange {
				min: Ratio::new(82, 1 << 14),
				max: Ratio::new(256_000, 1 << 8),
			}),
		}),
		content_light: Some(ContentLight { max_cll: 1000, max_fall: 400 }),
	}
}

/// Equal once both are rescaled to the 1/50000, 1/10000 units of the SEI
/// (Matroska stores floats, which FFmpeg and RMP turn into different but
/// equal fractions).
fn same_values(a: &HdrMetadata, b: &HdrMetadata) -> bool {
	let st = |h: &HdrMetadata| h.mastering_display.map(|m| m.to_st2086());
	a.content_light == b.content_light && st(a) == st(b)
}

#[test]
fn hevc_sei_reaches_every_frame() {
	let frames = decode_with(&mut mp4("hevc_hdr10.mp4"), |_| {});
	assert_eq!(frames.len(), 6);
	for f in &frames {
		assert_eq!(f.hdr, p3_sei());
	}
}

#[test]
fn h264_sei_lasts_for_the_sequence() {
	// SEI on each IDR (frames 0 and 3); the frames between inherit it.
	let frames = decode_with(&mut mp4("h264_hdr10.mp4"), |_| {});
	assert_eq!(frames.len(), 6);
	assert_eq!(frames[3].keyframe, Keyframe::Key);
	for f in &frames {
		assert_eq!(f.hdr, p3_sei());
	}
}

#[cfg(feature = "av1")]
#[test]
fn av1_metadata_obus_keep_their_fixed_point() {
	let frames = decode_with(&mut mp4("av1_hdr10.mp4"), |_| {});
	assert_eq!(frames.len(), 6);
	for f in &frames {
		assert_eq!(f.hdr, p3_av1());
	}
	// Same display as the x265 one, to the SEI's precision.
	assert!(same_values(&frames[0].hdr, &p3_sei()));
}

#[test]
fn bitstream_wins_over_the_container_field_by_field() {
	// The stream codes only content_light_level_info.
	let container = HdrMetadata {
		mastering_display: p3_sei().mastering_display,
		content_light: Some(ContentLight { max_cll: 4000, max_fall: 1000 }),
	};
	let frames = decode_with(&mut mp4("hevc_cll_only.mp4"), |p| p.hdr = container);
	assert_eq!(frames.len(), 4);
	for f in &frames {
		assert_eq!(f.hdr.content_light, Some(ContentLight { max_cll: 1000, max_fall: 400 }));
		assert_eq!(f.hdr.mastering_display, container.mastering_display);
	}
	// Without container metadata, only what the bitstream has.
	let frames = decode_with(&mut mp4("hevc_cll_only.mp4"), |_| {});
	assert!(frames.iter().all(|f| f.hdr.mastering_display.is_none()));
}

#[test]
fn ffmpeg_written_container_metadata_is_read() {
	// FFmpeg's `mdcv` / `clli` boxes and Matroska `MasteringMetadata`, on a
	// VP9 stream with no metadata of its own: every frame gets the stream's.
	let mut demuxer = mp4("vp9_ffmpeg_mdcv.mp4");
	let stream_hdr = demuxer.streams().by_kind(StreamKind::Video)[0].parameters.hdr;
	assert_eq!(stream_hdr, p3_sei());
	let frames = decode_with(&mut demuxer, |_| {});
	assert_eq!(frames.len(), 4);
	assert!(frames.iter().all(|f| f.hdr == p3_sei()));

	let mut demuxer = MkvDemuxer::new(memory(fixture("hdr/vp9_ffmpeg_mastering.mkv"))).unwrap();
	let stream_hdr = demuxer.streams().by_kind(StreamKind::Video)[0].parameters.hdr;
	assert!(same_values(&stream_hdr, &p3_sei()), "{stream_hdr:?}");
	let frames = decode_with(&mut demuxer, |_| {});
	assert!(frames.iter().all(|f| f.hdr == stream_hdr));
}

#[test]
fn muxers_write_what_demuxers_read() {
	let tagged = HdrMetadata {
		mastering_display: Some(MasteringDisplay::from_f64(
			Some(([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]], [0.3127, 0.3290])),
			Some((0.0001, 4000.0)),
		)),
		content_light: Some(ContentLight { max_cll: 3000, max_fall: 500 }),
	};
	let mut source = mp4("hevc_hdr10.mp4");
	let mut stream = source.streams().by_kind(StreamKind::Video)[0].clone();
	stream.parameters.hdr = tagged;
	let mut packets = Vec::new();
	while let Some(p) = source.read().unwrap() {
		packets.push(p);
	}

	let mp4_out = MemoryIo::new();
	let mut muxer = Mp4Muxer::new(Box::new(mp4_out.clone()));
	muxer.add(&stream).unwrap();
	let mkv_out = MemoryIo::new();
	let mut mkv = MkvMuxer::new(Box::new(mkv_out.clone()), false);
	mkv.add(&stream).unwrap();
	for p in &packets {
		muxer.write(p.clone()).unwrap();
		mkv.write(p.clone()).unwrap();
	}
	muxer.finish().unwrap();
	mkv.finish().unwrap();

	let back = Mp4Demuxer::new(memory(mp4_out.contents())).unwrap();
	assert_eq!(back.streams().by_kind(StreamKind::Video)[0].parameters.hdr, tagged);
	let back = MkvDemuxer::new(memory(mkv_out.contents())).unwrap();
	assert!(same_values(&back.streams().by_kind(StreamKind::Video)[0].parameters.hdr, &tagged));

	// No metadata: no Colour element, no boxes.
	let mut plain = stream.clone();
	plain.parameters.hdr = HdrMetadata::default();
	let out = MemoryIo::new();
	let mut muxer = Mp4Muxer::new(Box::new(out.clone()));
	muxer.add(&plain).unwrap();
	for p in &packets {
		muxer.write(p.clone()).unwrap();
	}
	muxer.finish().unwrap();
	let bytes = out.contents();
	assert!(!bytes.windows(4).any(|w| w == b"mdcv" || w == b"clli"));
}
