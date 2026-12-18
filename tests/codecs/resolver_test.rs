//! `Resolver::decoder_for`: known codecs and raw video resolve; anything else
//! is an `Unsupported` error instead of a silent raw pass-through.

use rmp::Message;
use rmp::core::{CodecId, Resolver, Stream, StreamId};

fn audio(codec: &str) -> Stream {
	Stream::audio(StreamId(0), 48_000, 2, CodecId::new(codec))
}

fn video(codec: &str) -> Stream {
	Stream::video(StreamId(0), 64, 48, "yuv420p", CodecId::new(codec))
}

#[test]
fn unknown_audio_codec_is_unsupported() {
	let err = Resolver::new().decoder_for(&audio("cook")).err().expect("cook has no decoder");
	match err {
		Message::Unsupported(msg) => assert!(msg.contains("'cook'"), "{msg}"),
		other => panic!("expected Unsupported, got {other:?}"),
	}
}

#[test]
fn unknown_video_codec_is_unsupported() {
	let err = Resolver::new().decoder_for(&video("prores")).err().expect("prores has no decoder");
	assert!(matches!(err, Message::Unsupported(_)), "{err:?}");
	assert_eq!(err.to_string(), "no decoder for codec 'prores'");
}

#[test]
fn raw_video_still_passes_through() {
	let resolver = Resolver::new();
	for codec in ["rawvideo", "yuv420p"] {
		assert!(resolver.has_decoder(codec), "{codec}");
		assert!(resolver.decoder_for(&video(codec)).is_ok(), "{codec}");
	}
}

#[test]
fn decoder_for_agrees_with_has_decoder() {
	let resolver = Resolver::new();
	let audio_ids = [
		"pcm_s16le",
		"mp3",
		"aac",
		"ac3",
		"eac3",
		"flac",
		"alac",
		"opus",
		"vorbis",
		"dts",
		"mp2",
		"mp1",
	];
	let video_ids = [
		"h264",
		"hevc",
		"vp8",
		"vp9",
		"rawvideo",
		"yuv420p",
		"prores",
		"mpeg2video",
		"mpeg1video",
		"mjpeg",
		"png",
	];
	for id in audio_ids {
		assert_eq!(resolver.decoder_for(&audio(id)).is_ok(), resolver.has_decoder(id), "{id}");
	}
	for id in video_ids {
		assert_eq!(resolver.decoder_for(&video(id)).is_ok(), resolver.has_decoder(id), "{id}");
	}
}
