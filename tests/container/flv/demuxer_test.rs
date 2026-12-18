//! FLV demuxer tests, against ffprobe packet dumps and FFmpeg `framecrc`
//! decodes of the same files (`tools/make_fixtures.sh`).

use crate::avi_demuxer_test::{assert_packets_match, assert_video_matches};
use crate::common::{Rng, fixture, memory, read_all};
use rmp::container::detect;
use rmp::container::flv::FlvDemuxer;
use rmp::core::{Demuxer, StreamKind};

fn open(path: &str) -> FlvDemuxer {
	FlvDemuxer::new(memory(fixture(path))).unwrap()
}

#[test]
fn h264_with_aac() {
	let mut demuxer = open("flv/h264_aac.flv");
	let codecs: Vec<&str> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.as_str()).collect();
	assert_eq!(codecs, ["h264", "aac"]);
	let video = demuxer.streams().by_kind(StreamKind::Video)[0];
	assert_eq!((video.parameters.width, video.parameters.height), (Some(176), Some(144)));
	assert_eq!(video.parameters.extradata[0], 1, "avcC");
	let audio = demuxer.streams().by_kind(StreamKind::Audio)[0];
	assert_eq!((audio.parameters.sample_rate, audio.parameters.channels), (Some(44100), Some(1)));
	assert!(!audio.parameters.extradata.is_empty(), "AudioSpecificConfig");
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "flv/h264_aac.packets.csv", 0);
	assert_packets_match(&packets, 1, "flv/h264_aac.packets.csv", 1);
	assert!(
		(demuxer.duration().as_seconds() - 0.8).abs() < 0.1,
		"{}",
		demuxer.duration().as_seconds()
	);
	assert_video_matches(&demuxer, &packets, "flv/h264_aac.framecrc");
}

#[test]
fn enhanced_flv_hevc_with_mp3() {
	let mut demuxer = open("flv/hevc_mp3.flv");
	let codecs: Vec<&str> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.as_str()).collect();
	assert_eq!(codecs, ["hevc", "mp3"]);
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "flv/hevc_mp3.packets.csv", 0);
	assert_packets_match(&packets, 1, "flv/hevc_mp3.packets.csv", 1);
	assert_video_matches(&demuxer, &packets, "flv/hevc_mp3.framecrc");
}

#[test]
fn sorenson_h263_with_pcm() {
	let mut demuxer = open("flv/flv1_pcm.flv");
	let codecs: Vec<&str> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.as_str()).collect();
	assert_eq!(codecs, ["flv1", "pcm_u8"]);
	let audio = demuxer.streams().by_kind(StreamKind::Audio)[0];
	assert_eq!((audio.parameters.sample_rate, audio.parameters.channels), (Some(11025), Some(1)));
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "flv/flv1_pcm.packets.csv", 0);
	assert_packets_match(&packets, 1, "flv/flv1_pcm.packets.csv", 1);
}

#[test]
fn seeking_uses_the_keyframe_index() {
	for path in ["flv/h264_aac.flv", "flv/hevc_mp3.flv"] {
		let mut demuxer = open(path);
		let all = read_all(&mut demuxer);
		let keys: Vec<f64> = all
			.iter()
			.filter(|p| p.stream_id.0 == 0 && p.keyframe)
			.map(|p| p.dts.unwrap().as_seconds())
			.collect();
		assert!(keys.len() >= 2, "{path}: {keys:?}");
		demuxer.seek(keys[1] + 0.05).unwrap();
		let video =
			std::iter::from_fn(|| demuxer.read().unwrap()).find(|p| p.stream_id.0 == 0).unwrap();
		assert!(video.keyframe, "{path}");
		assert!((video.dts.unwrap().as_seconds() - keys[1]).abs() < 1e-9, "{path}");
		demuxer.seek(0.0).unwrap();
		assert_eq!(read_all(&mut demuxer).len(), all.len(), "{path}");
	}
}

#[test]
fn corrupt_and_truncated_files_do_not_panic() {
	let data = fixture("flv/h264_aac.flv");
	let mut rng = Rng::new(7);
	for round in 0..200 {
		let mut bad = data.clone();
		if round % 4 == 0 {
			bad.truncate(13 + rng.below(bad.len() - 13));
		}
		for _ in 0..1 + rng.below(16) {
			let at = 13 + rng.below(bad.len().saturating_sub(13).max(1));
			if at < bad.len() {
				bad[at] = rng.next() as u8;
			}
		}
		if let Ok(mut demuxer) = FlvDemuxer::new(memory(bad)) {
			while let Ok(Some(_)) = demuxer.read() {}
			let _ = demuxer.seek(0.3);
			while let Ok(Some(_)) = demuxer.read() {}
		}
	}
}

#[test]
fn detection_picks_flv() {
	let data = fixture("flv/h264_aac.flv");
	let demuxer = detect(&data[..64], memory(data.clone())).unwrap();
	assert_eq!(demuxer.streams().streams[0].parameters.codec.id, "h264");
}
