//! MPEG program stream (DVD VOB, MPEG-1 system stream) and raw MPEG video
//! demuxer tests. References are `ffprobe -show_entries
//! packet=stream_index,pts,flags,size` dumps and FFmpeg `framecrc` decodes
//! of the same files (`tools/make_fixtures.sh`, MPEG-PS section).

use crate::common::{fixture, memory, read_all};
use rmp::container::detect;
use rmp::container::mpegps::{MpegVideoDemuxer, PsDemuxer};
use rmp::core::{Demuxer, Frame, Packet, Resolver, StreamKind};

/// `(pts, keyframe, size)` per packet of ffprobe stream `index`.
fn reference(path: &str, index: usize) -> Vec<(Option<u64>, bool, usize)> {
	String::from_utf8(fixture(path))
		.unwrap()
		.lines()
		.filter_map(|l| {
			let f: Vec<&str> = l.split(',').collect();
			(f[0].parse::<usize>().ok()? == index)
				.then(|| (f[1].parse().ok(), f[3].starts_with('K'), f[2].parse().unwrap()))
		})
		.collect()
}

fn of_stream(packets: &[Packet], id: usize) -> Vec<(Option<u64>, bool, usize)> {
	packets
		.iter()
		.filter(|p| p.stream_id.0 == id)
		.map(|p| (p.pts.map(|t| t.ticks()), p.keyframe, p.data.len()))
		.collect()
}

fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

/// Decodes the video of `packets` and checks every frame against FFmpeg.
fn assert_video_matches(demuxer: &dyn Demuxer, packets: &[Packet], framecrc: &str) {
	let stream = demuxer.streams().by_kind(StreamKind::Video)[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut frames = Vec::new();
	for p in packets.iter().filter(|p| p.stream_id == stream.id).cloned() {
		frames.extend(decoder.decode(&mut state, p).unwrap().value);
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
	assert_eq!(frames.len(), want.len());
	for (frame, crc) in frames.iter().zip(want) {
		let Frame::Video(v) = frame else { panic!() };
		assert_eq!(adler32(&v.data()), crc);
	}
}

#[test]
fn dvd_vob_with_ac3_matches_ffprobe() {
	let mut demuxer = PsDemuxer::new(memory(fixture("mpegps/dvd_ac3.vob"))).unwrap();
	let codecs: Vec<String> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.clone()).collect();
	assert_eq!(codecs, ["mpeg2video", "ac3"]);
	let video = demuxer.streams().by_kind(StreamKind::Video)[0];
	assert_eq!((video.parameters.width, video.parameters.height), (Some(176), Some(144)));
	let packets = read_all(&mut demuxer);
	// ffprobe stream 0 is the DVD navigation data RMP skips.
	assert_eq!(of_stream(&packets, 0), reference("mpegps/dvd_ac3.packets.csv", 1));
	assert_eq!(of_stream(&packets, 1), reference("mpegps/dvd_ac3.packets.csv", 2));
	assert!(
		(demuxer.duration().as_seconds() - 0.72).abs() < 0.1,
		"{}",
		demuxer.duration().as_seconds()
	);
	assert_video_matches(&demuxer, &packets, "mpegps/dvd_ac3.framecrc");
}

#[test]
fn dvd_lpcm_audio_matches_ffmpeg() {
	let mut demuxer = PsDemuxer::new(memory(fixture("mpegps/dvd_lpcm.vob"))).unwrap();
	let audio = demuxer.streams().by_kind(StreamKind::Audio)[0].clone();
	assert_eq!(audio.parameters.codec.id, "pcm_s16be");
	assert_eq!((audio.parameters.sample_rate, audio.parameters.channels), (Some(48_000), Some(2)));
	let packets = read_all(&mut demuxer);
	let decoder = Resolver::new().decoder_for(&audio).unwrap();
	let mut state = decoder.create_state(&audio.parameters);
	let mut pcm = Vec::new();
	for p in packets.into_iter().filter(|p| p.stream_id == audio.id) {
		for f in decoder.decode(&mut state, p).unwrap().value {
			let Frame::Audio(a) = f else { panic!() };
			pcm.extend_from_slice(&a.data);
		}
	}
	assert_eq!(pcm, fixture("mpegps/dvd_lpcm.ffmpeg.s16le"));
}

#[test]
fn mpeg1_system_stream_matches_ffprobe() {
	let mut demuxer = PsDemuxer::new(memory(fixture("mpegps/mpeg1_system.mpg"))).unwrap();
	let codecs: Vec<String> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.clone()).collect();
	assert_eq!(codecs, ["mpeg1video", "mp2"]);
	let packets = read_all(&mut demuxer);
	assert_eq!(of_stream(&packets, 0), reference("mpegps/mpeg1_system.packets.csv", 0));
	assert_eq!(of_stream(&packets, 1), reference("mpegps/mpeg1_system.packets.csv", 1));
	assert_video_matches(&demuxer, &packets, "mpegps/mpeg1_system.framecrc");
}

#[test]
fn raw_elementary_stream_gets_display_timestamps() {
	let mut demuxer = MpegVideoDemuxer::new(memory(fixture("mpegps/raw.m2v"))).unwrap();
	assert_eq!(demuxer.streams().streams[0].parameters.codec.id, "mpeg2video");
	let packets = read_all(&mut demuxer);
	let sizes: Vec<(bool, usize)> = packets.iter().map(|p| (p.keyframe, p.data.len())).collect();
	let want: Vec<(bool, usize)> =
		reference("mpegps/raw.packets.csv", 0).into_iter().map(|(_, k, s)| (k, s)).collect();
	assert_eq!(sizes, want);
	// Display order I0 B1 B2 P3 … is decode order I0 P3 B1 B2 ….
	let pts: Vec<u64> = packets.iter().map(|p| p.pts.unwrap().ticks()).collect();
	assert_eq!(&pts[..4], &[0, 3, 1, 2]);
	assert_video_matches(&demuxer, &packets, "mpegps/raw.framecrc");
}

#[test]
fn detection_picks_program_streams_and_raw_video() {
	for (path, codec) in [
		("mpegps/dvd_ac3.vob", "mpeg2video"),
		("mpegps/raw.m2v", "mpeg2video"),
		("mpegps/mpeg1_system.mpg", "mpeg1video"),
	] {
		let data = fixture(path);
		let demuxer = detect(&data[..4096.min(data.len())], memory(data.clone())).unwrap();
		assert_eq!(demuxer.streams().streams[0].parameters.codec.id, codec, "{path}");
	}
}

#[test]
fn seeking_lands_on_a_gop_start() {
	let mut demuxer = PsDemuxer::new(memory(fixture("mpegps/dvd_ac3.vob"))).unwrap();
	let all = read_all(&mut demuxer);
	let start = all.iter().find_map(|p| p.pts).unwrap().as_seconds();
	demuxer.seek(start + 0.5).unwrap();
	let first_video =
		std::iter::from_fn(|| demuxer.read().unwrap()).find(|p| p.stream_id.0 == 0).unwrap();
	assert!(first_video.keyframe);
	assert!(first_video.pts.unwrap().as_seconds() <= start + 0.5);
}
