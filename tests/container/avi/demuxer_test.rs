//! AVI demuxer tests. References are `ffprobe -show_entries
//! packet=stream_index,pts_time,flags,size` dumps and FFmpeg `framecrc`
//! decodes (`-cpuflags 0 -threads 1`) of the same files
//! (`tools/make_fixtures.sh`, AVI / FLV / MPEG-4 Part 2 section).

use crate::common::{fixture, memory, read_all};
use rmp::container::avi::AviDemuxer;
use rmp::container::detect;
use rmp::core::{Demuxer, Frame, Packet, Resolver, StreamKind};

/// `(pts seconds, keyframe, size)` per packet of ffprobe stream `index`.
pub fn probe_reference(path: &str, index: usize) -> Vec<(Option<f64>, bool, usize)> {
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

/// Checks the packets of stream `id` against ffprobe stream `index`:
/// sizes and key flags exactly, timestamps to the millisecond (FFmpeg and
/// RMP may use different time bases for the same instants).
pub fn assert_packets_match(packets: &[Packet], id: usize, csv: &str, index: usize) {
	let got: Vec<&Packet> = packets.iter().filter(|p| p.stream_id.0 == id).collect();
	let want = probe_reference(csv, index);
	assert_eq!(got.len(), want.len(), "packet count of stream {id}");
	for (i, (p, (pts, key, size))) in got.iter().zip(&want).enumerate() {
		assert_eq!((p.data.len(), p.keyframe), (*size, *key), "packet {i} of stream {id}");
		if let (Some(want), Some(got)) = (pts, p.pts) {
			assert!(
				(got.as_seconds() - want).abs() < 0.0015,
				"pts of packet {i}: {} vs {want}",
				got.as_seconds()
			);
		}
	}
}

/// framecrc's adler32 (seeded with 0, not 1).
fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

/// Decodes the video of `packets` and checks every frame against FFmpeg.
pub fn assert_video_matches(demuxer: &dyn Demuxer, packets: &[Packet], framecrc: &str) {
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
	assert_eq!(frames.len(), want.len(), "frame count");
	for (i, (frame, crc)) in frames.iter().zip(want).enumerate() {
		let Frame::Video(v) = frame else { panic!() };
		assert_eq!(adler32(&v.data()), crc, "frame {i}");
	}
}

#[test]
fn xvid_with_packed_b_frames_and_mp3() {
	let mut demuxer = AviDemuxer::new(memory(fixture("avi/xvid_packed_mp3.avi"))).unwrap();
	let codecs: Vec<&str> =
		demuxer.streams().streams.iter().map(|s| s.parameters.codec.id.as_str()).collect();
	assert_eq!(codecs, ["mpeg4", "mp3"]);
	let video = demuxer.streams().by_kind(StreamKind::Video)[0];
	assert_eq!((video.parameters.width, video.parameters.height), (Some(176), Some(144)));
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "avi/xvid_packed_mp3.packets.csv", 0);
	assert_packets_match(&packets, 1, "avi/xvid_packed_mp3.packets.csv", 1);
	assert!(
		(demuxer.duration().as_seconds() - 0.8).abs() < 0.05,
		"{}",
		demuxer.duration().as_seconds()
	);
	assert_video_matches(&demuxer, &packets, "avi/xvid_packed_mp3.framecrc");
}

#[test]
fn mpeg4_qpel_with_pcm() {
	let mut demuxer = AviDemuxer::new(memory(fixture("avi/mpeg4_qpel_pcm.avi"))).unwrap();
	let audio = demuxer.streams().by_kind(StreamKind::Audio)[0];
	assert_eq!(audio.parameters.codec.id, "pcm_s16le");
	assert_eq!((audio.parameters.sample_rate, audio.parameters.channels), (Some(22050), Some(1)));
	let packets = read_all(&mut demuxer);
	assert_packets_match(&packets, 0, "avi/mpeg4_qpel_pcm.packets.csv", 0);
	assert_packets_match(&packets, 1, "avi/mpeg4_qpel_pcm.packets.csv", 1);
	assert_video_matches(&demuxer, &packets, "avi/mpeg4_qpel_pcm.framecrc");
}

fn demuxer_box(path: &str) -> Box<dyn Demuxer> {
	Box::new(AviDemuxer::new(memory(fixture(path))).unwrap())
}

#[test]
fn seeking_lands_on_a_keyframe_at_or_before_the_target() {
	let mut demuxer = demuxer_box("avi/mpeg4_qpel_pcm.avi");
	let all = read_all(&mut *demuxer);
	let keys: Vec<f64> = all
		.iter()
		.filter(|p| p.stream_id.0 == 0 && p.keyframe)
		.map(|p| p.pts.unwrap().as_seconds())
		.collect();
	assert!(keys.len() >= 2, "{keys:?}");
	demuxer.seek(keys[1] + 0.1).unwrap();
	let first = demuxer.read().unwrap().unwrap();
	let video = std::iter::once(first)
		.chain(std::iter::from_fn(|| demuxer.read().unwrap()))
		.find(|p| p.stream_id.0 == 0)
		.unwrap();
	assert!(video.keyframe);
	assert!((video.pts.unwrap().as_seconds() - keys[1]).abs() < 1e-9);
	demuxer.seek(0.0).unwrap();
	assert_eq!(read_all(&mut *demuxer).len(), all.len());
}

#[test]
fn detection_picks_avi() {
	let data = fixture("avi/xvid_packed_mp3.avi");
	let demuxer = detect(&data[..64], memory(data.clone())).unwrap();
	assert_eq!(demuxer.streams().streams[0].parameters.codec.id, "mpeg4");
}
