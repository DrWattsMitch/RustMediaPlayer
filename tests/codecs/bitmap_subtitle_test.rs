//! PGS and DVB bitmap subtitles. The PGS file comes from
//! `tools/gen_pgs_sup.py` (two display sets with several objects and
//! translucent palette entries, then a clear); the DVB stream is FFmpeg's
//! `dvbsub` encode of it in MPEG-TS. Each decoded page, composited on a
//! black 720×576 canvas, must equal FFmpeg's own render of the stream
//! (`overlay_reference.txt`) byte for byte.

use crate::common::{fixture, memory};
use rmp::container::mpegts::TsDemuxer;
use rmp::container::sup::SupDemuxer;
use rmp::core::{Demuxer, Frame, Resolver, StreamKind, SubtitleFormat, SubtitleFrame};

fn adler32(data: &[u8]) -> u32 {
	let (mut a, mut b) = (0u32, 0u32);
	for &byte in data {
		a = (a + u32::from(byte)) % 65521;
		b = (b + a) % 65521;
	}
	(b << 16) | a
}

fn reference(name: &str) -> Vec<u32> {
	String::from_utf8(fixture("subtitles/overlay_reference.txt"))
		.unwrap()
		.lines()
		.filter(|l| l.starts_with(name))
		.map(|l| {
			u32::from_str_radix(l.rsplit(' ').next().unwrap().trim_start_matches("0x"), 16).unwrap()
		})
		.collect()
}

/// FFmpeg's `overlay=format=rgb` on black: `(c * a + 127) / 255`.
fn composite(frame: &SubtitleFrame) -> Vec<u8> {
	let (w, h) = frame.canvas.map(|(w, h)| (w as usize, h as usize)).unwrap();
	let mut img = vec![0u8; w * h * 3];
	for b in &frame.bitmaps {
		let rgba = b.to_rgba();
		for y in 0..b.height as usize {
			for x in 0..b.width as usize {
				let (dx, dy) = (b.x as usize + x, b.y as usize + y);
				if dx < w && dy < h {
					let p = &rgba[(y * b.width as usize + x) * 4..][..4];
					for c in 0..3 {
						img[(dy * w + dx) * 3 + c] = ((u32::from(p[c]) * u32::from(p[3]) + 127) / 255) as u8;
					}
				}
			}
		}
	}
	img
}

fn decode(demuxer: &mut dyn Demuxer) -> Vec<SubtitleFrame> {
	let stream = demuxer.streams().by_kind(StreamKind::Subtitle)[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut out = Vec::new();
	while let Some(packet) = demuxer.read().unwrap() {
		if packet.stream_id == stream.id {
			for f in decoder.decode(&mut state, packet).unwrap().value {
				let Frame::Subtitle(f) = f else { panic!("subtitle expected") };
				assert_eq!(f.format, SubtitleFormat::Bitmap);
				out.push(f);
			}
		}
	}
	out
}

#[test]
fn pgs_sup_matches_ffmpeg() {
	let mut demuxer = SupDemuxer::new(memory(fixture("subtitles/pgs_720x576.sup"))).unwrap();
	assert_eq!(demuxer.streams().streams[0].parameters.codec.id, "hdmv_pgs_subtitle");
	let frames = decode(&mut demuxer);
	let counts: Vec<usize> = frames.iter().map(|f| f.bitmaps.len()).collect();
	assert_eq!(counts, [2, 1, 0]);
	let starts: Vec<f64> = frames.iter().map(|f| f.start_seconds()).collect();
	assert_eq!(starts, [1.0, 2.5, 3.75]);
	let want = reference("test.sup");
	assert_eq!(adler32(&composite(&frames[0])), want[0]);
	assert_eq!(adler32(&composite(&frames[1])), want[1]);
	assert!(frames[2].bitmaps.is_empty(), "the last set clears the screen");
}

#[test]
fn dvb_subtitles_in_ts_match_ffmpeg() {
	let mut demuxer = TsDemuxer::new(memory(fixture("mpegts/dvb_subtitles.ts"))).unwrap();
	assert_eq!(
		demuxer.streams().by_kind(StreamKind::Subtitle)[0].parameters.codec.id,
		"dvb_subtitle"
	);
	let frames = decode(&mut demuxer);
	let shown: Vec<&SubtitleFrame> = frames.iter().filter(|f| !f.bitmaps.is_empty()).collect();
	assert_eq!(shown.len(), 2);
	assert!(shown.iter().all(|f| f.canvas == Some((720, 576)) && f.duration.is_some()));
	// FFmpeg's encoder transcoded the PGS bitmaps losslessly: the first
	// page equals the PGS one, the second FFmpeg's render of this stream.
	let pgs = reference("test.sup");
	assert_eq!(adler32(&composite(shown[0])), pgs[0]);
	assert_eq!(adler32(&composite(shown[1])), reference("dvb.ts")[0]);
}

#[test]
fn pgs_in_matroska_matches_the_sup() {
	use rmp::container::mkv::demuxer::MkvDemuxer;
	let mut demuxer = MkvDemuxer::new(memory(fixture("subtitles/pgs.mks"))).unwrap();
	let frames = decode(&mut demuxer);
	let want = reference("test.sup");
	let shown: Vec<u32> =
		frames.iter().filter(|f| !f.bitmaps.is_empty()).map(|f| adler32(&composite(f))).collect();
	assert_eq!(shown, want);
}
