//! PGS and DVB bitmap subtitles. The PGS file comes from
//! `tools/gen_pgs_sup.py` (two display sets with several objects and
//! translucent palette entries, then a clear); the DVB stream is FFmpeg's
//! `dvbsub` encode of it in MPEG-TS. Each decoded page, composited on a
//! black 720×576 canvas, must equal FFmpeg's own render of the stream
//! (`overlay_reference.txt`) byte for byte. The VobSub pair comes from
//! `tools/gen_vobsub.py`; the VOB and Matroska files are FFmpeg's and
//! mkvmerge's (zlib-compressed) remuxes of it.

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
		.filter(|l| l.split(' ').next() == Some(name))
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
	decode_nth(demuxer, 0)
}

/// The frames of the `n`th subtitle stream.
fn decode_nth(demuxer: &mut dyn Demuxer, n: usize) -> Vec<SubtitleFrame> {
	let stream = demuxer.streams().by_kind(StreamKind::Subtitle)[n].clone();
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

/// Track 0's two subpictures and track 1's one, as FFmpeg renders them.
fn check_vobsub(demuxer: &mut dyn Demuxer, label: &str) {
	let en = decode_nth(demuxer, 0);
	let starts: Vec<f64> = en.iter().map(|f| (f.start_seconds() * 1000.0).round() / 1000.0).collect();
	// Shown 45 * 1024 / 90000 s after the packet; the last SPU only stops
	// the display, so it decodes to nothing.
	assert_eq!(starts, [1.512, 3.5], "{label}");
	assert_eq!(en[0].canvas, Some((720, 480)), "{label}");
	let end = en[0].start_seconds() + en[0].duration.unwrap().as_seconds();
	assert!((end - (1.0 + 132.0 * 1024.0 / 90000.0)).abs() < 2e-3, "{label}: ends at {end}");
	let want = reference("vobsub");
	assert_eq!(adler32(&composite(&en[0])), want[0], "{label}");
	assert_eq!(adler32(&composite(&en[1])), want[1], "{label}");
	// The decoder cropped the transparent margin of the second one.
	assert_eq!(
		(en[1].bitmaps[0].x, en[1].bitmaps[0].y, en[1].bitmaps[0].width),
		(246, 384, 234),
		"{label}"
	);
}

fn check_vobsub_fr(demuxer: &mut dyn Demuxer, label: &str) {
	let fr = decode_nth(demuxer, 1);
	assert_eq!(fr.len(), 1, "{label}");
	assert!((fr[0].start_seconds() - 4.0).abs() < 1e-6, "{label}: delay: applies");
	assert_eq!(adler32(&composite(&fr[0])), reference("vobsub_fr")[0], "{label}");
}

#[test]
fn vobsub_idx_sub_matches_ffmpeg() {
	use rmp::container::vobsub::VobSubDemuxer;
	let open = || {
		VobSubDemuxer::new(
			memory(fixture("subtitles/vobsub.idx")),
			memory(fixture("subtitles/vobsub.sub")),
		)
		.unwrap()
	};
	let mut demuxer = open();
	let streams = &demuxer.streams().streams;
	assert_eq!(streams.len(), 2);
	assert_eq!(streams[0].parameters.codec.id, "dvd_subtitle");
	assert!(
		String::from_utf8_lossy(&streams[0].parameters.extradata).contains("palette: 000000, f0f0f0")
	);
	assert_eq!(streams[1].metadata.title.as_deref(), Some("Francais"));
	check_vobsub(&mut demuxer, "idx/sub");
	check_vobsub_fr(&mut open(), "idx/sub");
}

#[test]
fn vobsub_opens_by_name() {
	let path = format!("{}/tests/fixtures/subtitles/vobsub.idx", env!("CARGO_MANIFEST_DIR"));
	let mut input = rmp::io::Input::open(&path).unwrap();
	check_vobsub(&mut input, "Input::open");
}

#[test]
fn dvd_subpictures_in_vob_match_ffmpeg() {
	use rmp::container::mpegps::demuxer::PsDemuxer;
	let open = || PsDemuxer::new(memory(fixture("subtitles/vobsub.vob"))).unwrap();
	let mut demuxer = open();
	assert_eq!(demuxer.streams().by_kind(StreamKind::Subtitle).len(), 2);
	// No palette in a bare VOB (it lives in the IFO): FFmpeg's greyscale
	// guess, so only the timing and the shape are checked here.
	let en = decode_nth(&mut demuxer, 0);
	let starts: Vec<f64> = en.iter().map(|f| (f.start_seconds() * 1000.0).round() / 1000.0).collect();
	assert_eq!(starts, [1.512, 3.5]);
	assert_eq!(en[0].bitmaps[0].width, 400);
	let fr = decode_nth(&mut open(), 1);
	assert_eq!(fr.len(), 1);
}

#[test]
fn vobsub_in_matroska_matches_ffmpeg() {
	use rmp::container::mkv::demuxer::MkvDemuxer;
	for name in ["vobsub.mks", "vobsub_zlib.mks"] {
		let open = || MkvDemuxer::new(memory(fixture(&format!("subtitles/{name}")))).unwrap();
		check_vobsub(&mut open(), name);
		check_vobsub_fr(&mut open(), name);
	}
}
