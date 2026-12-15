//! Filters against FFmpeg 6.1 (`libavfilter`) references in
//! `tests/fixtures/process/filters` (see `tools/make_fixtures.sh`): crop,
//! pad, yadif and fps are bit-exact, and so is overlay of an 8-bit
//! picture in FFmpeg's default 4:2:0 blending.

use crate::common::{fixture, memory};
use rmp::container::y4m::demuxer::Y4mDemuxer;
use rmp::core::Pixel;
use rmp::core::{
	AudioFrame, Channels, Demuxer, Frame, Resolver, SampleFormat, SampleLayout, VideoFrame,
};
use rmp::process::filter::ebur128::EbuR128;
use rmp::process::filter::overlay::FrameList;
use rmp::process::{AudioChain, VideoChain, VideoConverter, VideoOptions, VideoSpec};

fn frames(path: &str) -> Vec<VideoFrame> {
	let mut demuxer = Y4mDemuxer::new(memory(fixture(path))).unwrap();
	let stream = demuxer.streams().streams[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
	let mut out = Vec::new();
	while let Some(packet) = demuxer.read().unwrap() {
		for f in decoder.decode(&mut state, packet).unwrap().value {
			if let Frame::Video(v) = f {
				out.push(v);
			}
		}
	}
	out
}

fn run(chain: &mut VideoChain, input: Vec<VideoFrame>) -> Vec<u8> {
	let mut out = Vec::new();
	for f in input {
		for g in chain.push(f).unwrap() {
			out.extend_from_slice(&g.data());
		}
	}
	for g in chain.flush().unwrap() {
		out.extend_from_slice(&g.data());
	}
	out
}

fn check(source: &str, filters: &str, reference: &str) {
	let mut chain = VideoChain::parse(filters).unwrap();
	let got = run(&mut chain, frames(&format!("process/filters/{source}")));
	let want = fixture(&format!("process/filters/{reference}"));
	assert_eq!(got.len(), want.len(), "{filters}: size");
	let diffs = got.iter().zip(&want).filter(|(a, b)| a != b).count();
	assert_eq!(diffs, 0, "{filters}: {diffs} bytes differ from FFmpeg");
}

#[test]
fn yadif_matches_ffmpeg_bit_for_bit() {
	check("woven_48x64.y4m", "yadif", "woven_48x64.yadif.yuv");
	check("woven_48x64.y4m", "yadif=1", "woven_48x64.yadif_field.yuv");
	check("woven_48x64.y4m", "yadif=send_frame_nospatial:bff", "woven_48x64.yadif_nospatial_bff.yuv");
	check("woven_422p10_34x36.y4m", "yadif=1:bff", "woven_422p10_34x36.yadif_field_bff.yuv");
}

#[test]
fn crop_pad_and_fps_match_ffmpeg() {
	check(
		"woven_48x64.y4m",
		"crop=iw-10:ih-6:3:3,pad=64:80:5:5:0x3366cc",
		"woven_48x64.crop_pad.yuv",
	);
	check("woven_48x64.y4m", "fps=10", "woven_48x64.fps10.yuv");
	check("woven_48x64.y4m", "yadif,crop=iw/2:ih/2,fps=fps=60", "woven_48x64.chain.yuv");
	check("woven_422p10_34x36.y4m", "pad=48:40:-1:-1:white", "woven_422p10_34x36.pad.yuv");
}

#[test]
fn overlay_matches_ffmpeg() {
	let mut chain = VideoChain::parse("overlay=W-w-4:H-h-3").unwrap();
	assert!(chain.set_source(Box::new(FrameList::new(frames("process/filters/logo_12x8.y4m")))));
	let got = run(&mut chain, frames("process/filters/woven_48x64.y4m"));
	assert_eq!(got, fixture("process/filters/woven_48x64.overlay.yuv"));
}

#[test]
fn crop_shares_the_decoded_buffers() {
	let input = frames("process/filters/woven_48x64.y4m").remove(0);
	let mut chain = VideoChain::parse("crop=16:16:8:8").unwrap();
	let out = chain.push(input.clone()).unwrap().remove(0);
	for i in 0..3 {
		assert!(out.plane(i).unwrap().buffer().ptr_eq(input.plane(i).unwrap().buffer()));
	}
}

fn stereo(seconds: f64, rate: u32, level_db: impl Fn(f64) -> f64) -> Vec<f64> {
	let n = (seconds * f64::from(rate)) as usize;
	(0..n)
		.flat_map(|i| {
			let t = i as f64 / f64::from(rate);
			let v = 10f64.powf(level_db(t) / 20.0) * (2.0 * std::f64::consts::PI * 1000.0 * t).sin();
			[v, v]
		})
		.collect()
}

/// EBU Tech 3341 test 3 (shortened): -36 / -23 / -36 dBFS tone reads
/// -23 LUFS, the quiet parts gated away.
#[test]
fn ebu_r128_gating() {
	let rate = 48_000;
	let mut m = EbuR128::new(rate, 2, false);
	m.add(&stereo(16.0, rate, |t| if (2.0..14.0).contains(&t) { -23.0 } else { -36.0 }));
	assert!((m.integrated() + 23.0).abs() < 0.1, "{}", m.integrated());
}

/// A -30 dBFS then -14 dBFS step: FFmpeg 6.1's `loudnorm=I=-18:TP=-1:LRA=9`
/// output measures -16.40 LUFS (the 3 s look-ahead can't fully catch the
/// step in so short a programme); RMP's must land with it.
#[test]
fn loudnorm_normalises_a_programme() {
	let rate = 48_000;
	let input = stereo(14.0, rate, |t| if t < 7.0 { -30.0 } else { -14.0 });
	let mut chain = AudioChain::parse("loudnorm=I=-18:TP=-1:LRA=9").unwrap();
	let mut out = Vec::new();
	for chunk in input.chunks(2 * 960) {
		let data = chunk.iter().flat_map(|v| ((v * 32767.0).round() as i16).to_le_bytes()).collect();
		let frame =
			AudioFrame::new(data, rate, Channels::Stereo, SampleFormat::S16, SampleLayout::Interleaved);
		out.extend(chain.push(frame).unwrap());
	}
	out.extend(chain.flush().unwrap());
	let samples: Vec<f64> = out
		.iter()
		.flat_map(|f| {
			assert_eq!(f.format, SampleFormat::F64);
			f.data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>()
		})
		.collect();
	assert_eq!(samples.len(), input.len());
	let mut m = EbuR128::new(rate, 2, false);
	m.add(&samples);
	assert!((m.integrated() + 16.40).abs() < 0.2, "{}", m.integrated());
	assert!(m.sample_peak() <= 10f64.powf(-1.0 / 20.0) + 1e-9);
}

/// `corrupt` flags of everything `chain` outputs for `input`.
fn corrupt_flags(chain: &mut VideoChain, input: Vec<VideoFrame>) -> Vec<bool> {
	let mut out: Vec<bool> = Vec::new();
	for f in input {
		out.extend(chain.push(f).unwrap().iter().map(|g| g.corrupt));
	}
	out.extend(chain.flush().unwrap().iter().map(|g| g.corrupt));
	out
}

fn marked(path: &str, bad: &[usize]) -> Vec<VideoFrame> {
	frames(path).into_iter().enumerate().map(|(i, f)| f.with_corrupt(bad.contains(&i))).collect()
}

#[test]
fn filters_that_build_new_frames_keep_the_corrupt_flag() {
	const MAIN: &str = "process/filters/woven_48x64.y4m";
	let n = frames(MAIN).len();
	assert!(n >= 4);
	let one_to_one: Vec<bool> = (0..n).map(|i| i == 1).collect();
	for filters in ["crop=iw-10:ih-6:3:3", "pad=64:80:5:5:0x3366cc", "crop=16:16,pad=32:32"] {
		let mut chain = VideoChain::parse(filters).unwrap();
		assert_eq!(corrupt_flags(&mut chain, marked(MAIN, &[1])), one_to_one, "{filters}");
	}

	// yadif builds picture k from k-1, k and k+1 (the ends repeat).
	let mut chain = VideoChain::parse("yadif").unwrap();
	let want: Vec<bool> = (0..n).map(|k| k.abs_diff(2) <= 1).collect();
	assert_eq!(corrupt_flags(&mut chain, marked(MAIN, &[2])), want);

	// overlay: a concealed main picture, then a concealed overlay picture.
	let logo = || frames("process/filters/logo_12x8.y4m");
	let mut chain = VideoChain::parse("overlay=W-w-4:H-h-3").unwrap();
	assert!(chain.set_source(Box::new(FrameList::new(logo()))));
	assert_eq!(corrupt_flags(&mut chain, marked(MAIN, &[1])), one_to_one);
	let mut chain = VideoChain::parse("overlay=W-w-4:H-h-3").unwrap();
	let bad_logo = logo().into_iter().map(|f| f.with_corrupt(true)).collect::<Vec<_>>();
	assert!(chain.set_source(Box::new(FrameList::new(bad_logo))));
	assert!(corrupt_flags(&mut chain, marked(MAIN, &[])).iter().all(|&c| c));

	// Scaling and pixel conversion (and the identity shortcut).
	let input = marked(MAIN, &[0, 2]);
	let spec = VideoSpec::of(&input[0]);
	for (w, h, pixel) in
		[(24, 32, "rgb24"), (48, 64, "yuv444p"), (96, 128, "yuv420p"), (48, 64, "yuv420p")]
	{
		let out = VideoSpec::new(w, h, Pixel::from_name(pixel).unwrap());
		let converter = VideoConverter::new(spec.clone(), out, VideoOptions::default()).unwrap();
		let got: Vec<bool> = input.iter().map(|f| converter.convert(f).unwrap().corrupt).collect();
		let want: Vec<bool> = input.iter().map(|f| f.corrupt).collect();
		assert_eq!(got, want, "{w}x{h} {pixel}");
	}
}
