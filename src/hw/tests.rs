//! Tests of the platform-neutral half, with a mock accelerator. The H.264
//! front end is checked against RMP's software decoder, which is
//! bit-exact with FFmpeg: same reference lists for every slice, same
//! output order.

use std::sync::{Arc, Mutex};

use super::h264::{H264Accel, H264AccelDecoder, H264Picture};
use super::*;
use crate::codecs::h264::decoder::ref_list_trace;
use crate::codecs::h264::params::Sps;
use crate::container::mp4::demuxer::Mp4Demuxer;
use crate::core::{Decoder as _, Demuxer, Frame, Keyframe, StreamKind};
use crate::io::MemoryIo;

fn fixture(path: &str) -> Vec<u8> {
	let full = format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), path);
	std::fs::read(&full).unwrap_or_else(|e| panic!("missing fixture {full}: {e}"))
}

fn video(path: &str) -> (Stream, Vec<Packet>) {
	let mut demuxer = Mp4Demuxer::new(Box::new(MemoryIo::from_vec(fixture(path)))).unwrap();
	let stream = demuxer.streams().iter().find(|s| s.kind == StreamKind::Video).unwrap().clone();
	let mut packets = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		if p.stream_id == stream.id {
			packets.push(p);
		}
	}
	(stream, packets)
}

type Lists = ref_list_trace::Lists;

#[derive(Default)]
struct Log {
	configured: Vec<usize>,
	/// Per slice: current POC and the lists as (POC, long-term).
	slices: Vec<(i32, Lists)>,
	targets: Vec<u32>,
}

struct MockAccel {
	log: Arc<Mutex<Log>>,
}

#[derive(Debug)]
struct MockTexture {
	slot: Slot,
}

impl GpuTexture for MockTexture {
	fn native(&self) -> NativeSurface {
		NativeSurface::Mock { id: self.slot.index() }
	}
}

impl H264Accel for MockAccel {
	fn backend(&self) -> HwBackend {
		HwBackend::Mock
	}

	fn probe(&self, _sps: &Sps) -> Result<()> {
		Ok(())
	}

	fn configure(&mut self, _sps: &Sps, surfaces: usize) -> Result<()> {
		self.log.lock().unwrap().configured.push(surfaces);
		Ok(())
	}

	fn decode(&mut self, pic: &H264Picture<'_>) -> Result<()> {
		let mut log = self.log.lock().unwrap();
		log.targets.push(pic.target.index());
		// A surface is never decoded into while the picture references it.
		assert!(pic.refs.iter().all(|r| r.slot.as_ref().is_none_or(|s| !s.same(pic.target))));
		assert!(pic.refs.len() <= 16);
		let poc = pic.field_poc[0].min(pic.field_poc[1]);
		for s in pic.slices {
			assert_eq!(s.nal[0] & 0x1F, if pic.idr { 5 } else { 1 });
			let conv = |l: &Vec<Option<usize>>| {
				l.iter()
					.map(|i| {
						i.map(|i| {
							(pic.refs[i].field_poc[0].min(pic.refs[i].field_poc[1]), pic.refs[i].long_term)
						})
					})
					.collect()
			};
			log.slices.push((poc, [conv(&s.ref_lists[0]), conv(&s.ref_lists[1])]));
		}
		Ok(())
	}

	fn export(&mut self, slot: &Slot) -> Result<Arc<dyn GpuTexture>> {
		Ok(Arc::new(MockTexture { slot: slot.clone() }))
	}

	fn surface_format(&self) -> SurfaceFormat {
		SurfaceFormat::Nv12
	}
}

fn mock(config: &HwStreamConfig) -> (H264AccelDecoder<MockAccel>, Arc<Mutex<Log>>) {
	let log = Arc::new(Mutex::new(Log::default()));
	(H264AccelDecoder::new(MockAccel { log: log.clone() }, config).unwrap(), log)
}

/// Software decode: (per-slice ref lists, output pts).
fn software(stream: &Stream, packets: &[Packet]) -> (Vec<(i32, Lists)>, Vec<Option<Time>>) {
	let decoder = crate::codecs::h264::H264Decoder::new();
	let mut state = decoder.create_state(&stream.parameters);
	ref_list_trace::start();
	let mut pts = Vec::new();
	let mut push = |frames: Vec<Frame>| {
		for f in frames {
			let Frame::Video(v) = f else { panic!() };
			pts.push(v.pts);
		}
	};
	for p in packets {
		push(decoder.decode(&mut state, p.clone()).unwrap().value);
	}
	push(decoder.flush(&mut state).unwrap().value);
	(ref_list_trace::take(), pts)
}

use crate::core::Time;

fn check_against_software(path: &str) {
	let (stream, packets) = video(path);
	let mut config = HwStreamConfig::from_stream(&stream).unwrap();
	// This test keeps every frame.
	config.extra_surfaces = packets.len();
	assert_eq!(config.codec, HwCodec::H264);
	assert!(config.is_length_prefixed());
	let (mut hw, log) = mock(&config);
	let mut frames = Vec::new();
	for p in &packets {
		frames.extend(hw.decode(p).unwrap());
	}
	frames.extend(hw.flush().unwrap());
	let (sw_lists, sw_pts) = software(&stream, &packets);
	let log = log.lock().unwrap();
	assert_eq!(log.configured.len(), 1);
	assert_eq!(log.slices.len(), sw_lists.len(), "{path}: slice count");
	for (i, (hw_s, sw_s)) in log.slices.iter().zip(&sw_lists).enumerate() {
		assert_eq!(hw_s, sw_s, "{path}: slice {i} reference lists differ from the software decoder");
	}
	let hw_pts: Vec<Option<Time>> = frames.iter().map(|f| f.pts).collect();
	assert_eq!(hw_pts, sw_pts, "{path}: output order differs");
	assert_eq!(frames[0].keyframe, Keyframe::Key);
	assert!(frames.iter().all(|f| !f.corrupt));
	assert_eq!(
		(frames[0].width, frames[0].height),
		(stream.parameters.width.unwrap(), stream.parameters.height.unwrap())
	);
}

#[test]
fn h264_front_end_matches_software_on_b_pyramid_weights_and_mmco() {
	// x264: 6 refs, B-pyramid (MMCO 1), weightp=2 (duplicated refs and list
	// modification), weightb, 2 slices.
	check_against_software("mp4/h264_hw_refs.mp4");
}

#[test]
fn h264_front_end_matches_software_on_fixtures() {
	for path in ["mp4/h264_high_tools.mp4", "mp4/h264_cavlc_baseline.mp4", "mp4/h264_bframes_aac.mp4"]
	{
		check_against_software(path);
	}
}

#[test]
fn h264_annex_b_with_in_band_parameter_sets() {
	let (stream, packets) = video("mp4/h264_hw_refs.mp4");
	let avcc = HwStreamConfig::from_stream(&stream).unwrap();
	// What an MPEG-TS stream looks like: Annex B, no extradata, SPS/PPS in
	// the first access unit.
	let mut params = stream.parameters.clone();
	params.extradata.clear();
	let config = HwStreamConfig::from_parameters(&params).unwrap();
	assert_eq!(config.packetization, Packetization::AnnexB);
	assert!(config.parameter_sets.is_empty());
	let (mut hw, log) = mock(&config);
	let mut n = 0;
	for (i, p) in packets.iter().enumerate() {
		let mut p = p.clone();
		let mut data = Vec::new();
		if i == 0 {
			data = bitstream::parameter_sets_annex_b(&avcc.parameter_sets);
		}
		data.extend(bitstream::to_annex_b(&p.data, avcc.packetization));
		p.data = data;
		n += hw.decode(&p).unwrap().len();
	}
	n += hw.flush().unwrap().len();
	assert_eq!(n, packets.len());
	assert_eq!(log.lock().unwrap().configured.len(), 1);
}

#[test]
fn surfaces_are_recycled_and_exhaustion_is_an_error() {
	let (stream, packets) = video("mp4/h264_hw_refs.mp4");
	let mut config = HwStreamConfig::from_stream(&stream).unwrap();
	config.extra_surfaces = 2;
	// Dropping frames as they come: a small pool lasts forever.
	let (mut hw, log) = mock(&config);
	for p in &packets {
		drop(hw.decode(p).unwrap());
	}
	drop(hw.flush().unwrap());
	let surfaces = log.lock().unwrap().configured[0];
	assert!(log.lock().unwrap().targets.iter().all(|&t| (t as usize) < surfaces));
	assert_eq!(hw.surface_usage().1, 0);
	// Holding every frame: the pool runs out instead of reusing a surface
	// the application can still see.
	let (mut hw, _) = mock(&config);
	let mut held = Vec::new();
	let mut failed = false;
	for p in &packets {
		match hw.decode(p) {
			Ok(f) => held.extend(f),
			Err(_) => {
				failed = true;
				break;
			}
		}
	}
	assert!(failed);
	let ids: Vec<NativeSurface> = held.iter().map(GpuFrame::native).collect();
	for (i, a) in ids.iter().enumerate() {
		assert!(!ids[i + 1..].contains(a), "surface handed out twice while held");
	}
}

#[test]
fn reset_waits_for_the_next_key_frame() {
	let (stream, packets) = video("mp4/h264_hw_refs.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let (mut hw, _) = mock(&config);
	for p in &packets[..10] {
		hw.decode(p).unwrap();
	}
	hw.reset().unwrap();
	// Seek into the middle of a GOP: nothing until the next IDR (keyint 24).
	let mut out = Vec::new();
	for p in &packets[30..] {
		out.extend(hw.decode(p).unwrap());
	}
	out.extend(hw.flush().unwrap());
	assert!(!out.is_empty());
	assert_eq!(out[0].keyframe, Keyframe::Key);
	assert!(out.iter().all(|f| !f.corrupt));
}

#[test]
fn readback_decoder_reports_unsupported_downloads() {
	let (stream, packets) = video("mp4/h264_hw_refs.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let (hw, _) = mock(&config);
	let rb = ReadbackDecoder::new(Box::new(hw));
	let mut state = rb.create_state(&stream.parameters);
	let mut err = None;
	for p in packets {
		if let Err(e) = rb.decode(&mut state, p) {
			err = Some(e);
			break;
		}
	}
	assert!(matches!(err, Some(Message::Unsupported(_))));
}

#[test]
fn interlaced_h264_is_refused() {
	let data = fixture("h264/h264_paff_bff.264");
	let nals = crate::codecs::h264::nal::split_annex_b(&data);
	let mut params = Parameters {
		codec: crate::core::CodecId::new("h264"),
		profile: None,
		bitrate: None,
		sample_rate: None,
		channels: None,
		width: None,
		height: None,
		pixel_format: None,
		extradata: Vec::new(),
		bits_per_sample: None,
		hdr: crate::core::HdrMetadata::default(),
	};
	params.extradata = bitstream::annex_b(nals.into_iter().filter(|n| matches!(n[0] & 0x1F, 7 | 8)));
	let config = HwStreamConfig::from_parameters(&params).unwrap();
	let sps = h264::config_sps(&config).unwrap();
	assert!(matches!(h264::probe_sps(&sps), Err(Message::Unsupported(_))));
	assert!(config.width > 0);
}

#[test]
fn length_prefix_and_annex_b_round_trip() {
	let nals: [&[u8]; 3] = [&[0x67, 1, 2], &[0x68, 3], &[0x65, 0, 0, 3, 1, 9]];
	let lp = bitstream::length_prefixed(nals, 4);
	let ab = bitstream::to_annex_b(&lp, Packetization::LengthPrefixed(4));
	assert_eq!(bitstream::split_nals(&ab, Packetization::AnnexB), nals.to_vec());
	assert_eq!(bitstream::to_length_prefixed(&ab, Packetization::AnnexB), lp);
	assert_eq!(bitstream::to_length_prefixed(&lp, Packetization::LengthPrefixed(4)), lp);
	let two = bitstream::length_prefixed(nals, 2);
	assert_eq!(bitstream::split_nals(&two, Packetization::LengthPrefixed(2)), nals.to_vec());
	assert_eq!(bitstream::to_length_prefixed(&two, Packetization::LengthPrefixed(2)), lp);
	// An "MP4" sample that actually carries start codes.
	assert_eq!(bitstream::split_nals(&ab, Packetization::LengthPrefixed(4)), nals.to_vec());
}

#[test]
fn reorder_queue_releases_in_key_order() {
	let mut q = ReorderQueue::new(2);
	assert!(q.push(4, 'a').is_empty());
	assert!(q.push(0, 'b').is_empty());
	assert_eq!(q.push(2, 'c'), vec!['b']);
	assert_eq!(q.push(8, 'd'), vec!['c']);
	assert_eq!(q.drain(), vec!['a', 'd']);
}

#[test]
fn open_first_explains_every_refusal() {
	struct Never;
	impl HwDevice for Never {
		fn backend(&self) -> HwBackend {
			HwBackend::Mock
		}
		fn description(&self) -> String {
			"never".into()
		}
		fn probe(&self, _: &HwStreamConfig) -> Result<()> {
			Err(Message::Unsupported("profile not supported".into()))
		}
		fn open(&self, _: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
			unreachable!()
		}
	}
	let (stream, _) = video("mp4/h264_hw_refs.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let devices: Vec<Box<dyn HwDevice>> = vec![Box::new(Never)];
	let Err(Message::Unsupported(msg)) = open_first(&devices, &config) else { panic!() };
	assert!(msg.contains("mock: profile not supported"), "{msg}");
	assert!(matches!(open_first(&[], &config), Err(Message::Unsupported(_))));
}

#[test]
fn stream_configs_describe_hevc_and_av1() {
	let (stream, _) = {
		let mut demuxer =
			Mp4Demuxer::new(Box::new(MemoryIo::from_vec(fixture("mp4/h264_hw_refs.mp4")))).unwrap();
		(demuxer.streams().streams[0].clone(), demuxer.read().unwrap())
	};
	let cfg = HwStreamConfig::from_stream(&stream).unwrap();
	assert_eq!((cfg.profile, cfg.bit_depth, cfg.chroma), (Some(100), 8, ChromaFormat::Yuv420));
	assert_eq!((cfg.width, cfg.height), (64, 48));
	assert!(cfg.reorder_depth.is_some());
	let mut params = stream.parameters.clone();
	params.codec = crate::core::CodecId::new("av1");
	params.extradata = vec![0x81, (1 << 5) | 8, 0x40 | 0x08 | 0x04, 0];
	let av1 = HwStreamConfig::from_parameters(&params).unwrap();
	assert_eq!(
		(av1.profile, av1.level, av1.bit_depth, av1.chroma),
		(Some(1), Some(8), 10, ChromaFormat::Yuv420)
	);
	params.codec = crate::core::CodecId::new("mp3");
	assert!(HwStreamConfig::from_parameters(&params).is_err());
}

#[test]
fn damaged_streams_do_not_break_the_front_end() {
	let (stream, packets) = video("mp4/h264_hw_refs.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let mut seed = 0x9e37_79b9_7f4a_7c15u64;
	let mut rand = move || {
		seed ^= seed << 13;
		seed ^= seed >> 7;
		seed ^= seed << 17;
		seed
	};
	for round in 0..20 {
		let (mut hw, _) = mock(&config);
		for (i, p) in packets.iter().enumerate() {
			let mut p = p.clone();
			match rand() % 8 {
				// Lost packet: frame-num gap for the pictures after it.
				0 if i > 0 => continue,
				1 => {
					let at = (rand() as usize) % p.data.len();
					p.data[at] ^= 1 << (rand() % 8);
				}
				2 => p.data.truncate((rand() as usize) % p.data.len()),
				_ => {}
			}
			match hw.decode(&p) {
				Ok(_) => {}
				Err(Message::Unsupported(e)) => panic!("round {round}: {e}"),
				Err(_) => {}
			}
		}
		let _ = hw.flush();
		assert_eq!(hw.surface_usage().1, 0, "round {round}: surfaces leaked");
	}
}
