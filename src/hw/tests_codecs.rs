//! Tests of the HEVC, VP9 and AV1 front ends with a mock accelerator.
//! As for H.264 (`tests.rs`), the front ends are checked against RMP's
//! software decoders: same references per picture, same output order.

use std::sync::{Arc, Mutex};

use super::accel::{AccelSequence, AccelSession};
use super::hevc::{HevcAccel, HevcAccelDecoder, HevcPicture};
use super::*;
use crate::core::{Decoder as _, Frame, Keyframe, StreamKind, Time};
use crate::io::MemoryIo;

pub(super) fn fixture(path: &str) -> Vec<u8> {
	let full = format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), path);
	std::fs::read(&full).unwrap_or_else(|e| panic!("missing fixture {full}: {e}"))
}

/// The first video stream of a fixture and its packets.
pub(super) fn video(path: &str) -> (Stream, Vec<Packet>) {
	let data = fixture(path);
	let head = data[..data.len().min(4096)].to_vec();
	let mut demuxer = crate::container::detect(&head, Box::new(MemoryIo::from_vec(data))).unwrap();
	let stream = demuxer.streams().iter().find(|s| s.kind == StreamKind::Video).unwrap().clone();
	let mut packets = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		if p.stream_id == stream.id {
			packets.push(p);
		}
	}
	(stream, packets)
}

/// What a mock accelerator saw.
#[derive(Default)]
pub(super) struct Log {
	pub configured: Vec<AccelSequence>,
	pub targets: Vec<u32>,
	/// Per picture: a codec-specific summary.
	pub pictures: Vec<String>,
}

#[derive(Debug)]
pub(super) struct MockTexture {
	slot: Slot,
}

impl GpuTexture for MockTexture {
	fn native(&self) -> NativeSurface {
		NativeSurface::Mock { id: self.slot.index() }
	}
}

pub(super) struct Mock {
	pub log: Arc<Mutex<Log>>,
	pub refuse: Option<&'static str>,
	pub separate_grain: bool,
}

impl Mock {
	pub fn new() -> (Self, Arc<Mutex<Log>>) {
		let log = Arc::new(Mutex::new(Log::default()));
		(Self { log: log.clone(), refuse: None, separate_grain: false }, log)
	}
}

impl AccelSession for Mock {
	fn backend(&self) -> HwBackend {
		HwBackend::Mock
	}

	fn probe(&self, _seq: &AccelSequence) -> Result<()> {
		match self.refuse {
			Some(why) => Err(Message::Unsupported(why.into())),
			None => Ok(()),
		}
	}

	fn configure(&mut self, seq: &AccelSequence) -> Result<()> {
		self.log.lock().unwrap().configured.push(seq.clone());
		Ok(())
	}

	fn export(&mut self, slot: &Slot, _crop: [u32; 4]) -> Result<Arc<dyn GpuTexture>> {
		Ok(Arc::new(MockTexture { slot: slot.clone() }))
	}

	fn separate_film_grain_output(&self) -> bool {
		self.separate_grain
	}

	fn surface_format(&self) -> SurfaceFormat {
		SurfaceFormat::Nv12
	}
}

impl HevcAccel for Mock {
	fn decode_hevc(&mut self, pic: &HevcPicture<'_>) -> Result<()> {
		let mut log = self.log.lock().unwrap();
		log.targets.push(pic.target.index());
		// A surface is never decoded into while the picture references it.
		assert!(pic.refs.iter().all(|r| r.slot.as_ref().is_none_or(|s| !s.same(pic.target))));
		assert!(pic.refs.len() <= 15);
		for s in pic.slices {
			assert!(s.data_offset as usize <= s.nal.len());
			assert_eq!((s.nal[0] >> 1) & 0x3F, pic.nal_type);
			for l in &s.ref_lists {
				assert!(l.iter().all(|&i| i < pic.refs.len()));
			}
		}
		for &i in pic.st_curr_before.iter().chain(pic.st_curr_after).chain(pic.lt_curr) {
			assert!(i < pic.refs.len());
		}
		log.pictures.push(format!("poc {} refs {}", pic.poc, pic.refs.len()));
		Ok(())
	}
}

/// Software decode: (per-slice ref lists, output pts).
fn hevc_software(
	stream: &Stream,
	packets: &[Packet],
) -> (Vec<(i32, crate::codecs::hevc::decoder::ref_list_trace::Lists)>, Vec<Option<Time>>) {
	use crate::codecs::hevc::decoder::ref_list_trace;
	let decoder = crate::codecs::hevc::HevcDecoder::new();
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

fn hevc_against_software(path: &str) {
	let (stream, packets) = video(path);
	let mut config = HwStreamConfig::from_stream(&stream).unwrap();
	config.extra_surfaces = packets.len();
	assert_eq!(config.codec, HwCodec::Hevc);
	let (mock, log) = Mock::new();
	hevc::trace::take();
	let mut hw = HevcAccelDecoder::new(mock, &config).unwrap();
	let mut frames = Vec::new();
	for p in &packets {
		frames.extend(hw.decode(p).unwrap());
	}
	frames.extend(hw.flush().unwrap());
	let hw_lists = hevc::trace::take();
	let (sw_lists, sw_pts) = hevc_software(&stream, &packets);
	assert_eq!(log.lock().unwrap().configured.len(), 1, "{path}");
	assert_eq!(hw_lists.len(), sw_lists.len(), "{path}: slice count");
	assert!(hw_lists.iter().any(|(_, l)| !l[1].is_empty()), "{path}: no B slices compared");
	eprintln!("{path}: {} slices, {} frames", hw_lists.len(), packets.len());
	for (i, (hw_s, sw_s)) in hw_lists.iter().zip(&sw_lists).enumerate() {
		assert_eq!(hw_s, sw_s, "{path}: slice {i} reference lists differ from the software decoder");
	}
	let hw_pts: Vec<Option<Time>> = frames.iter().map(|f| f.pts).collect();
	assert_eq!(hw_pts, sw_pts, "{path}: output order differs");
	assert_eq!(frames[0].keyframe, Keyframe::Key);
	assert!(frames.iter().all(|f| !f.corrupt), "{path}: corrupt frames");
	assert_eq!(
		(frames[0].width, frames[0].height),
		(stream.parameters.width.unwrap(), stream.parameters.height.unwrap())
	);
}

#[test]
fn hevc_front_end_matches_software() {
	for path in [
		"hevc/x265_main.mp4",
		"hevc/x265_main10.mkv",
		"hevc/x265_tools.mp4",
		"hevc/x265_wpp.mp4",
		"hevc/x265_wpp_ctu16_slices.mkv",
		"hevc/hevc_open_gop.mp4",
		// x265: B-pyramid, 4 refs, weighted P and B, open GOP (CRA with
		// RASL pictures), 2 slices per picture.
		"hevc/x265_hw_refs.mp4",
	] {
		hevc_against_software(path);
	}
}

#[test]
fn hevc_range_extensions_are_refused() {
	for path in ["hevc/x265_422_10.mkv", "hevc/x265_444_12.mp4", "hevc/x265_400_12.mp4"] {
		let (stream, _) = video(path);
		let config = HwStreamConfig::from_stream(&stream).unwrap();
		let r = hevc::probe_config(&config, |_| Ok(()));
		assert!(matches!(r, Err(Message::Unsupported(_))), "{path}");
	}
	let (stream, _) = video("hevc/x265_main10.mkv");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let sps = hevc::config_sps(&config).unwrap();
	assert_eq!(hevc::profile_of(&sps), 2);
	assert!(hevc::probe_config(&config, |_| Ok(())).is_ok());
}

#[test]
fn hevc_reset_resumes_at_an_irap_and_surfaces_recycle() {
	let (stream, packets) = video("hevc/x265_main.mp4");
	let mut config = HwStreamConfig::from_stream(&stream).unwrap();
	config.extra_surfaces = 1;
	let (mock, log) = Mock::new();
	let mut hw = HevcAccelDecoder::new(mock, &config).unwrap();
	for p in &packets[..5] {
		drop(hw.decode(p).unwrap());
	}
	hw.reset().unwrap();
	let mut out = Vec::new();
	for p in &packets[7..] {
		out.extend(hw.decode(p).unwrap().into_iter().map(|f| (f.keyframe, f.corrupt)));
	}
	out.extend(hw.flush().unwrap().into_iter().map(|f| (f.keyframe, f.corrupt)));
	let key_at = packets.iter().skip(7).position(|p| p.keyframe);
	match key_at {
		Some(_) => {
			assert!(!out.is_empty());
			assert_eq!(out[0].0, Keyframe::Key);
			assert!(out.iter().all(|f| !f.1));
		}
		None => assert!(out.is_empty()),
	}
	let surfaces = log.lock().unwrap().configured[0].surfaces;
	assert!(log.lock().unwrap().targets.iter().all(|&t| (t as usize) < surfaces));
	assert_eq!(hw.surface_usage().1, 0);
}

#[test]
fn hevc_survives_damage() {
	let (stream, packets) = video("hevc/x265_tools.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let mut seed = 0x1234_5678u32;
	let mut rand = move || {
		seed ^= seed << 13;
		seed ^= seed >> 17;
		seed ^= seed << 5;
		seed
	};
	for _ in 0..20 {
		let (mock, _) = Mock::new();
		let mut hw = HevcAccelDecoder::new(mock, &config).unwrap();
		for p in &packets {
			let mut p = p.clone();
			match rand() % 8 {
				0 => continue,
				1 if !p.data.is_empty() => {
					let i = rand() as usize % p.data.len();
					p.data[i] ^= 1 << (rand() % 8);
				}
				2 => {
					let n = rand() as usize % (p.data.len() + 1);
					p.data.truncate(n);
				}
				_ => {}
			}
			match hw.decode(&p) {
				Ok(_) | Err(Message::Codec(_)) => {}
				Err(e) => panic!("unexpected error {e}"),
			}
		}
		hw.flush().unwrap();
		assert_eq!(hw.surface_usage().1, 0, "leaked surfaces");
	}
}

#[test]
fn escaped_offsets_count_emulation_bytes() {
	let nal = [0x26, 0x01, 0x00, 0x00, 0x03, 0x01, 0xAA, 0x00, 0x00, 0x03, 0x00, 0xBB];
	assert_eq!(hevc::escaped_offset(&nal, 4), (5, 1));
	assert_eq!(hevc::escaped_offset(&nal, 8), (10, 2));
	assert_eq!(hevc::escaped_offset(&nal, 2), (2, 0));
}

impl vp9::Vp9Accel for Mock {
	fn decode_vp9(&mut self, pic: &vp9::Vp9Picture<'_>) -> Result<()> {
		let mut log = self.log.lock().unwrap();
		log.targets.push(pic.target.index());
		// The target is never a surface a reference slot still holds.
		assert!(pic.ref_map.iter().flatten().all(|r| !r.slot.same(pic.target)));
		if !pic.header.intra_only_frame() {
			for &s in &pic.header.ref_slot {
				assert!(pic.ref_map[s].is_some());
			}
		}
		assert!(pic.uncompressed_header_size() + pic.compressed_header_size() <= pic.data.len());
		log.pictures.push(format!(
			"{}x{} key {} show {} q {:?}",
			pic.header.width,
			pic.header.height,
			pic.header.key_frame,
			pic.header.show_frame,
			pic.segments[0].luma_ac_quant
		));
		Ok(())
	}
}

/// Output pts of the software decoder.
fn software_pts(stream: &Stream, packets: &[Packet]) -> Vec<Option<Time>> {
	let decoder = crate::core::Resolver::new().decoder_for(stream).unwrap();
	let mut state = decoder.create_state(&stream.parameters);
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
	pts
}

fn vp9_against_software(path: &str) {
	let (stream, packets) = video(path);
	let mut config = HwStreamConfig::from_stream(&stream).unwrap();
	config.extra_surfaces = 2;
	assert_eq!(config.codec, HwCodec::Vp9);
	let (mock, log) = Mock::new();
	let mut hw = vp9::Vp9AccelDecoder::new(mock, &config).unwrap();
	let mut frames = Vec::new();
	for p in &packets {
		frames.extend(hw.decode(p).unwrap().into_iter().map(|f| (f.pts, f.corrupt, f.width)));
	}
	frames.extend(hw.flush().unwrap().into_iter().map(|f| (f.pts, f.corrupt, f.width)));
	let sw = software_pts(&stream, &packets);
	let hw_pts: Vec<Option<Time>> = frames.iter().map(|f| f.0).collect();
	assert_eq!(hw_pts, sw, "{path}: output differs from the software decoder");
	assert!(frames.iter().all(|f| !f.1), "{path}: corrupt frames");
	let log = log.lock().unwrap();
	assert_eq!(log.configured.len(), 1, "{path}");
	assert!(log.pictures.len() >= frames.len().min(packets.len()));
	assert!(hw.surface_usage().1 <= 8, "{path}: only the reference slots stay held");
}

#[test]
fn vp9_front_end_matches_software() {
	for path in [
		"vp9/altref_176x144.webm",
		"vp9/frame_parallel_128x72.webm",
		"vp9/lossless_64x48.webm",
		"vp9/lossless_10bit_64x48.webm",
		"vp9/p2_420_10bit_176x144.webm",
		"vp9/rt_aq_errres_160x96.webm",
		"vp9/tiles_10bit_512x128.webm",
	] {
		vp9_against_software(path);
	}
}

#[test]
fn vp9_unsupported_formats_are_refused() {
	for path in [
		"vp9/p1_422_96x64.webm",
		"vp9/odd_444_99x61.webm",
		"vp9/p2_420_12bit_99x61.webm",
		"vp9/p3_444_10bit_96x64.webm",
	] {
		let (stream, packets) = video(path);
		let config = HwStreamConfig::from_stream(&stream).unwrap();
		let (mock, _) = Mock::new();
		let refused = match vp9::Vp9AccelDecoder::new(mock, &config) {
			Err(e) => matches!(e, Message::Unsupported(_)),
			Ok(mut hw) => matches!(hw.decode(&packets[0]), Err(Message::Unsupported(_))),
		};
		assert!(refused, "{path}");
	}
}

#[test]
fn vp9_resolution_changes_restart_at_key_frames() {
	// Inter frames that change size (reference scaling) are dropped until
	// the next key frame; nothing panics and nothing is shown twice.
	for path in ["vp9/resize_420_176x144.webm", "vp9/resize_10bit_160x96.webm"] {
		let (stream, packets) = video(path);
		let config = HwStreamConfig::from_stream(&stream).unwrap();
		let (mock, log) = Mock::new();
		let mut hw = vp9::Vp9AccelDecoder::new(mock, &config).unwrap();
		let mut n = 0;
		for p in &packets {
			n += hw.decode(p).unwrap().len();
		}
		assert!(n > 0, "{path}");
		assert!(n <= software_pts(&stream, &packets).len());
		assert!(!log.lock().unwrap().configured.is_empty());
	}
}

/// The frame header fields FFmpeg's `trace_headers` prints, for the
/// fixtures' `.headers` files (made with `trace_headers`; see
/// `tests/fixtures/av1/README.md`).
fn av1_fields(h: &crate::codecs::av1_headers::FrameHeader) -> Vec<(String, i64)> {
	let mut v: Vec<(String, i64)> = vec![
		("show_existing_frame".into(), h.show_existing_frame.into()),
		("frame_to_show_map_idx".into(), h.frame_to_show_map_idx.into()),
		("frame_type".into(), h.frame_type as i64),
		("show_frame".into(), h.show_frame.into()),
		("showable_frame".into(), h.showable_frame.into()),
		("error_resilient_mode".into(), h.error_resilient_mode.into()),
		("order_hint".into(), h.order_hint.into()),
		("primary_ref_frame".into(), h.primary_ref_frame.into()),
		("refresh_frame_flags".into(), h.refresh_frame_flags.into()),
		("base_q_idx".into(), h.base_q_idx.into()),
		("loop_filter_level[0]".into(), h.loop_filter_level[0].into()),
		("loop_filter_level[1]".into(), h.loop_filter_level[1].into()),
		("loop_filter_sharpness".into(), h.loop_filter_sharpness.into()),
		("cdef_bits".into(), h.cdef_bits.into()),
		("cdef_damping_minus_3".into(), h.cdef_damping_minus_3.into()),
		("reference_select".into(), h.reference_select.into()),
		("skip_mode_present".into(), h.skip_mode_present.into()),
		("allow_warped_motion".into(), h.allow_warped_motion.into()),
		("reduced_tx_set".into(), h.reduced_tx_set.into()),
		("apply_grain".into(), h.film_grain.apply_grain.into()),
		("grain_seed".into(), h.film_grain.grain_seed.into()),
		("update_grain".into(), h.film_grain.update_grain.into()),
		("num_y_points".into(), h.film_grain.num_y_points.into()),
		("uniform_tile_spacing_flag".into(), h.tile_info.uniform.into()),
		("delta_q_present".into(), h.delta_q_present.into()),
		("tx_mode_select".into(), (h.tx_mode == 2).into()),
		("segmentation_enabled".into(), h.segmentation.enabled.into()),
		("is_filter_switchable".into(), (h.interpolation_filter == 4).into()),
		("interpolation_filter".into(), h.interpolation_filter.into()),
		("use_ref_frame_mvs".into(), h.use_ref_frame_mvs.into()),
		("frame_refs_short_signaling".into(), h.frame_refs_short_signaling.into()),
		("allow_high_precision_mv".into(), h.allow_high_precision_mv.into()),
		("lr_unit_shift".into(), h.lr_unit_shift.into()),
	];
	// lr_type as coded (the header keeps FrameRestorationType).
	const CODED: [i64; 4] = [0, 2, 3, 1];
	v.push(("lr_type[0]".into(), CODED[usize::from(h.lr_type[0])]));
	for rf in 1..8 {
		v.push((format!("is_global[{rf}]"), (h.global_motion[rf].kind != 0).into()));
	}
	v
}

#[test]
fn av1_headers_match_ffmpeg_trace_headers() {
	use crate::codecs::av1_headers::Av1Parser;
	for name in ["aom_altref_grain_tiles", "svt_10bit", "aom_global_motion_lr"] {
		let (stream, packets) = video(&format!("av1/{name}.mp4"));
		let golden = String::from_utf8(fixture(&format!("av1/{name}.headers"))).unwrap();
		let mut parser = Av1Parser::new();
		parser.prime(&stream.parameters.extradata);
		let mut frames = Vec::new();
		for p in &packets {
			for f in parser.parse(&p.data).unwrap() {
				// Every tile lies inside the packet.
				for t in &f.tiles {
					assert!(t.offset + t.size <= p.data.len() && t.size > 0);
				}
				let ti = &f.header.tile_info;
				if !f.header.show_existing_frame {
					assert_eq!(f.tiles.len() as u32, ti.cols * ti.rows, "{name}");
				}
				frames.push(f.header);
			}
		}
		let lines: Vec<&str> = golden.lines().collect();
		assert_eq!(frames.len(), lines.len(), "{name}: frame count");
		for (i, (h, line)) in frames.iter().zip(&lines).enumerate() {
			let ours = av1_fields(h);
			// The bit at the end of the header is right only if every field
			// before it was; check each field the trace has.
			for kv in line.split_whitespace() {
				let (k, v) = kv.split_once('=').unwrap();
				let v: i64 = v.parse().unwrap();
				let mine = ours.iter().find(|(n, _)| n == k).map(|(_, x)| *x);
				assert_eq!(mine, Some(v), "{name}: frame {i}: {k}");
			}
		}
	}
}

impl av1::Av1Accel for Mock {
	fn decode_av1(&mut self, pic: &av1::Av1Picture<'_>) -> Result<()> {
		let mut log = self.log.lock().unwrap();
		log.targets.push(pic.target.index());
		let held = |s: &Slot| pic.refs.iter().flatten().any(|r| r.slot.same(s) || r.display.same(s));
		assert!(!held(pic.target), "decoding into a surface a slot holds");
		if let Some(g) = pic.film_grain_target {
			assert!(!held(g) && !g.same(pic.target));
			assert!(pic.header.film_grain.apply_grain);
		}
		if !pic.header.intra() {
			for &i in &pic.header.ref_frame_idx {
				assert!(pic.refs[usize::from(i)].is_some());
			}
		}
		let ti = &pic.header.tile_info;
		assert_eq!(pic.tiles.len() as u32, ti.cols * ti.rows);
		assert_eq!(ti.widths_sb(pic.sb_shift()).len() as u32, ti.cols);
		log.pictures.push(format!("{:?} {}", pic.header.frame_type, pic.header.order_hint));
		Ok(())
	}
}

fn av1_against_software(path: &str, separate_grain: bool) {
	let (stream, packets) = video(path);
	let mut config = HwStreamConfig::from_stream(&stream).unwrap();
	config.extra_surfaces = 2;
	assert_eq!(config.codec, HwCodec::Av1);
	let (mut mock, log) = Mock::new();
	mock.separate_grain = separate_grain;
	let mut hw = av1::Av1AccelDecoder::new(mock, &config).unwrap();
	let mut frames = Vec::new();
	for p in &packets {
		frames
			.extend(hw.decode(p).unwrap().into_iter().map(|f| (f.pts, f.corrupt, f.width, f.native())));
	}
	frames.extend(hw.flush().unwrap().into_iter().map(|f| (f.pts, f.corrupt, f.width, f.native())));
	let sw = software_pts(&stream, &packets);
	let hw_pts: Vec<Option<Time>> = frames.iter().map(|f| f.0).collect();
	assert_eq!(hw_pts, sw, "{path}: output differs from the software decoder");
	assert!(frames.iter().all(|f| !f.1), "{path}: corrupt frames");
	assert_eq!(frames[0].2, stream.parameters.width.unwrap());
	assert_eq!(log.lock().unwrap().configured.len(), 1);
	assert!(hw.surface_usage().1 <= 16);
}

#[test]
fn av1_front_end_matches_software() {
	for grain in [false, true] {
		for path in [
			"av1/aom_altref_grain_tiles.mp4",
			"av1/svt_10bit.mp4",
			"av1/aom_global_motion_lr.mp4",
			"hdr/av1_hdr10.mp4",
		] {
			av1_against_software(path, grain);
		}
	}
}

#[test]
fn av1_reset_resumes_at_a_key_frame() {
	let (stream, packets) = video("av1/svt_10bit.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let (mock, _) = Mock::new();
	let mut hw = av1::Av1AccelDecoder::new(mock, &config).unwrap();
	for p in &packets[..4] {
		hw.decode(p).unwrap();
	}
	hw.reset().unwrap();
	let mut out = Vec::new();
	for p in &packets[5..] {
		out.extend(hw.decode(p).unwrap());
	}
	assert!(!out.is_empty());
	assert_eq!(out[0].keyframe, Keyframe::Key);
	assert!(out.iter().all(|f| !f.corrupt));
}

#[test]
fn av1_survives_damage() {
	let (stream, packets) = video("av1/aom_altref_grain_tiles.mp4");
	let config = HwStreamConfig::from_stream(&stream).unwrap();
	let mut seed = 0x9E37_79B9u32;
	let mut rand = move || {
		seed ^= seed << 13;
		seed ^= seed >> 17;
		seed ^= seed << 5;
		seed
	};
	for _ in 0..20 {
		let (mut mock, _) = Mock::new();
		mock.separate_grain = true;
		let mut hw = av1::Av1AccelDecoder::new(mock, &config).unwrap();
		for p in &packets {
			let mut p = p.clone();
			match rand() % 6 {
				0 => continue,
				1 if !p.data.is_empty() => {
					let i = rand() as usize % p.data.len();
					p.data[i] ^= 1 << (rand() % 8);
				}
				2 => {
					let n = rand() as usize % (p.data.len() + 1);
					p.data.truncate(n);
				}
				_ => {}
			}
			match hw.decode(&p) {
				Ok(_) | Err(Message::Codec(_)) => {}
				Err(e) => panic!("unexpected error {e}"),
			}
		}
		hw.reset().unwrap();
	}
}
