//! On a machine with a hardware decoder: every frame read back from the GPU
//! equals RMP's software decoder (H.264 and HEVC decoding are exact, so any
//! difference is a bug in a backend or the front end). Clips no device
//! takes are skipped with a message. Every clip is checked before the test
//! fails, and the failure lists each clip that differed.

use rmp::Message;
use rmp::core::{Decoder, Frame, Packet, PixelFormat, Stream, StreamKind, VideoFrame};
use rmp::io::MemoryIo;

fn video(path: &str) -> (Stream, Vec<Packet>) {
	let full = format!("{}/../../tests/fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
	let data = std::fs::read(&full).unwrap_or_else(|e| panic!("{full}: {e}"));
	let head = data[..data.len().min(4096)].to_vec();
	let mut demuxer = rmp::container::detect(&head, Box::new(MemoryIo::from_vec(data))).unwrap();
	let stream = demuxer.streams().iter().find(|s| s.kind == StreamKind::Video).unwrap().clone();
	let mut packets = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		if p.stream_id == stream.id {
			packets.push(p);
		}
	}
	(stream, packets)
}

/// NV12 (or already planar) → packed planar 4:2:0, as the software
/// decoders output it (10-bit downloads are already planar `u16` LE).
fn i420(frame: &VideoFrame) -> Vec<u8> {
	let data = frame.data();
	if frame.pixel.format != PixelFormat::NV12 {
		return data.into_owned();
	}
	let (w, h) = (frame.width as usize, frame.height as usize);
	let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
	let (y, uv) = data.split_at(w * h);
	let mut out = y.to_vec();
	out.extend(uv.chunks_exact(2).take(cw * ch).map(|p| p[0]));
	out.extend(uv.chunks_exact(2).take(cw * ch).map(|p| p[1]));
	out
}

fn software<D: Decoder>(sw: D, stream: &Stream, packets: Vec<Packet>) -> Vec<Frame> {
	let mut state = sw.create_state(&stream.parameters);
	let mut out = Vec::new();
	for p in packets {
		out.extend(sw.decode(&mut state, p).unwrap().value);
	}
	out.extend(sw.flush(&mut state).unwrap().value);
	out
}

/// Decodes `path` on the hardware and in software. `Ok(None)` when no
/// device takes it; `Err` describes the first difference.
fn compare(path: &str) -> Result<Option<String>, String> {
	let (stream, packets) = video(path);
	let mut hw = match rmp_hwaccel::open(&stream) {
		Ok(d) => d,
		Err(e) => {
			eprintln!("{path}: skipped: {e}");
			return Ok(None);
		}
	};
	let backend = hw.backend().to_string();
	let mut gpu = Vec::new();
	for p in &packets {
		gpu.extend(hw.decode(p).map_err(|e| format!("decode on {backend}: {e}"))?);
	}
	gpu.extend(hw.flush().map_err(|e| format!("flush on {backend}: {e}"))?);
	let cpu = match stream.parameters.codec.id.as_str() {
		"h264" => software(rmp::codecs::h264::H264Decoder::new(), &stream, packets),
		"hevc" => software(rmp::codecs::hevc::HevcDecoder::new(), &stream, packets),
		other => panic!("{path}: no software decoder listed for {other}"),
	};
	if gpu.len() != cpu.len() {
		return Err(format!("{} frames on {backend}, {} in software", gpu.len(), cpu.len()));
	}
	let mut depth = 0;
	for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
		let Frame::Video(c) = c else { panic!() };
		depth = c.pixel.depth;
		if g.pts != c.pts {
			return Err(format!("frame {i}: pts {:?} on {backend}, {:?} in software", g.pts, c.pts));
		}
		let g = match g.download() {
			Ok(f) => f,
			Err(Message::Unsupported(why)) => {
				return Ok(Some(format!(
					"{} frames on {backend}, not readable here ({why}); order checked only",
					gpu.len()
				)));
			}
			Err(e) => return Err(format!("frame {i}: download: {e}")),
		};
		if (g.width, g.height) != (c.width, c.height) {
			return Err(format!(
				"frame {i}: {}x{} on {backend}, {}x{} in software",
				g.width, g.height, c.width, c.height
			));
		}
		if g.pixel.depth != c.pixel.depth {
			return Err(format!(
				"frame {i}: {}-bit on {backend}, {}-bit in software",
				g.pixel.depth, c.pixel.depth
			));
		}
		let (g, c) = (i420(&g), c.data());
		if g != c.as_ref() {
			let at = g.iter().zip(c.iter()).position(|(a, b)| a != b).unwrap_or(g.len().min(c.len()));
			return Err(format!(
				"frame {i} differs from the software decoder on {backend} (first at byte {at} of {})",
				c.len()
			));
		}
	}
	Ok(Some(format!("{} {depth}-bit frames identical on {backend}", gpu.len())))
}

#[test]
fn hardware_output_matches_the_software_decoder() {
	let clips = [
		"mp4/h264_hw_refs.mp4",
		"mp4/h264_high_tools.mp4",
		"mp4/h264_cavlc_baseline.mp4",
		"mp4/h264_bframes_aac.mp4",
		// HEVC Main (8-bit).
		"hevc/x265_main.mp4",
		"hevc/x265_tools.mp4",
		"hevc/x265_wpp.mp4",
		"hevc/x265_wpp_ctu16_slices.mkv",
		"hevc/kvazaar_tiles_wpp.mp4",
		// x265: B-pyramid, 4 refs, weighted P and B, open GOP (CRA with
		// RASL pictures), 2 slices per picture.
		"hevc/x265_hw_refs.mp4",
		"hevc/hevc_open_gop.mp4",
		// HEVC Main 10.
		"hevc/x265_main10.mkv",
	];
	let mut failures = Vec::new();
	for path in clips {
		match compare(path) {
			Ok(Some(done)) => eprintln!("{path}: {done}"),
			Ok(None) => {}
			Err(why) => {
				eprintln!("{path}: FAILED: {why}");
				failures.push(format!("{path}: {why}"));
			}
		}
	}
	assert!(failures.is_empty(), "{} clips differ:\n{}", failures.len(), failures.join("\n"));
}
