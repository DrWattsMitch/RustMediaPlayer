//! On a machine with a hardware decoder: every frame read back from the GPU
//! equals RMP's software decoder (H.264 decoding is exact, so any
//! difference is a bug in a backend or the front end). Skipped, with a
//! message, where no device takes the stream.

use rmp::Message;
use rmp::container::mp4::demuxer::Mp4Demuxer;
use rmp::core::{Decoder, Demuxer, Frame, Packet, PixelFormat, Stream, StreamKind, VideoFrame};
use rmp::io::MemoryIo;

fn video(path: &str) -> (Stream, Vec<Packet>) {
	let full = format!("{}/../../tests/fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
	let data = std::fs::read(&full).unwrap_or_else(|e| panic!("{full}: {e}"));
	let mut demuxer = Mp4Demuxer::new(Box::new(MemoryIo::from_vec(data))).unwrap();
	let stream = demuxer.streams().iter().find(|s| s.kind == StreamKind::Video).unwrap().clone();
	let mut packets = Vec::new();
	while let Some(p) = demuxer.read().unwrap() {
		if p.stream_id == stream.id {
			packets.push(p);
		}
	}
	(stream, packets)
}

/// NV12 (or already planar) → packed I420.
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

#[test]
fn hardware_output_matches_the_software_decoder() {
	for path in [
		"mp4/h264_hw_refs.mp4",
		"mp4/h264_high_tools.mp4",
		"mp4/h264_cavlc_baseline.mp4",
		"mp4/h264_bframes_aac.mp4",
	] {
		let (stream, packets) = video(path);
		let mut hw = match rmp_hwaccel::open(&stream) {
			Ok(d) => d,
			Err(e) => {
				eprintln!("{path}: skipped: {e}");
				continue;
			}
		};
		let mut gpu = Vec::new();
		for p in &packets {
			gpu.extend(hw.decode(p).unwrap());
		}
		gpu.extend(hw.flush().unwrap());
		let sw = rmp::codecs::h264::H264Decoder::new();
		let mut state = sw.create_state(&stream.parameters);
		let mut cpu = Vec::new();
		for p in packets {
			cpu.extend(sw.decode(&mut state, p).unwrap().value);
		}
		cpu.extend(sw.flush(&mut state).unwrap().value);
		assert_eq!(gpu.len(), cpu.len(), "{path}: frame count on {}", hw.backend());
		for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
			let Frame::Video(c) = c else { panic!() };
			assert_eq!(g.pts, c.pts, "{path}: frame {i} order");
			let g = match g.download() {
				Ok(f) => f,
				Err(Message::Unsupported(why)) => {
					eprintln!(
						"{path}: {} frames are not readable here ({why}); order checked only",
						hw.backend()
					);
					break;
				}
				Err(e) => panic!("{e}"),
			};
			assert_eq!((g.width, g.height), (c.width, c.height), "{path}: frame {i} size");
			assert!(
				i420(&g) == c.data().as_ref(),
				"{path}: frame {i} differs from the software decoder on {}",
				hw.backend()
			);
		}
		eprintln!("{path}: {} frames identical on {}", gpu.len(), hw.backend());
	}
}
