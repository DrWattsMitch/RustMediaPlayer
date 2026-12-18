//! The player itself, in plain Rust so it is tested natively; `lib.rs`
//! only wraps it for JavaScript.

use std::collections::VecDeque;

use rmp::core::frame::video::{Pixel, PixelFormat};
use rmp::core::{Decoder, Demuxer, Frame, Resolver, State, Stream, StreamKind};
use rmp::core::{SampleFormat, SampleLayout};
use rmp::io::MemoryIo;
use rmp::process::{AudioConverter, AudioSpec, VideoConverter, VideoOptions, VideoSpec};
use rmp::{Message, Result};

/// A decoder for one chosen stream.
struct Track {
	stream: Stream,
	decoder: Box<dyn Decoder>,
	state: State,
}

impl Track {
	fn reset(&mut self) {
		self.state = self.decoder.create_state(&self.stream.parameters);
	}
}

/// Demuxes `data` and decodes the first decodable stream of each kind.
pub struct Engine {
	demuxer: Box<dyn Demuxer>,
	tracks: Vec<Track>,
	queue: VecDeque<Frame>,
	flushed: bool,
}

impl Engine {
	pub fn open(data: Vec<u8>) -> Result<Self> {
		let head = data[..data.len().min(4096)].to_vec();
		let demuxer = rmp::container::detect(&head, Box::new(MemoryIo::from_vec(data)))?;
		let resolver = Resolver::new();
		let mut tracks: Vec<Track> = Vec::new();
		for stream in demuxer.streams().iter() {
			if stream.kind == StreamKind::Other || tracks.iter().any(|t| t.stream.kind == stream.kind) {
				continue;
			}
			if let Ok(decoder) = resolver.decoder_for(stream) {
				let state = decoder.create_state(&stream.parameters);
				tracks.push(Track { stream: stream.clone(), decoder, state });
			}
		}
		if tracks.is_empty() {
			return Err(Message::Other("no stream that RMP can decode"));
		}
		Ok(Self { demuxer, tracks, queue: VecDeque::new(), flushed: false })
	}

	pub fn duration(&self) -> f64 {
		self.demuxer.duration().as_seconds()
	}

	pub fn streams_json(&self) -> String {
		let list: Vec<_> = self
			.demuxer
			.streams()
			.iter()
			.map(|s| {
				let p = &s.parameters;
				serde_json::json!({
					"id": s.id.0,
					"kind": format!("{:?}", s.kind).to_ascii_lowercase(),
					"codec": p.codec.id.as_str(),
					"width": p.width,
					"height": p.height,
					"sampleRate": p.sample_rate,
					"channels": p.channels,
					"decoding": self.tracks.iter().any(|t| t.stream.id == s.id),
				})
			})
			.collect();
		serde_json::Value::Array(list).to_string()
	}

	pub fn next_frame(&mut self) -> Result<Option<Frame>> {
		loop {
			if let Some(frame) = self.queue.pop_front() {
				return Ok(Some(frame));
			}
			if self.flushed {
				return Ok(None);
			}
			match self.demuxer.read()? {
				Some(packet) => {
					if let Some(t) = self.tracks.iter_mut().find(|t| t.stream.id == packet.stream_id) {
						self.queue.extend(t.decoder.decode(&mut t.state, packet)?.value);
					}
				}
				None => {
					for t in &mut self.tracks {
						self.queue.extend(t.decoder.flush(&mut t.state)?.value);
					}
					self.flushed = true;
				}
			}
		}
	}

	pub fn seek(&mut self, seconds: f64) -> Result<()> {
		self.demuxer.seek(seconds)?;
		self.queue.clear();
		self.flushed = false;
		self.tracks.iter_mut().for_each(Track::reset);
		Ok(())
	}
}

/// Plane `index` of a video frame, rows packed back to back.
pub fn packed_plane(frame: &Frame, index: usize) -> Vec<u8> {
	match frame {
		Frame::Video(v) => {
			v.plane(index).map_or_else(Vec::new, |p| p.rows_iter().flatten().copied().collect())
		}
		_ => Vec::new(),
	}
}

/// A video frame as 8-bit RGBA.
pub fn rgba(frame: &Frame) -> Result<Vec<u8>> {
	let Frame::Video(v) = frame else {
		return Err(Message::Other("rgba: not a video frame"));
	};
	let rgba = Pixel::new(PixelFormat::RGBA, 8).ok_or(Message::Other("rgba: no RGBA format"))?;
	let input = VideoSpec::of(v);
	if input.pixel == rgba {
		return Ok(packed_plane(frame, 0));
	}
	let out = VideoSpec::new(v.width, v.height, rgba);
	let converted = VideoConverter::new(input, out, VideoOptions::default())?.convert(v)?;
	Ok(packed_plane(&Frame::Video(converted), 0))
}

/// An audio frame as interleaved `f32`.
pub fn samples(frame: &Frame) -> Result<Vec<f32>> {
	let Frame::Audio(a) = frame else {
		return Err(Message::Other("samples: not an audio frame"));
	};
	let input = AudioSpec::of(a);
	let out =
		AudioSpec::new(a.sample_rate, a.channels.count(), SampleFormat::F32, SampleLayout::Interleaved);
	let data = if input == out {
		a.data.clone()
	} else {
		let mut converter = AudioConverter::new(input, out)?;
		let mut data = converter.convert(a)?.map(|f| f.data).unwrap_or_default();
		if let Some(rest) = converter.flush()? {
			data.extend_from_slice(&rest.data);
		}
		data
	};
	Ok(data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn fixture(path: &str) -> Vec<u8> {
		let full = format!("{}/../../tests/fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
		std::fs::read(&full).unwrap_or_else(|e| panic!("missing fixture {full}: {e}"))
	}

	#[test]
	fn decodes_video_and_audio_from_memory() {
		let mut engine = Engine::open(fixture("mp4/h264_bframes_aac.mp4")).unwrap();
		let streams: serde_json::Value = serde_json::from_str(&engine.streams_json()).unwrap();
		assert!(streams.as_array().unwrap().iter().any(|s| s["decoding"] == true));
		let (mut video, mut audio) = (0, 0);
		while let Some(frame) = engine.next_frame().unwrap() {
			match &frame {
				Frame::Video(v) => {
					if video == 0 {
						let px = rgba(&frame).unwrap();
						assert_eq!(px.len(), (v.width * v.height * 4) as usize);
						assert_eq!(
							packed_plane(&frame, 0).len(),
							v.plane(0).unwrap().row_bytes() * v.plane(0).unwrap().rows()
						);
					}
					video += 1;
				}
				Frame::Audio(a) => {
					let s = samples(&frame).unwrap();
					assert_eq!(s.len(), a.nb_samples * usize::from(a.channels.count()));
					assert!(s.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
					audio += 1;
				}
				Frame::Subtitle(_) => {}
			}
		}
		assert!(video > 0, "no video frames");
		assert!(audio > 0, "no audio frames");

		// Seeking back to the start decodes again.
		engine.seek(0.0).unwrap();
		assert!(engine.next_frame().unwrap().is_some());
	}

	#[test]
	fn refuses_what_it_cannot_demux() {
		assert!(Engine::open(vec![0u8; 64]).is_err());
	}
}
