//! Re-cuts an audio elementary stream into whole frames (the job of
//! FFmpeg's audio parsers, `AVSTREAM_PARSE_FULL`): containers such as AVI
//! store constant-bitrate MP3, AC-3 or DTS in chunks that start and end
//! anywhere in a frame, but RMP's decoders take whole frames.

use crate::container::mpegts::es::{Framing, audio_frame};

/// Frames larger than this are not believed (DTS tops out at 16 KiB,
/// TrueHD access units are smaller still).
const MAX_FRAME: usize = 1 << 16;
/// Bytes kept while hunting for a sync word in garbage.
const MAX_PENDING: usize = 1 << 20;

/// Elementary-stream formats [`Reframer`] can cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EsFormat {
	MpegAudio,
	Ac3,
	Dts,
}

impl EsFormat {
	/// The format for a codec ID, if that codec is cut into frames.
	pub fn for_codec(codec: &str) -> Option<Self> {
		match codec {
			"mp1" | "mp2" | "mp3" => Some(Self::MpegAudio),
			"ac3" | "eac3" => Some(Self::Ac3),
			"dts" => Some(Self::Dts),
			_ => None,
		}
	}

	/// `(frame length, samples)` of the frame at the start of `data`.
	fn frame(self, data: &[u8]) -> Option<(usize, u32)> {
		let (len, samples) = match self {
			Self::MpegAudio => audio_frame(Framing::MpegAudio, data).map(|f| (f.len, f.samples))?,
			Self::Ac3 => audio_frame(Framing::Ac3, data).map(|f| (f.len, f.samples))?,
			Self::Dts => {
				let h = crate::codecs::dts::FrameHeader::parse(data)?;
				(h.frame_size, h.samples())
			}
		};
		(4..=MAX_FRAME).contains(&len).then_some((len, samples))
	}
}

/// One whole frame cut from the stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EsFrame {
	pub data: Vec<u8>,
	/// Samples per channel in the frame.
	pub samples: u32,
}

/// Accumulates stream bytes and hands out whole frames.
#[derive(Debug, Clone)]
pub struct Reframer {
	format: EsFormat,
	pending: Vec<u8>,
	/// Bytes of `pending` already consumed (compacted lazily).
	start: usize,
}

impl Reframer {
	pub fn new(format: EsFormat) -> Self {
		Self { format, pending: Vec::new(), start: 0 }
	}

	pub fn push(&mut self, data: &[u8]) {
		if self.start > 0 && self.start * 2 >= self.pending.len() {
			self.pending.drain(..self.start);
			self.start = 0;
		}
		self.pending.extend_from_slice(data);
		// Garbage with no sync word in sight: keep only the tail, where a
		// header may be starting.
		let live = self.pending.len() - self.start;
		if live > MAX_PENDING {
			self.start = self.pending.len() - MAX_FRAME;
		}
	}

	/// The next whole frame, if the buffer holds one. A header is only
	/// believed when another header (or nothing yet) follows it, so a
	/// stray sync word inside a frame cannot derail the cutting.
	pub fn next_frame(&mut self) -> Option<EsFrame> {
		loop {
			let data = &self.pending[self.start..];
			if data.len() < 16 {
				return None;
			}
			let Some((len, samples)) = self.format.frame(data) else {
				self.start += 1;
				continue;
			};
			if data.len() < len + 16 {
				// Wait for the next header to confirm this one.
				return None;
			}
			if self.format.frame(&data[len..]).is_none() {
				self.start += 1;
				continue;
			}
			let frame = EsFrame { data: data[..len].to_vec(), samples };
			self.start += len;
			return Some(frame);
		}
	}

	/// The last frame at end of stream, with no header after it to
	/// confirm it.
	pub fn finish(&mut self) -> Option<EsFrame> {
		if let Some(frame) = self.next_frame() {
			return Some(frame);
		}
		let data = &self.pending[self.start..];
		let (len, samples) = self.format.frame(data)?;
		let frame = (data.len() >= len).then(|| EsFrame { data: data[..len].to_vec(), samples });
		self.pending.clear();
		self.start = 0;
		frame
	}

	/// Drops buffered bytes (after a seek).
	pub fn reset(&mut self) {
		self.pending.clear();
		self.start = 0;
	}
}
