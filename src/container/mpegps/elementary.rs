//! Raw MPEG-1/2 video elementary streams (`.m2v`, `.m1v`, `.mpv`; FFmpeg's
//! `mpegvideo` demuxer): access units straight from the byte stream.
//!
//! Nothing in the stream carries timestamps, so presentation times are
//! derived the way a decoder's display process would: each GOP restarts
//! `temporal_reference` at its first displayed frame, so a picture's pts is
//! the number of frames shown before its GOP plus its temporal reference,
//! in frame periods. The duration is estimated from the file size and the
//! sequence header's bit rate.

use std::collections::VecDeque;

use super::video::{AccessUnit, VideoFramer};
use crate::codecs::mpeg2::ChromaFormat;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::{BufferedReader, Io};
use crate::message::{Message, Result};

const CHUNK: usize = 64 << 10;

pub struct MpegVideoDemuxer {
	reader: BufferedReader,
	framer: VideoFramer,
	streams: StreamSet,
	metadata: Metadata,
	queue: VecDeque<AccessUnit>,
	/// Frames output before the current GOP, and in it so far.
	gop_base: u64,
	in_gop: u64,
	frame_base: TimeBase,
	duration: Time,
	bit_rate: u32,
	eof: bool,
}

impl MpegVideoDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut reader = BufferedReader::with_capacity(io, CHUNK);
		let mut framer = VideoFramer::new();
		let mut queue = VecDeque::new();
		let mut eof = false;
		// Read until the first picture is complete: the sequence header and
		// extension are known then.
		while queue.is_empty() && !eof {
			let mut units = Vec::new();
			let data = reader.fill(CHUNK)?.to_vec();
			reader.consume(data.len());
			if data.is_empty() {
				framer.finish(&mut units);
				eof = true;
			} else {
				framer.push(&data, None, None, &mut units);
			}
			queue.extend(units);
			if reader.position() > 8 << 20 {
				break;
			}
		}
		let seq =
			framer.sequence.clone().ok_or(Message::Container("mpeg video: no sequence header"))?;
		let codec = if framer.mpeg2 { "mpeg2video" } else { "mpeg1video" };
		let format = match seq.chroma_format {
			ChromaFormat::Yuv420 => "yuv420p",
			ChromaFormat::Yuv422 => "yuv422p",
			ChromaFormat::Yuv444 => "yuv444p",
		};
		let (num, den) = seq.frame_rate().unwrap_or((25, 1));
		let frame_base = TimeBase::new(den, num);
		let mut stream = Stream::video(StreamId(0), seq.width, seq.height, format, CodecId::new(codec));
		stream.time_base = frame_base;
		stream.parameters.bitrate = (seq.bit_rate > 0).then_some(seq.bit_rate);
		let mut streams = StreamSet::default();
		streams.add(stream);
		let duration = match (reader.size(), seq.bit_rate) {
			(Some(size), rate) if rate > 0 => {
				let frames = size as f64 * 8.0 / f64::from(rate) * f64::from(num) / f64::from(den);
				Time::new(frames.round() as u64, frame_base)
			}
			_ => Time::zero(frame_base),
		};
		Ok(Self {
			reader,
			framer,
			streams,
			metadata: Metadata::default(),
			queue,
			gop_base: 0,
			in_gop: 0,
			frame_base,
			duration,
			bit_rate: seq.bit_rate,
			eof,
		})
	}

	fn packet(&mut self, unit: AccessUnit) -> Packet {
		if unit.starts_gop {
			self.gop_base += self.in_gop;
			self.in_gop = 0;
		}
		self.in_gop += 1;
		let pts = self.gop_base + u64::from(unit.temporal_reference);
		let mut packet = Packet::new(StreamId(0), unit.data);
		packet.pts = Some(Time::new(pts, self.frame_base));
		packet.duration = Some(Time::new(1, self.frame_base));
		packet.keyframe = unit.keyframe;
		packet
	}
}

impl Demuxer for MpegVideoDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			if let Some(unit) = self.queue.pop_front() {
				return Ok(Some(self.packet(unit)));
			}
			if self.eof {
				return Ok(None);
			}
			let mut units = Vec::new();
			let data = self.reader.fill(CHUNK)?.to_vec();
			self.reader.consume(data.len());
			if data.is_empty() {
				self.framer.finish(&mut units);
				self.eof = true;
			} else {
				self.framer.push(&data, None, None, &mut units);
			}
			self.queue.extend(units);
		}
	}

	/// Jumps to the byte position the bit rate puts `time` at; decoding
	/// resumes at the next I picture (the decoder drops what comes before).
	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("invalid seek time"));
		}
		if self.bit_rate == 0 {
			return Err(Message::Other("mpeg video: no bit rate to seek by"));
		}
		let size = self.reader.size().ok_or(Message::Other("mpeg video: input is not seekable"))?;
		let position = ((time * f64::from(self.bit_rate) / 8.0) as u64).min(size);
		self.reader.seek(position)?;
		self.framer.reset();
		self.queue.clear();
		self.eof = false;
		let frames = time * f64::from(self.frame_base.den) / f64::from(self.frame_base.num);
		self.gop_base = frames.round() as u64;
		self.in_gop = 0;
		Ok(())
	}

	fn duration(&self) -> Time {
		self.duration
	}

	fn metadata(&self) -> &Metadata {
		&self.metadata
	}

	fn streams(&self) -> &StreamSet {
		&self.streams
	}
}
