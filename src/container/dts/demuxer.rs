//! Raw DTS demuxer: one packet per core frame (plus the DTS-HD substream
//! that follows it), timed from the frames' sample counts.

use super::probe::frame_chain;
use crate::codecs::dts::FrameHeader;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::{BufferedReader, Io};
use crate::message::{Message, Result};

/// A core frame is at most 16 KiB and a DTS-HD substream at most 1 MiB
/// (20-bit size field); real substreams stay far below 64 KiB.
const MAX_FRAME: usize = 1 << 17;
/// How far to look for the first frame.
const MAX_SYNC_SEARCH: u64 = 1 << 20;

pub struct DtsDemuxer {
	reader: BufferedReader,
	metadata: Metadata,
	streams: StreamSet,
	data_start: u64,
	next_sample: u64,
	/// Bytes and samples of the first frame (seek estimate; DTS is
	/// constant bitrate in practice).
	frame_bytes: u64,
	frame_samples: u64,
	duration_samples: u64,
	time_base: TimeBase,
}

impl DtsDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut reader = BufferedReader::new(io);
		let start = reader.position();
		let first = loop {
			if reader.position() - start > MAX_SYNC_SEARCH {
				return Err(Message::Container("no DTS frame found"));
			}
			let buf = reader.fill(4 * MAX_FRAME)?;
			if buf.len() < 16 {
				return Err(Message::Container("no DTS frame found"));
			}
			let want = 2.min(buf.len() / MAX_FRAME + 1);
			match (0..buf.len() - 15).find(|&i| frame_chain(buf, i) >= want) {
				Some(i) => {
					reader.consume(i);
					let header = FrameHeader::parse(reader.fill(MAX_FRAME)?)
						.ok_or(Message::Container("invalid DTS header"))?;
					break header;
				}
				None => {
					let n = buf.len() - 15;
					reader.consume(n);
				}
			}
		};
		let data_start = reader.position();
		let rate = first.sample_rate();
		let time_base = TimeBase::new(1, rate);
		let frame_samples = u64::from(first.samples());
		let frame_bytes = first.frame_size as u64;
		let duration_samples = reader
			.size()
			.map_or(0, |s| s.saturating_sub(data_start) / frame_bytes.max(1) * frame_samples);
		let mut stream = Stream::audio(StreamId(0), rate, first.channels().max(1), CodecId::new("dts"));
		stream.duration = Some(Time::new(duration_samples, time_base));
		let mut streams = StreamSet::default();
		streams.add(stream);
		Ok(Self {
			reader,
			metadata: Metadata::default(),
			streams,
			data_start,
			next_sample: 0,
			frame_bytes,
			frame_samples,
			duration_samples,
			time_base,
		})
	}

	/// Skips past the current byte to the next frame header. `false` at
	/// end of data.
	fn resync(&mut self) -> Result<bool> {
		self.reader.consume(1);
		loop {
			let buf = self.reader.fill(MAX_FRAME)?;
			if buf.len() < 16 {
				return Ok(false);
			}
			match (0..buf.len() - 15).find(|&i| FrameHeader::parse(&buf[i..]).is_some()) {
				Some(i) => {
					self.reader.consume(i);
					return Ok(true);
				}
				None => {
					let n = buf.len() - 15;
					self.reader.consume(n);
				}
			}
		}
	}
}

impl Demuxer for DtsDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			let buf = self.reader.fill(MAX_FRAME)?;
			if buf.len() < 16 {
				return Ok(None);
			}
			let Some(h) = FrameHeader::parse(buf) else {
				if !self.resync()? {
					return Ok(None);
				}
				continue;
			};
			if h.frame_size > buf.len() {
				// Truncated final frame.
				return Ok(None);
			}
			let data = buf[..h.frame_size].to_vec();
			self.reader.consume(h.frame_size);
			let samples = u64::from(h.samples());
			let pts = Time::new(self.next_sample, self.time_base);
			self.next_sample += samples;
			return Ok(Some(Packet {
				stream_id: StreamId(0),
				data,
				pts: Some(pts),
				dts: Some(pts),
				duration: Some(Time::new(samples, self.time_base)),
				keyframe: true,
			}));
		}
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("invalid seek time"));
		}
		let rate = f64::from(self.time_base.den);
		let target = ((time * rate) as u64).min(self.duration_samples);
		let index = target / self.frame_samples.max(1);
		self.reader.seek(self.data_start + index * self.frame_bytes)?;
		if FrameHeader::parse(self.reader.fill(MAX_FRAME)?).is_none() {
			self.resync()?;
		}
		self.next_sample = index * self.frame_samples;
		Ok(())
	}

	fn duration(&self) -> Time {
		Time::new(self.duration_samples, self.time_base)
	}

	fn metadata(&self) -> &Metadata {
		&self.metadata
	}

	fn streams(&self) -> &StreamSet {
		&self.streams
	}
}
