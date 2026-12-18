use super::probe::{major_sync_at, unit_length};
use crate::codecs::mlp::header::SYNC_MLP;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::{BufferedReader, Io};
use crate::message::{Message, Result};

/// The 12-bit length field caps an access unit at 8 KiB.
const MAX_UNIT: usize = 0x1000 * 2;
/// How far to look for the first major sync.
const MAX_SYNC_SEARCH: u64 = 1 << 20;
/// Access units read up front to estimate the bitrate (duration, seeks).
const ESTIMATE_UNITS: usize = 256;

pub struct MlpDemuxer {
	reader: BufferedReader,
	metadata: Metadata,
	streams: StreamSet,
	data_start: u64,
	next_sample: u64,
	unit_samples: u64,
	/// Average access-unit size in bytes over the first units.
	avg_unit_bytes: f64,
	duration_samples: u64,
	time_base: TimeBase,
}

impl MlpDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut reader = BufferedReader::new(io);
		let start = reader.position();
		let first = loop {
			if reader.position() - start > MAX_SYNC_SEARCH {
				return Err(Message::Container("no MLP/TrueHD major sync found"));
			}
			let buf = reader.fill(4 * MAX_UNIT)?;
			if buf.len() < 32 {
				return Err(Message::Container("no MLP/TrueHD major sync found"));
			}
			match (0..buf.len() - 31).find(|&i| major_sync_at(buf, i).is_some()) {
				Some(i) => {
					reader.consume(i);
					break major_sync_at(reader.fill(MAX_UNIT)?, 0)
						.ok_or(Message::Container("invalid major sync"))?;
				}
				None => {
					let n = buf.len() - 31;
					reader.consume(n);
				}
			}
		};
		let data_start = reader.position();
		let rate = first.group1_samplerate;
		if rate == 0 {
			return Err(Message::Container("MLP/TrueHD: unknown sample rate"));
		}
		let time_base = TimeBase::new(1, rate);
		let unit_samples = u64::from(first.access_unit_size);

		// Bitrate estimate from the first units (TrueHD is VBR).
		let buf = reader.fill(ESTIMATE_UNITS * 1024)?;
		let (mut at, mut units) = (0, 0usize);
		while units < ESTIMATE_UNITS && at + 4 <= buf.len() {
			let len = unit_length(&buf[at..]);
			if len < 4 || at + len > buf.len() {
				break;
			}
			at += len;
			units += 1;
		}
		let avg_unit_bytes = if units > 0 { at as f64 / units as f64 } else { 1.0 };
		let duration_samples = reader.size().map_or(0, |s| {
			let units = s.saturating_sub(data_start) as f64 / avg_unit_bytes;
			units.round() as u64 * unit_samples
		});

		let layout = first.stream_layout();
		let codec = if first.stream_type == SYNC_MLP { "mlp" } else { "truehd" };
		let mut stream =
			Stream::audio(StreamId(0), rate, layout.count_ones().max(1) as u8, CodecId::new(codec));
		stream.duration = Some(Time::new(duration_samples, time_base));
		let mut streams = StreamSet::default();
		streams.add(stream);
		Ok(Self {
			reader,
			metadata: Metadata::default(),
			streams,
			data_start,
			next_sample: 0,
			unit_samples,
			avg_unit_bytes,
			duration_samples,
			time_base,
		})
	}

	/// Moves to the next access unit with a major sync at or after the
	/// current position. `false` at end of data.
	fn find_major_sync(&mut self) -> Result<bool> {
		loop {
			let buf = self.reader.fill(2 * MAX_UNIT)?;
			if buf.len() < 32 {
				return Ok(false);
			}
			match (0..buf.len() - 31).find(|&i| major_sync_at(buf, i).is_some()) {
				Some(i) => {
					self.reader.consume(i);
					return Ok(true);
				}
				None => {
					let n = buf.len() - 31;
					self.reader.consume(n);
				}
			}
		}
	}
}

impl Demuxer for MlpDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			let buf = self.reader.fill(MAX_UNIT)?;
			if buf.len() < 4 {
				return Ok(None);
			}
			let len = unit_length(buf);
			if len < 4 {
				// Lost sync: carry on from the next major sync.
				self.reader.consume(1);
				if !self.find_major_sync()? {
					return Ok(None);
				}
				continue;
			}
			if len > buf.len() {
				// Truncated final unit.
				return Ok(None);
			}
			let keyframe = major_sync_at(buf, 0).is_some();
			let data = buf[..len].to_vec();
			self.reader.consume(len);
			let pts = Time::new(self.next_sample, self.time_base);
			self.next_sample += self.unit_samples;
			return Ok(Some(Packet {
				stream_id: StreamId(0),
				data,
				pts: Some(pts),
				dts: Some(pts),
				duration: Some(Time::new(self.unit_samples, self.time_base)),
				keyframe,
			}));
		}
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("invalid seek time"));
		}
		let rate = f64::from(self.time_base.den);
		let target = ((time * rate) as u64).min(self.duration_samples);
		let unit = target / self.unit_samples.max(1);
		let pos = self.data_start + (unit as f64 * self.avg_unit_bytes) as u64;
		self.reader.seek(pos)?;
		self.find_major_sync()?;
		// Timestamps after a seek are estimated from the byte position.
		let at = self.reader.position().saturating_sub(self.data_start);
		self.next_sample = (at as f64 / self.avg_unit_bytes).round() as u64 * self.unit_samples;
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
