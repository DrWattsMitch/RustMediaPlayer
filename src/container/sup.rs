//! Blu-ray PGS subtitle files (`.sup`, FFmpeg's `sup` demuxer): segments
//! each behind a 10-byte `PG` header with a 90 kHz presentation and decode
//! timestamp. One packet per segment; the PGS decoder assembles display
//! sets (see [`crate::codecs::subtitle::pgs`]).

use crate::core::{
	CodecId, Demuxer, Hint, Metadata, Muxer, Packet, Parameters, Probe, Stream, StreamId, StreamKind,
	StreamSet, Time, TimeBase,
};
use crate::io::{BufferedReader, Io};
use crate::message::{Message, Result};

const TIME_BASE: TimeBase = TimeBase::new(1, 90_000);
const HEADER: usize = 13;

pub struct SupDemuxer {
	reader: BufferedReader,
	streams: StreamSet,
	metadata: Metadata,
	duration: Time,
}

impl SupDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut reader = BufferedReader::new(io);
		if !SupProbe::demuxer_matches(reader.fill(HEADER)?) {
			return Err(Message::Container("sup: not a PGS subtitle file"));
		}
		let stream = Stream {
			id: StreamId(0),
			kind: StreamKind::Subtitle,
			time_base: TIME_BASE,
			duration: None,
			parameters: Parameters {
				codec: CodecId::new("hdmv_pgs_subtitle"),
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
			},
			metadata: Default::default(),
		};
		let mut streams = StreamSet::default();
		streams.add(stream);
		Ok(Self { reader, streams, metadata: Metadata::default(), duration: Time::zero(TIME_BASE) })
	}
}

impl Demuxer for SupDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		let head = self.reader.fill(HEADER)?;
		if head.len() < HEADER {
			return Ok(None);
		}
		if &head[..2] != b"PG" {
			return Err(Message::Container("sup: lost segment sync"));
		}
		let pts = u64::from(u32::from_be_bytes([head[2], head[3], head[4], head[5]]));
		let dts = u64::from(u32::from_be_bytes([head[6], head[7], head[8], head[9]]));
		let len = usize::from(u16::from_be_bytes([head[11], head[12]]));
		self.reader.consume(10);
		// The packet is the segment itself: type, length, data.
		let Ok(segment) = self.reader.read_vec(3 + len) else { return Ok(None) };
		let mut packet = Packet::new(StreamId(0), segment);
		packet.pts = Some(Time::new(pts, TIME_BASE));
		packet.dts = Some(Time::new(if dts == 0 { pts } else { dts }, TIME_BASE));
		packet.keyframe = true;
		Ok(Some(packet))
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		if time.is_finite() && time <= 0.0 {
			return self.reader.seek(0);
		}
		Err(Message::Other("sup: seeking is only supported to the start"))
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

pub struct SupProbe;

impl Probe for SupProbe {
	/// `PG`, two timestamps, then a known segment type.
	fn demuxer_matches(data: &[u8]) -> bool {
		data.len() >= HEADER && &data[..2] == b"PG" && matches!(data[10], 0x14..=0x17 | 0x80)
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(SupDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("sup output is not supported"))
	}
}
