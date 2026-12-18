//! MPEG program stream demuxer: DVD-Video `.vob`, SVCD/VCD and other
//! `.mpg`/`.mpeg`/`.m2p` files (ISO/IEC 13818-1 §2.5, and the MPEG-1
//! system stream of 11172-1).
//!
//! The stream is a sequence of packs (`00 00 01 BA`), each with PES
//! packets. Streams are told apart by PES stream id and, for DVD private
//! stream 1 (`0xBD`), by the first payload byte:
//!
//! | id | content | codec |
//! |----|---------|-------|
//! | `E0`–`EF` | MPEG-1/2 video | `mpeg1video` / `mpeg2video` |
//! | `C0`–`DF` | MPEG audio | `mp1` / `mp2` / `mp3` |
//! | `BD` `80`–`87` | AC-3 (DVD) | `ac3` |
//! | `BD` `A0`–`A7` | 16-bit LPCM (DVD) | `pcm_s16be` |
//!
//! DVD subpictures, DTS, 20/24-bit LPCM and navigation packets are
//! skipped. Opening reads up to [`PROBE_BYTES`] to find the streams and
//! their parameters; the duration comes from the timestamps at the end of
//! the file. Packets: one per video access unit (a frame or a field pair),
//! one per audio frame, with the PES timestamps (90 kHz, unwrapped past 33
//! bits) placed as FFmpeg's parsers place them.
//!
//! Seeking bisects the file on the reference stream's timestamps (video
//! if there is any), then backs up to a video PES that starts a GOP.
//!
//! FFmpeg: `libavformat/mpeg.c`.

use std::collections::VecDeque;

use super::video::{AccessUnit, VideoFramer, find_start};
use crate::container::mpegts::es::{self, Framing};
use crate::container::mpegts::packet::Unwrap;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::{BufferedReader, Io};
use crate::message::{Message, Result};

pub const TIME_BASE: TimeBase = TimeBase::new(1, 90_000);
/// Bytes read while looking for the streams.
pub const PROBE_BYTES: u64 = 4 << 20;
/// Bytes from the end scanned for the last timestamps.
const TAIL_BYTES: u64 = 1 << 20;
/// Bytes per bisection step.
const SEEK_WINDOW: u64 = 128 << 10;
/// Largest buffered elementary stream data per stream.
const MAX_BUFFER: usize = 8 << 20;

/// Which elementary stream a PES belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Key {
	pub(crate) stream_id: u8,
	/// First payload byte of private stream 1 (0 otherwise).
	pub(crate) sub: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
	Video,
	MpegAudio,
	Ac3,
	Lpcm,
	/// DVD subpictures (private stream 1, sub-ids 0x20 to 0x3F).
	DvdSub,
}

/// What one PES carries, after its header.
pub(crate) struct PesInfo {
	pub(crate) key: Key,
	pub(crate) pts: Option<u64>,
	pub(crate) dts: Option<u64>,
	/// Payload range in the PES packet.
	pub(crate) payload: std::ops::Range<usize>,
}

struct Es {
	key: Key,
	kind: Kind,
	/// Output stream index once created.
	stream: Option<usize>,
	ready: Option<Stream>,
	video: VideoFramer,
	audio: AudioFramer,
	unwrap: Unwrap,
	/// LPCM: bytes per second, for durations.
	lpcm_rate: u64,
}

/// Frames MPEG audio and AC-3 from PES payloads (as the TS demuxer does).
#[derive(Default)]
struct AudioFramer {
	buf: Vec<u8>,
	start: u64,
	stamps: VecDeque<(u64, u64)>,
	next_pts: Option<u64>,
}

impl AudioFramer {
	fn push(
		&mut self,
		framing: Framing,
		data: &[u8],
		pts: Option<u64>,
		out: &mut Vec<(Packet, es::AudioFrame)>,
	) {
		let at = self.start + self.buf.len() as u64;
		if let Some(pts) = pts {
			self.stamps.push_back((at, pts));
		}
		self.buf.extend_from_slice(data);
		let mut used = 0usize;
		loop {
			let rest = &self.buf[used..];
			if rest.len() < 7 {
				break;
			}
			let frame = match es::audio_frame(framing, rest) {
				Some(f) if f.len > 0 && f.len <= rest.len() => f,
				Some(f) if f.len > 0 => break,
				_ if rest.len() < 64 => break,
				_ => {
					let sync = if framing == Framing::Ac3 { 0x0B } else { 0xFF };
					used += rest[1..].iter().position(|&b| b == sync).map_or(rest.len(), |p| p + 1);
					continue;
				}
			};
			let offset = self.start + used as u64;
			let mut stamp = None;
			while self.stamps.front().is_some_and(|&(o, _)| o <= offset) {
				stamp = self.stamps.pop_front().map(|(_, t)| t);
			}
			let duration = u64::from(frame.samples) * 90_000 / u64::from(frame.sample_rate.max(1));
			let pts = stamp.or(self.next_pts);
			self.next_pts = pts.map(|t| t + duration);
			let mut packet = Packet::new(StreamId(0), rest[..frame.len].to_vec());
			packet.pts = pts.map(|t| Time::new(t, TIME_BASE));
			packet.dts = packet.pts;
			packet.duration = Some(Time::new(duration, TIME_BASE));
			packet.keyframe = true;
			used += frame.len;
			out.push((packet, frame));
		}
		self.buf.drain(..used.min(self.buf.len()));
		self.start += used as u64;
		if self.buf.len() > MAX_BUFFER {
			self.start += self.buf.len() as u64;
			self.buf.clear();
		}
	}

	fn reset(&mut self) {
		*self = Self::default();
	}
}

pub struct PsDemuxer {
	reader: BufferedReader,
	es: Vec<Es>,
	streams: StreamSet,
	out: VecDeque<(usize, Packet)>,
	metadata: Metadata,
	duration: Time,
	/// Stream index used for seeking and duration.
	reference: Option<usize>,
	probing: bool,
	eof: bool,
}

impl PsDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut demuxer = Self {
			reader: BufferedReader::with_capacity(io, 64 << 10),
			es: Vec::new(),
			streams: StreamSet::default(),
			out: VecDeque::new(),
			metadata: Metadata::default(),
			duration: Time::zero(TIME_BASE),
			reference: None,
			probing: true,
			eof: false,
		};
		let start = demuxer.reader.position();
		while demuxer.reader.position() - start < PROBE_BYTES && !demuxer.all_ready() {
			if !demuxer.step()? {
				demuxer.finish_all();
				break;
			}
		}
		demuxer.probing = false;
		for i in 0..demuxer.es.len() {
			let Some(mut stream) = demuxer.es[i].ready.take() else { continue };
			stream.id = StreamId(demuxer.streams.streams.len());
			demuxer.es[i].stream = Some(stream.id.0);
			demuxer.streams.add(stream);
		}
		if demuxer.streams.streams.is_empty() {
			return Err(Message::Container("mpeg-ps: no supported streams found"));
		}
		demuxer.reference = demuxer
			.es
			.iter()
			.position(|e| e.stream.is_some() && e.kind == Kind::Video)
			.or_else(|| demuxer.es.iter().position(|e| e.stream.is_some()));
		demuxer.compute_duration()?;
		Ok(demuxer)
	}

	fn all_ready(&self) -> bool {
		// Wait for a few packs past the first PES of every stream: DVDs
		// interleave audio a little behind the video.
		!self.es.is_empty()
			&& self.es.iter().all(|e| e.ready.is_some())
			&& self.reader.position() > 256 << 10
	}

	/// Reads and handles one pack-layer item. `false` at the end of input.
	fn step(&mut self) -> Result<bool> {
		let head = self.reader.fill(16)?;
		if head.len() < 4 {
			return Ok(false);
		}
		if head[..3] != [0, 0, 1] || head[3] < 0xB9 {
			// Resynchronise on the next system start code.
			let buf = self.reader.fill(64 << 10)?;
			let mut at = 1;
			let skip = loop {
				match find_start(buf, at) {
					Some(i) if buf.get(i + 3).is_some_and(|&c| c >= 0xB9) => break i,
					Some(i) => at = i + 1,
					None => break buf.len().saturating_sub(3).max(1),
				}
			};
			self.reader.consume(skip);
			return Ok(true);
		}
		match head[3] {
			0xB9 => {
				self.reader.consume(4);
				Ok(true)
			}
			0xBA => {
				let len = if head.len() >= 14 && head[4] & 0xC0 == 0x40 {
					14 + usize::from(head[13] & 7)
				} else {
					12
				};
				self.reader.consume(len);
				Ok(true)
			}
			_ => {
				if head.len() < 6 {
					return Ok(false);
				}
				let len = 6 + usize::from(u16::from_be_bytes([head[4], head[5]]));
				// A PES cut off by the end of the file ends the stream.
				let Ok(pes) = self.reader.read_vec(len) else { return Ok(false) };
				self.pes(&pes);
				Ok(true)
			}
		}
	}

	fn pes(&mut self, pes: &[u8]) {
		let Some(info) = parse_pes(pes) else { return };
		let kind = match info.key.stream_id {
			0xE0..=0xEF => Kind::Video,
			0xC0..=0xDF => Kind::MpegAudio,
			0xBD => match info.key.sub {
				0x80..=0x87 => Kind::Ac3,
				0xA0..=0xA7 => Kind::Lpcm,
				0x20..=0x3F => Kind::DvdSub,
				_ => return,
			},
			_ => return,
		};
		let i = match self.es.iter().position(|e| e.key == info.key) {
			Some(i) => i,
			None if self.probing => {
				self.es.push(Es {
					key: info.key,
					kind,
					stream: None,
					ready: None,
					video: VideoFramer::new(),
					audio: AudioFramer::default(),
					unwrap: Unwrap::default(),
					lpcm_rate: 0,
				});
				self.es.len() - 1
			}
			None => return,
		};
		let e = &mut self.es[i];
		let pts = info.pts.map(|t| e.unwrap.apply(t));
		let dts = info.dts.map(|t| e.unwrap.apply(t));
		let mut payload = &pes[info.payload];
		match kind {
			Kind::Video => {
				let mut units = Vec::new();
				e.video.push(payload, pts, dts, &mut units);
				self.video_units(i, units);
			}
			Kind::MpegAudio | Kind::Ac3 => {
				let framing = if kind == Kind::Ac3 {
					// Sub-stream id, frame count, first access unit pointer.
					payload = payload.get(4..).unwrap_or(&[]);
					Framing::Ac3
				} else {
					Framing::MpegAudio
				};
				let mut frames = Vec::new();
				e.audio.push(framing, payload, pts, &mut frames);
				for (packet, frame) in frames {
					if e.ready.is_none() {
						let mut s = Stream::audio(
							StreamId(0),
							frame.sample_rate,
							frame.channels,
							CodecId::new(frame.codec),
						);
						s.time_base = TIME_BASE;
						s.parameters.bitrate = frame.bitrate;
						e.ready = Some(s);
					}
					self.out.push_back((i, packet));
				}
			}
			Kind::Lpcm => self.lpcm(i, payload, pts),
			Kind::DvdSub => {
				// The sub-stream byte, then a piece of an SPU (the decoder
				// joins SPUs split over several PES packets).
				let Some(data) = payload.get(1..).filter(|d| !d.is_empty()) else { return };
				if e.ready.is_none() {
					let mut s = Stream::subtitle(StreamId(0), CodecId::new("dvd_subtitle"));
					s.time_base = TIME_BASE;
					e.ready = Some(s);
				}
				let mut packet = Packet::new(StreamId(0), data.to_vec());
				packet.pts = pts.map(|t| Time::new(t, TIME_BASE));
				packet.dts = packet.pts;
				packet.keyframe = true;
				self.out.push_back((i, packet));
			}
		}
	}

	fn video_units(&mut self, i: usize, units: Vec<AccessUnit>) {
		let e = &mut self.es[i];
		if e.ready.is_none() {
			if let Some(seq) = &e.video.sequence {
				let codec = if e.video.mpeg2 { "mpeg2video" } else { "mpeg1video" };
				let format = match seq.chroma_format {
					crate::codecs::mpeg2::ChromaFormat::Yuv420 => "yuv420p",
					crate::codecs::mpeg2::ChromaFormat::Yuv422 => "yuv422p",
					crate::codecs::mpeg2::ChromaFormat::Yuv444 => "yuv444p",
				};
				// The sequence extension follows its header immediately;
				// wait for the first picture so `mpeg2` is settled.
				if !units.is_empty() {
					let mut s =
						Stream::video(StreamId(0), seq.width, seq.height, format, CodecId::new(codec));
					s.time_base = TIME_BASE;
					s.parameters.bitrate = (seq.bit_rate > 0).then_some(seq.bit_rate);
					e.ready = Some(s);
				}
			}
		}
		for unit in units {
			let mut packet = Packet::new(StreamId(0), unit.data);
			packet.pts = unit.pts.map(|t| Time::new(t, TIME_BASE));
			packet.dts = unit.dts.map(|t| Time::new(t, TIME_BASE));
			packet.keyframe = unit.keyframe;
			self.out.push_back((i, packet));
		}
	}

	/// DVD LPCM: 3 header bytes after the 4-byte sub-stream header give
	/// the format (DVD-Video spec, "Audio pack"); only 16-bit samples are
	/// passed on (as big-endian PCM, which they are).
	fn lpcm(&mut self, i: usize, payload: &[u8], pts: Option<u64>) {
		let Some(&[_, _, _, _, _, format, _]) =
			payload.get(..7).and_then(|h| <&[u8; 7]>::try_from(h).ok())
		else {
			return;
		};
		let bits = match format >> 6 {
			0 => 16,
			_ => return,
		};
		let rate = if (format >> 4) & 3 == 1 { 96_000 } else { 48_000 };
		let channels = (format & 7) + 1;
		let data = &payload[7..];
		let e = &mut self.es[i];
		if e.ready.is_none() {
			let mut s = Stream::audio(StreamId(0), rate, channels, CodecId::new("pcm_s16be"));
			s.time_base = TIME_BASE;
			s.parameters.bits_per_sample = Some(bits);
			e.ready = Some(s);
			e.lpcm_rate = u64::from(rate) * u64::from(channels) * 2;
		}
		let frame_bytes = usize::from(channels) * 2;
		let data = &data[..data.len() - data.len() % frame_bytes];
		if data.is_empty() {
			return;
		}
		let mut packet = Packet::new(StreamId(0), data.to_vec());
		packet.pts = pts.map(|t| Time::new(t, TIME_BASE));
		packet.dts = packet.pts;
		packet.keyframe = true;
		if let Some(ticks) = (data.len() as u64 * 90_000).checked_div(e.lpcm_rate) {
			packet.duration = Some(Time::new(ticks, TIME_BASE));
		}
		self.out.push_back((i, packet));
	}

	fn finish_all(&mut self) {
		for i in 0..self.es.len() {
			if self.es[i].kind == Kind::Video {
				let mut units = Vec::new();
				self.es[i].video.finish(&mut units);
				self.video_units(i, units);
			}
		}
	}

	fn reset(&mut self) {
		self.out.clear();
		for e in &mut self.es {
			e.video.reset();
			e.audio.reset();
		}
		self.eof = false;
	}

	/// Duration from the reference stream's first timestamp (seen while
	/// probing) to its last (in the last [`TAIL_BYTES`]).
	fn compute_duration(&mut self) -> Result<()> {
		let Some(reference) = self.reference else { return Ok(()) };
		let first = self
			.out
			.iter()
			.filter(|(i, _)| *i == reference)
			.filter_map(|(_, p)| p.pts)
			.map(|t| t.ticks())
			.min();
		let Some(first) = first else { return Ok(()) };
		let Some(size) = self.reader.size() else { return Ok(()) };
		let position = self.reader.position();
		let key = self.es[reference].key;
		let from = size.saturating_sub(TAIL_BYTES);
		let last = self
			.scan(from, size - from)?
			.into_iter()
			.filter(|s| s.key == key)
			.filter_map(|s| s.pts)
			.max();
		self.reader.seek(position)?;
		if let Some(last) = last {
			// Unwrap the tail timestamp relative to the first.
			let mut unwrap = Unwrap::default();
			unwrap.apply(first);
			let last = unwrap.apply(last);
			self.duration = Time::new(last.saturating_sub(first), TIME_BASE);
		}
		Ok(())
	}

	/// The PES headers in `window` bytes from `pos`: their positions,
	/// keys, timestamps and whether a video PES starts a GOP.
	fn scan(&mut self, pos: u64, window: u64) -> Result<Vec<ScanHit>> {
		self.reader.seek(pos)?;
		let mut hits = Vec::new();
		let mut consumed = 0u64;
		while consumed < window {
			let buf = self.reader.fill(64 << 10)?;
			if buf.len() < 16 {
				break;
			}
			let mut at = 0;
			let mut last_complete = 0;
			while let Some(i) = find_start(buf, at) {
				let Some(&code) = buf.get(i + 3) else { break };
				if code < 0xBC {
					at = i + 1;
					continue;
				}
				let Some(len) =
					buf.get(i + 4..i + 6).map(|b| 6 + usize::from(u16::from_be_bytes([b[0], b[1]])))
				else {
					break;
				};
				let Some(pes) = buf.get(i..i + len) else { break };
				if let Some(info) = parse_pes(pes) {
					let payload = &pes[info.payload.clone()];
					let gop = info.key.stream_id & 0xF0 == 0xE0
						&& payload.windows(4).any(|w| w == [0, 0, 1, 0xB3] || w == [0, 0, 1, 0xB8]);
					hits.push(ScanHit {
						position: pos + consumed + i as u64,
						key: info.key,
						pts: info.pts,
						gop,
					});
				}
				at = i + len;
				last_complete = at;
			}
			let advance =
				if last_complete > 0 { last_complete } else { buf.len().saturating_sub(16).max(1) };
			self.reader.consume(advance);
			consumed += advance as u64;
		}
		Ok(hits)
	}
}

struct ScanHit {
	position: u64,
	key: Key,
	pts: Option<u64>,
	gop: bool,
}

/// Parses a PES header, MPEG-2 or MPEG-1 style.
pub(crate) fn parse_pes(pes: &[u8]) -> Option<PesInfo> {
	let stream_id = *pes.get(3)?;
	if matches!(stream_id, 0xBC | 0xBE | 0xBF) {
		return None;
	}
	let (pts, dts, mut at) = if pes.get(6)? & 0xC0 == 0x80 {
		let flags = pes.get(7)? >> 6;
		let header_len = usize::from(*pes.get(8)?);
		let fields = pes.get(9..9 + header_len)?;
		let (pts, dts) = match flags {
			2 => (timestamp(fields), None),
			3 => (timestamp(fields), fields.get(5..).and_then(timestamp)),
			_ => (None, None),
		};
		(pts, dts, 9 + header_len)
	} else {
		// MPEG-1: stuffing, optional STD buffer size, then timestamps.
		let mut at = 6;
		while pes.get(at) == Some(&0xFF) {
			at += 1;
		}
		if pes.get(at)? & 0xC0 == 0x40 {
			at += 2;
		}
		let b = *pes.get(at)?;
		match b >> 4 {
			2 => (timestamp(pes.get(at..)?), None, at + 5),
			3 => (timestamp(pes.get(at..)?), pes.get(at + 5..).and_then(timestamp), at + 10),
			_ if b == 0x0F => (None, None, at + 1),
			_ => return None,
		}
	};
	let sub = if stream_id == 0xBD {
		let s = *pes.get(at)?;
		// AC-3 and LPCM keep their sub-stream header in the payload; the
		// stream handlers skip it.
		s
	} else {
		0
	};
	if at > pes.len() {
		return None;
	}
	if stream_id == 0xBD
		&& !(0x80..=0x87).contains(&sub)
		&& !(0xA0..=0xA7).contains(&sub)
		&& !(0x20..=0x3F).contains(&sub)
	{
		at = pes.len();
	}
	Some(PesInfo { key: Key { stream_id, sub }, pts, dts, payload: at..pes.len() })
}

/// A 33-bit PES timestamp (5 bytes with marker bits).
fn timestamp(b: &[u8]) -> Option<u64> {
	if b.len() < 5 || b[0] & 1 == 0 || b[2] & 1 == 0 || b[4] & 1 == 0 {
		return None;
	}
	Some(
		(u64::from(b[0] >> 1) & 7) << 30
			| u64::from(b[1]) << 22
			| u64::from(b[2] >> 1) << 15
			| u64::from(b[3]) << 7
			| u64::from(b[4] >> 1),
	)
}

impl Demuxer for PsDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			while let Some((i, mut packet)) = self.out.pop_front() {
				if let Some(s) = self.es[i].stream {
					packet.stream_id = StreamId(s);
					return Ok(Some(packet));
				}
			}
			if self.eof {
				return Ok(None);
			}
			for _ in 0..32 {
				if !self.step()? {
					self.finish_all();
					self.eof = true;
					break;
				}
				if !self.out.is_empty() {
					break;
				}
			}
		}
	}

	/// Lands on the last GOP start of the reference (video) stream at or
	/// before `time` seconds (the timestamps [`read`](Demuxer::read) gives).
	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("invalid seek time"));
		}
		let size = self.reader.size().ok_or(Message::Other("mpeg-ps: input is not seekable"))?;
		let Some(reference) = self.reference else {
			return Err(Message::Other("mpeg-ps: nothing to seek"));
		};
		let key = self.es[reference].key;
		let video = self.es[reference].kind == Kind::Video;
		let target = (time * 90_000.0) as u64;
		let first_pts = |hits: &[ScanHit]| hits.iter().find(|h| h.key == key).and_then(|h| h.pts);

		let (mut lo, mut hi) = (0u64, size);
		while hi - lo > SEEK_WINDOW {
			let mid = lo + (hi - lo) / 2;
			match first_pts(&self.scan(mid, SEEK_WINDOW)?) {
				Some(t) if t <= target => lo = mid,
				_ => hi = mid,
			}
		}
		let mut from = lo;
		let position = loop {
			let hit = self
				.scan(from, SEEK_WINDOW + (lo - from))?
				.into_iter()
				.filter(|h| h.key == key && (!video || h.gop))
				.rfind(|h| h.pts.is_none_or(|t| t <= target))
				.map(|h| h.position);
			match hit {
				Some(at) => break at,
				None if from == 0 => break 0,
				None => from = from.saturating_sub(4 * SEEK_WINDOW),
			}
		};
		self.reset();
		self.reader.seek(position)?;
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
