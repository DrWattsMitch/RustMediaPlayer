//! FLV demuxing (FFmpeg's `flvdec.c`).
//!
//! An FLV file is a 9-byte header followed by tags, each an 11-byte tag
//! header (type, 24-bit size, 32-bit millisecond timestamp, stream ID),
//! the tag body, and the 32-bit size of the tag just read. The file names
//! no codecs up front: the header only says whether audio and video are
//! present, and each audio or video tag starts with a flags byte naming
//! its codec. So the demuxer reads tags at open until it has seen every
//! stream the header announces (and each codec's configuration record,
//! where it has one), queueing the packets it read on the way.
//!
//! The `onMetaData` script tag gives the duration, the picture size and,
//! when the muxer wrote it, a keyframe index (`keyframes.times` /
//! `keyframes.filepositions`) used for seeking. Without one, the first
//! seek scans the tag headers once to build an index.
//!
//! MP3 is re-cut into whole frames (some Flash muxers split frames across
//! tags), as FFmpeg's parser does.
//!
//! Every size read from the file is checked against the tag it is in, and
//! a tag whose trailing size does not match is treated as corruption: the
//! reader resyncs on the next plausible tag header, as FFmpeg does.

use std::collections::VecDeque;

use super::amf::{self, Value};
use crate::Message;
use crate::container::mpegts::es::{Framing, audio_frame};
use crate::container::reframe::{EsFormat, Reframer};
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::Io;
use crate::message::Result;

const TAG_AUDIO: u8 = 8;
const TAG_VIDEO: u8 = 9;
const TAG_SCRIPT: u8 = 18;
/// Header flags: the file has audio / video.
const HAS_AUDIO: u8 = 0x04;
const HAS_VIDEO: u8 = 0x01;
/// Tags read at open while looking for the streams the header announces.
const PROBE_TAGS: usize = 512;
/// Bytes read at open for the same purpose.
const PROBE_BYTES: u64 = 8 << 20;
/// Largest script tag parsed (keyframe indexes of long files are big).
const MAX_SCRIPT: u32 = 8 << 20;
/// Bytes searched for a valid tag after corruption.
const MAX_RESYNC: u64 = 4 << 20;
/// Index entries kept.
const MAX_INDEX: usize = 1 << 24;
/// FFmpeg drops timestamps whose composition offset exceeds 15 minutes.
const MAX_CTS_MS: i64 = 15 * 60 * 1000;
const MILLIS: TimeBase = TimeBase::new(1, 1000);

/// Which of the (at most) two streams a tag belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
	Audio = 0,
	Video = 1,
}

/// A tag header and where its body is.
#[derive(Debug, Clone, Copy)]
struct TagHeader {
	kind: u8,
	size: u32,
	/// Milliseconds.
	ts: u32,
	/// Position of the tag header.
	pos: u64,
}

impl TagHeader {
	fn body(&self) -> u64 {
		self.pos + 11
	}

	/// Position of the next tag header (after the trailing size).
	fn next(&self) -> u64 {
		self.pos + 11 + u64::from(self.size) + 4
	}
}

/// What one audio or video tag body holds.
#[derive(Debug, Clone, PartialEq)]
enum Body<'a> {
	Audio(AudioTag<'a>),
	Video(VideoTag<'a>),
	/// Command frames, sequence ends and anything else with no data.
	Skip,
}

#[derive(Debug, Clone, PartialEq)]
struct AudioTag<'a> {
	codec: &'static str,
	sample_rate: u32,
	channels: u8,
	bits: u8,
	/// An AAC `AudioSpecificConfig` rather than a frame.
	config: bool,
	data: &'a [u8],
}

#[derive(Debug, Clone, PartialEq)]
struct VideoTag<'a> {
	codec: &'static str,
	keyframe: bool,
	/// A decoder configuration record (`avcC`, `hvcC`, ...) rather than a
	/// frame. For VP6 this is the one-byte size adjustment instead, which
	/// FFmpeg keeps as extradata (and which also precedes every frame).
	config: bool,
	/// Composition time offset in milliseconds.
	cts: i32,
	data: &'a [u8],
}

fn be24(b: &[u8]) -> u32 {
	u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2])
}

fn parse_audio(body: &[u8]) -> Option<Body<'_>> {
	let (&flags, rest) = body.split_first()?;
	let mut sample_rate = 44100u32 << ((flags >> 2) & 3) >> 3;
	let mut channels = (flags & 1) + 1;
	let bits = if flags & 2 != 0 { 16 } else { 8 };
	let codec = match flags >> 4 {
		0 | 3 => {
			if bits == 8 {
				"pcm_u8"
			} else {
				"pcm_s16le"
			}
		}
		1 => "adpcm_swf",
		2 => "mp3",
		4 => {
			(sample_rate, channels) = (16000, 1);
			"nellymoser"
		}
		5 => {
			(sample_rate, channels) = (8000, 1);
			"nellymoser"
		}
		6 => "nellymoser",
		7 => {
			sample_rate = 8000;
			"pcm_alaw"
		}
		8 => {
			sample_rate = 8000;
			"pcm_mulaw"
		}
		10 => {
			let (&packet_type, data) = rest.split_first()?;
			return Some(Body::Audio(AudioTag {
				codec: "aac",
				sample_rate,
				channels,
				bits,
				config: packet_type == 0,
				data,
			}));
		}
		11 => {
			(sample_rate, channels) = (16000, 1);
			"speex"
		}
		14 => {
			sample_rate = 8000;
			"mp3"
		}
		_ => return None,
	};
	Some(Body::Audio(AudioTag { codec, sample_rate, channels, bits, config: false, data: rest }))
}

fn parse_video(body: &[u8]) -> Option<Body<'_>> {
	let (&flags, mut rest) = body.split_first()?;
	let frame_type = (flags >> 4) & 7;
	// Video info / command frames carry no picture.
	if frame_type == 5 {
		return Some(Body::Skip);
	}
	let keyframe = frame_type == 1;
	if flags & 0x80 != 0 {
		// Enhanced FLV: a FourCC names the codec and the low bits of the
		// flags give the packet type.
		let fourcc = rest.get(..4)?;
		rest = &rest[4..];
		let codec = match fourcc {
			b"hvc1" => "hevc",
			b"av01" => "av1",
			b"vp09" => "vp9",
			_ => return None,
		};
		let mut cts = 0;
		let config = match flags & 0x0F {
			0 => true,
			1 => {
				if codec == "hevc" {
					cts = signed24(rest.get(..3)?);
					rest = &rest[3..];
				}
				false
			}
			3 => false,
			_ => return Some(Body::Skip),
		};
		return Some(Body::Video(VideoTag { codec, keyframe, config, cts, data: rest }));
	}
	let codec = match flags & 0x0F {
		2 => "flv1",
		3 => "flashsv",
		4 => "vp6f",
		5 => "vp6a",
		6 => "flashsv2",
		7 => "h264",
		9 => "mpeg4",
		_ => return None,
	};
	match codec {
		"h264" | "mpeg4" => {
			let head = rest.get(..4)?;
			let packet_type = head[0];
			if packet_type == 2 {
				return Some(Body::Skip);
			}
			let cts = signed24(&head[1..4]);
			Some(Body::Video(VideoTag {
				codec,
				keyframe,
				config: packet_type == 0,
				cts,
				data: &rest[4..],
			}))
		}
		_ => Some(Body::Video(VideoTag { codec, keyframe, config: false, cts: 0, data: rest })),
	}
}

fn signed24(b: &[u8]) -> i32 {
	((be24(b) << 8) as i32) >> 8
}

fn parse_body(kind: u8, body: &[u8]) -> Option<Body<'_>> {
	match kind {
		TAG_AUDIO => parse_audio(body),
		TAG_VIDEO => parse_video(body),
		_ => None,
	}
}

/// Per-stream state.
struct Track {
	stream_id: StreamId,
	codec: &'static str,
	/// MP3 cut into whole frames, with the sample rate and the next
	/// frame's timestamp in samples.
	reframe: Option<Reframe>,
}

struct Reframe {
	reframer: Reframer,
	sample_rate: u32,
	next_sample: Option<u64>,
}

/// Values taken from `onMetaData`.
#[derive(Default)]
struct ScriptInfo {
	duration: Option<f64>,
	width: Option<u32>,
	height: Option<u32>,
	/// `(milliseconds, file position)` of keyframes.
	keyframes: Vec<(u64, u64)>,
}

pub struct FlvDemuxer {
	io: Box<dyn Io>,
	metadata: Metadata,
	streams: StreamSet,
	tracks: [Option<Track>; 2],
	/// Position of the first tag.
	data_start: u64,
	/// Position of the next tag header to read.
	pos: u64,
	/// Where the reader is, to avoid seeking for every tag.
	io_pos: u64,
	file_size: Option<u64>,
	/// Packets read ahead (at open) or reframed audio.
	queue: VecDeque<Packet>,
	/// `(milliseconds, tag position)` of seek points, sorted by time.
	index: Vec<(u64, u64)>,
	/// `true` once `index` came from the metadata or a full scan.
	index_ready: bool,
	duration_ms: Option<u64>,
	eof: bool,
}

impl FlvDemuxer {
	pub fn new(mut io: Box<dyn Io>) -> Result<Self> {
		let mut head = [0u8; 9];
		read_exact(&mut *io, &mut head)?;
		if !super::FlvProbe::matches(&head) {
			return Err(Message::Container("not an FLV file"));
		}
		let flags = head[4];
		let offset = u64::from(u32::from_be_bytes([head[5], head[6], head[7], head[8]]));
		let file_size = io.size().ok();
		// The first tag follows the header and a zero "previous tag size".
		let data_start = offset + 4;
		let mut demuxer = Self {
			io,
			metadata: Metadata::default(),
			streams: StreamSet::default(),
			tracks: [None, None],
			data_start,
			pos: data_start,
			io_pos: 9,
			file_size,
			queue: VecDeque::new(),
			index: Vec::new(),
			index_ready: false,
			duration_ms: None,
			eof: false,
		};
		demuxer.discover(flags)?;
		if demuxer.streams.streams.is_empty() {
			return Err(Message::Container("flv: no supported streams"));
		}
		if demuxer.duration_ms.is_none() {
			demuxer.duration_ms = demuxer.last_timestamp();
		}
		if let Some(ms) = demuxer.duration_ms {
			for stream in &mut demuxer.streams.streams {
				stream.duration = Time::new(ms, MILLIS).rescale(stream.time_base);
			}
		}
		Ok(demuxer)
	}

	/// Reads tags until every stream the header announces has appeared,
	/// keeping the packets read.
	fn discover(&mut self, header_flags: u8) -> Result<()> {
		let mut want_audio = header_flags & HAS_AUDIO != 0;
		let mut want_video = header_flags & HAS_VIDEO != 0;
		// Some muxers leave both flags clear; FFmpeg then creates streams
		// as tags appear, so look for both.
		if !want_audio && !want_video {
			(want_audio, want_video) = (true, true);
		}
		let start = self.pos;
		let mut script = ScriptInfo::default();
		for _ in 0..PROBE_TAGS {
			let audio_done = !want_audio || self.track_ready(Slot::Audio);
			let video_done = !want_video || self.track_ready(Slot::Video);
			if (audio_done && video_done) || self.pos - start > PROBE_BYTES {
				break;
			}
			let Some((tag, body)) = self.next_tag()? else { break };
			match tag.kind {
				TAG_SCRIPT => {
					if let Some(info) = parse_script(&body) {
						script = info;
						self.apply_script(&script, &body);
					}
				}
				_ => {
					if let Some(parsed) = parse_body(tag.kind, &body) {
						self.add_stream(&parsed, &script);
						self.push_packet(&tag, parsed);
					}
				}
			}
		}
		if !script.keyframes.is_empty() {
			self.index = script.keyframes;
			self.index_ready = true;
		}
		Ok(())
	}

	/// `true` once the slot has a stream and, for codecs that have one, its
	/// configuration record.
	fn track_ready(&self, slot: Slot) -> bool {
		let Some(track) = &self.tracks[slot as usize] else { return false };
		let needs_config = matches!(track.codec, "aac" | "h264" | "hevc");
		!needs_config || !self.streams.streams[track.stream_id.0].parameters.extradata.is_empty()
	}

	fn apply_script(&mut self, info: &ScriptInfo, body: &[u8]) {
		if let Some(d) = info.duration.filter(|d| d.is_finite() && *d > 0.0 && *d < 1e9) {
			self.duration_ms = Some((d * 1000.0).round() as u64);
		}
		let mut reader = amf::Reader::new(body);
		let _ = reader.value();
		if let Some(Value::Object(pairs)) = reader.value() {
			for (key, value) in pairs {
				let Value::String(s) = value else { continue };
				match key.as_str() {
					"title" => self.metadata.title = Some(s),
					"artist" | "author" => self.metadata.artist = Some(s),
					"album" => self.metadata.album = Some(s),
					"genre" => self.metadata.genre = Some(s),
					"comment" | "description" => self.metadata.comment = Some(s),
					"creationdate" | "date" => self.metadata.date = Some(s),
					_ => {
						self.metadata.raw.insert(key, crate::core::RawValue::String(s));
					}
				}
			}
		}
	}

	/// Creates the stream for a tag's codec the first time its slot is seen,
	/// and takes the configuration record.
	fn add_stream(&mut self, body: &Body<'_>, script: &ScriptInfo) {
		let slot = match body {
			Body::Audio(_) => Slot::Audio,
			Body::Video(_) => Slot::Video,
			Body::Skip => return,
		};
		if self.tracks[slot as usize].is_none() {
			let id = StreamId(self.streams.streams.len());
			let (stream, reframe) = match body {
				Body::Audio(a) => {
					let (mut rate, mut channels, mut codec) = (a.sample_rate, a.channels, a.codec);
					if a.codec == "mp3" {
						// The flags only know four rates; the frame header
						// has the real one.
						if let Some(f) = audio_frame(Framing::MpegAudio, a.data) {
							(rate, channels, codec) = (f.sample_rate, f.channels, f.codec);
						}
					}
					let mut stream = Stream::audio(id, rate, channels, CodecId::new(codec));
					stream.parameters.bits_per_sample = Some(a.bits);
					let reframe = EsFormat::for_codec(codec).map(|format| Reframe {
						reframer: Reframer::new(format),
						sample_rate: rate,
						next_sample: None,
					});
					if reframe.is_none() {
						stream.time_base = MILLIS;
					}
					(stream, reframe)
				}
				Body::Video(v) => {
					let (w, h) = (script.width.unwrap_or(0), script.height.unwrap_or(0));
					let mut stream = Stream::video(id, w, h, "yuv420p", CodecId::new(v.codec));
					stream.parameters.pixel_format = None;
					if w == 0 || h == 0 {
						stream.parameters.width = None;
						stream.parameters.height = None;
					}
					stream.time_base = MILLIS;
					(stream, None)
				}
				Body::Skip => return,
			};
			let codec = stream.parameters.codec.id.clone();
			let codec = static_codec(&codec).unwrap_or("unknown");
			self.streams.add(stream);
			self.tracks[slot as usize] = Some(Track { stream_id: id, codec, reframe });
		}
		let Some(track) = &self.tracks[slot as usize] else { return };
		let stream = &mut self.streams.streams[track.stream_id.0];
		match body {
			Body::Audio(a) if a.config && a.codec == track.codec => {
				if let Some(config) = crate::codecs::aac::config::parse_audio_specific_config(a.data) {
					stream.parameters.sample_rate = Some(config.sample_rate);
					if config.channels > 0 {
						stream.parameters.channels = Some(config.channels);
					}
				}
				stream.parameters.extradata = a.data.to_vec();
			}
			Body::Video(v) if v.config && v.codec == track.codec => {
				if stream.parameters.extradata.is_empty() || v.codec != "mpeg4" {
					stream.parameters.extradata = v.data.to_vec();
				}
				if v.codec == "h264" && stream.parameters.width.is_none() {
					if let Some((w, h)) = avcc_size(v.data) {
						stream.parameters.width = Some(w);
						stream.parameters.height = Some(h);
					}
				}
			}
			Body::Video(v) if v.codec.starts_with("vp6") && stream.parameters.extradata.is_empty() => {
				if let Some(&adjust) = v.data.first() {
					stream.parameters.extradata = vec![adjust];
				}
			}
			_ => {}
		}
	}

	/// Turns a tag into a packet (or reframed packets) on the queue.
	fn push_packet(&mut self, tag: &TagHeader, body: Body<'_>) {
		match body {
			Body::Audio(a) => {
				let Some(track) = &mut self.tracks[Slot::Audio as usize] else { return };
				if a.config || a.data.is_empty() || a.codec != base_codec(track.codec) {
					return;
				}
				let stream_id = track.stream_id;
				if let Some(reframe) = &mut track.reframe {
					if reframe.next_sample.is_none() {
						let to = TimeBase::new(1, reframe.sample_rate);
						reframe.next_sample =
							Time::new(u64::from(tag.ts), MILLIS).rescale(to).map(|t| t.ticks());
					}
					reframe.reframer.push(a.data);
					while let Some(frame) = reframe.reframer.next_frame() {
						self.queue.push_back(reframed(stream_id, reframe, frame));
					}
					return;
				}
				let mut packet = Packet::new(stream_id, a.data.to_vec());
				packet.pts = Some(Time::new(u64::from(tag.ts), MILLIS));
				packet.dts = packet.pts;
				packet.keyframe = true;
				self.queue.push_back(packet);
			}
			Body::Video(v) => {
				let Some(track) = &self.tracks[Slot::Video as usize] else { return };
				if v.config || v.data.is_empty() || v.codec != track.codec {
					return;
				}
				let dts = i64::from(tag.ts);
				// VP6 frames start with the size adjustment byte, which
				// FFmpeg moves to the extradata.
				let data =
					if v.codec.starts_with("vp6") { v.data.get(1..).unwrap_or_default() } else { v.data };
				let mut packet = Packet::new(track.stream_id, data.to_vec());
				if i64::from(v.cts).abs() <= MAX_CTS_MS {
					let pts = (dts + i64::from(v.cts)).max(0) as u64;
					packet.pts = Some(Time::new(pts, MILLIS));
					packet.dts = Some(Time::new(dts as u64, MILLIS));
				}
				packet.keyframe = v.keyframe;
				self.queue.push_back(packet);
			}
			Body::Skip => {}
		}
	}

	/// Reads the next tag whose type RMP uses, resyncing past corruption.
	/// `None` at end of file.
	fn next_tag(&mut self) -> Result<Option<(TagHeader, Vec<u8>)>> {
		loop {
			let Some(tag) = self.read_tag_header(self.pos)? else { return Ok(None) };
			if tag.size == 0 {
				self.pos = tag.next();
				continue;
			}
			let wanted = matches!(tag.kind, TAG_AUDIO | TAG_VIDEO)
				|| (tag.kind == TAG_SCRIPT && tag.size <= MAX_SCRIPT);
			if !wanted {
				// Other tag types are skipped by size, as FFmpeg does.
				self.pos = tag.next();
				continue;
			}
			let mut body = vec![0u8; tag.size as usize + 4];
			let got = self.read_at(tag.body(), &mut body)?;
			if got < tag.size as usize {
				// Truncated last tag: FFmpeg returns what it read only for
				// whole tags.
				self.pos = self.file_size.unwrap_or(u64::MAX);
				return Ok(None);
			}
			if got == body.len() {
				let trailer = u32::from_be_bytes([
					body[tag.size as usize],
					body[tag.size as usize + 1],
					body[tag.size as usize + 2],
					body[tag.size as usize + 3],
				]);
				// FFmpeg's check, which tolerates muxers that write the
				// body size or the size minus one.
				if trailer != tag.size + 11 && trailer != tag.size + 10 && trailer != tag.size {
					if !self.resync(tag.pos + 1)? {
						return Ok(None);
					}
					continue;
				}
			}
			body.truncate(tag.size as usize);
			self.pos = tag.next();
			return Ok(Some((tag, body)));
		}
	}

	/// Looks for a tag header from `from` on whose trailing size matches,
	/// as FFmpeg's `resync` does. `false` if none was found.
	fn resync(&mut self, from: u64) -> Result<bool> {
		let mut pos = from;
		let mut buf = vec![0u8; 64 << 10];
		while pos - from < MAX_RESYNC {
			let got = self.read_at(pos, &mut buf)?;
			if got < 11 {
				break;
			}
			for i in 0..got - 10 {
				let kind = buf[i] & 0x1F;
				if !matches!(kind, TAG_AUDIO | TAG_VIDEO | TAG_SCRIPT) || buf[i + 8..i + 11] != [0, 0, 0] {
					continue;
				}
				let size = be24(&buf[i + 1..i + 4]);
				let candidate = pos + i as u64;
				let mut trailer = [0u8; 4];
				if self.read_at(candidate + 11 + u64::from(size), &mut trailer)? == 4
					&& u32::from_be_bytes(trailer) == size + 11
				{
					self.pos = candidate;
					return Ok(true);
				}
			}
			pos += (got - 10) as u64;
		}
		self.pos = self.file_size.unwrap_or(u64::MAX);
		Ok(false)
	}

	fn read_tag_header(&mut self, pos: u64) -> Result<Option<TagHeader>> {
		let mut head = [0u8; 11];
		if self.read_at(pos, &mut head)? < 11 {
			return Ok(None);
		}
		Ok(Some(TagHeader {
			kind: head[0] & 0x1F,
			size: be24(&head[1..4]),
			ts: be24(&head[4..7]) | u32::from(head[7]) << 24,
			pos,
		}))
	}

	/// Reads up to `buf.len()` bytes at `pos`; returns the count (short
	/// only at end of file).
	fn read_at(&mut self, pos: u64, buf: &mut [u8]) -> Result<usize> {
		if self.io_pos != pos {
			if self.file_size.is_none() && pos > self.io_pos {
				skip(&mut *self.io, pos - self.io_pos)?;
			} else {
				self.io.seek(pos)?;
			}
		}
		match read_exact_or_eof(&mut *self.io, buf) {
			Ok(n) => {
				self.io_pos = pos + n as u64;
				Ok(n)
			}
			Err(e) => {
				self.io_pos = u64::MAX;
				Err(e)
			}
		}
	}

	/// The timestamp of the last tag, read via the trailing size at the end
	/// of the file (FFmpeg does the same for files without a duration).
	fn last_timestamp(&mut self) -> Option<u64> {
		let size = self.file_size?;
		let saved = (self.pos, self.io_pos);
		let mut result = None;
		let mut trailer = [0u8; 4];
		if size >= self.data_start + 15 && self.read_at(size - 4, &mut trailer).ok()? == 4 {
			let last = u64::from(u32::from_be_bytes(trailer));
			if last >= 11 && last + 4 <= size - self.data_start {
				if let Ok(Some(tag)) = self.read_tag_header(size - 4 - last) {
					if u64::from(tag.size) + 11 == last {
						result = Some(u64::from(tag.ts));
					}
				}
			}
		}
		self.pos = saved.0;
		result
	}

	/// Scans every tag header once and records seek points: video
	/// keyframes, or every audio tag in a file without video.
	fn build_index(&mut self) -> Result<()> {
		self.index.clear();
		self.index_ready = true;
		let video = self.tracks[Slot::Video as usize].is_some();
		let mut pos = self.data_start;
		let mut last_ms = None;
		while self.index.len() < MAX_INDEX {
			let Some(tag) = self.read_tag_header(pos)? else { break };
			let wanted = if video { tag.kind == TAG_VIDEO } else { tag.kind == TAG_AUDIO };
			if wanted && tag.size > 0 {
				let mut flags = [0u8; 1];
				if self.read_at(tag.body(), &mut flags)? < 1 {
					break;
				}
				let key = !video || (flags[0] >> 4) & 7 == 1;
				// One audio seek point per 100 ms is plenty.
				let ms = u64::from(tag.ts);
				if key && (video || last_ms.is_none_or(|l| ms >= l + 100)) {
					self.index.push((ms, pos));
					last_ms = Some(ms);
				}
			}
			pos = tag.next();
			if self.file_size.is_some_and(|s| pos >= s) {
				break;
			}
		}
		self.index.sort_by_key(|e| e.0);
		Ok(())
	}

	/// Flushes reframed audio at end of file.
	fn finish(&mut self) {
		let Some(track) = &mut self.tracks[Slot::Audio as usize] else { return };
		let stream_id = track.stream_id;
		let Some(reframe) = &mut track.reframe else { return };
		while let Some(frame) = reframe.reframer.finish() {
			self.queue.push_back(reframed(stream_id, reframe, frame));
		}
	}
}

/// The tag codec an `add_stream` codec came from (MP3 headers can turn
/// `mp3` into `mp2` or `mp1`).
fn base_codec(codec: &'static str) -> &'static str {
	match codec {
		"mp1" | "mp2" => "mp3",
		c => c,
	}
}

fn static_codec(codec: &str) -> Option<&'static str> {
	const CODECS: [&str; 22] = [
		"pcm_u8",
		"pcm_s16le",
		"adpcm_swf",
		"mp1",
		"mp2",
		"mp3",
		"nellymoser",
		"pcm_alaw",
		"pcm_mulaw",
		"aac",
		"speex",
		"flv1",
		"flashsv",
		"vp6f",
		"vp6a",
		"flashsv2",
		"h264",
		"mpeg4",
		"hevc",
		"av1",
		"vp9",
		"unknown",
	];
	CODECS.iter().find(|c| **c == codec).copied()
}

fn reframed(
	stream_id: StreamId,
	reframe: &mut Reframe,
	frame: crate::container::reframe::EsFrame,
) -> Packet {
	let tb = TimeBase::new(1, reframe.sample_rate);
	let sample = reframe.next_sample.unwrap_or(0);
	let mut packet = Packet::new(stream_id, frame.data);
	packet.pts = Some(Time::new(sample, tb));
	packet.dts = packet.pts;
	packet.duration = Some(Time::new(u64::from(frame.samples), tb));
	packet.keyframe = true;
	reframe.next_sample = Some(sample + u64::from(frame.samples));
	packet
}

/// Picture size from the first SPS of an `avcC` record.
fn avcc_size(avcc: &[u8]) -> Option<(u32, u32)> {
	if avcc.len() < 8 || avcc[0] != 1 || avcc[5] & 0x1F == 0 {
		return None;
	}
	let len = usize::from(u16::from_be_bytes([avcc[6], avcc[7]]));
	let sps = avcc.get(8..8 + len)?;
	let rbsp = crate::codecs::h264::nal::unescape(sps.get(1..)?);
	let s = crate::codecs::h264::nal::sps_summary(&rbsp)?;
	(s.width > 0 && s.height > 0).then_some((s.width, s.height))
}

/// `onMetaData` fields used by the demuxer.
fn parse_script(body: &[u8]) -> Option<ScriptInfo> {
	let mut reader = amf::Reader::new(body);
	let Value::String(name) = reader.value()? else { return None };
	if name != "onMetaData" {
		return None;
	}
	let object = reader.value()?;
	let dim = |key: &str| {
		object.get(key).and_then(Value::number).filter(|n| *n >= 1.0 && *n <= 65535.0).map(|n| n as u32)
	};
	let mut info = ScriptInfo {
		duration: object.get("duration").and_then(Value::number),
		width: dim("width"),
		height: dim("height"),
		keyframes: Vec::new(),
	};
	if let Some(keyframes) = object.get("keyframes") {
		let times = keyframes.get("times").and_then(Value::array).unwrap_or_default();
		let positions = keyframes.get("filepositions").and_then(Value::array).unwrap_or_default();
		if times.len() == positions.len() {
			for (t, p) in times.iter().zip(positions) {
				let (Some(t), Some(p)) = (t.number(), p.number()) else {
					info.keyframes.clear();
					break;
				};
				if !(t.is_finite() && t >= 0.0 && (0.0..1e15).contains(&p)) {
					info.keyframes.clear();
					break;
				}
				info.keyframes.push(((t * 1000.0).round() as u64, p as u64));
			}
		}
		info.keyframes.sort_by_key(|e| e.0);
	}
	Some(info)
}

impl Demuxer for FlvDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			if let Some(packet) = self.queue.pop_front() {
				return Ok(Some(packet));
			}
			if self.eof {
				return Ok(None);
			}
			match self.next_tag()? {
				Some((tag, body)) => {
					if let Some(parsed) = parse_body(tag.kind, &body) {
						// Configuration records that change mid-stream are
						// not passed on (the decoders here re-read
						// in-band parameter sets).
						self.push_packet(&tag, parsed);
					}
				}
				None => {
					self.eof = true;
					self.finish();
				}
			}
		}
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err("invalid seek time".into());
		}
		self.queue.clear();
		self.eof = false;
		if let Some(track) = &mut self.tracks[Slot::Audio as usize] {
			if let Some(r) = &mut track.reframe {
				r.reframer.reset();
				r.next_sample = None;
			}
		}
		if time == 0.0 {
			self.pos = self.data_start;
			return Ok(());
		}
		if self.file_size.is_none() {
			return Err(Message::Container("flv: cannot seek in a non-seekable input"));
		}
		// A metadata index whose positions do not point at tags is ignored
		// (FFmpeg validates the first entries the same way).
		if self.index_ready && !self.index.is_empty() {
			let first: Vec<u64> = self.index.iter().take(3).map(|e| e.1).collect();
			let valid = first.into_iter().all(|pos| {
				matches!(self.read_tag_header(pos), Ok(Some(t)) if matches!(t.kind, TAG_AUDIO | TAG_VIDEO | TAG_SCRIPT))
			});
			if !valid {
				self.index_ready = false;
			}
		}
		if !self.index_ready {
			self.build_index()?;
		}
		let ms = (time * 1000.0) as u64;
		let after = self.index.partition_point(|e| e.0 <= ms);
		self.pos = match after.checked_sub(1) {
			Some(i) => self.index[i].1,
			None => self.data_start,
		};
		Ok(())
	}

	fn duration(&self) -> Time {
		Time::new(self.duration_ms.unwrap_or(0), MILLIS)
	}

	fn metadata(&self) -> &Metadata {
		&self.metadata
	}

	fn streams(&self) -> &StreamSet {
		&self.streams
	}
}

/// Fills `buf`; returns the bytes read (short only at end of input).
fn read_exact_or_eof(io: &mut dyn Io, buf: &mut [u8]) -> Result<usize> {
	let mut filled = 0;
	while filled < buf.len() {
		let n = io.read(&mut buf[filled..])?;
		if n == 0 {
			break;
		}
		filled += n;
	}
	Ok(filled)
}

fn read_exact(io: &mut dyn Io, buf: &mut [u8]) -> Result<()> {
	match read_exact_or_eof(io, buf)? {
		n if n == buf.len() => Ok(()),
		_ => Err(Message::Container("flv: unexpected end of file")),
	}
}

fn skip(io: &mut dyn Io, mut n: u64) -> Result<()> {
	let mut buf = [0u8; 4096];
	while n > 0 {
		let chunk = (buf.len() as u64).min(n) as usize;
		let got = io.read(&mut buf[..chunk])?;
		if got == 0 {
			return Ok(());
		}
		n -= got as u64;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn audio_flags() {
		let Some(Body::Audio(a)) = parse_audio(&[0x2F, 0xFF]) else { panic!() };
		assert_eq!((a.codec, a.sample_rate, a.channels, a.bits), ("mp3", 44100, 2, 16));
		let Some(Body::Audio(a)) = parse_audio(&[0xAF, 0, 0x12, 0x10]) else { panic!() };
		assert!(a.config);
		assert_eq!(a.data, &[0x12, 0x10]);
		let Some(Body::Audio(a)) = parse_audio(&[0x00, 1]) else { panic!() };
		assert_eq!((a.codec, a.sample_rate, a.channels), ("pcm_u8", 5512, 1));
		assert!(parse_audio(&[0xF0]).is_none());
		assert!(parse_audio(&[0xA0]).is_none());
	}

	#[test]
	fn video_flags() {
		let Some(Body::Video(v)) = parse_video(&[0x17, 1, 0xFF, 0xFF, 0xFE, 9]) else { panic!() };
		assert_eq!((v.codec, v.keyframe, v.config, v.cts), ("h264", true, false, -2));
		assert_eq!(v.data, &[9]);
		assert_eq!(parse_video(&[0x57, 0]), Some(Body::Skip));
		let mut enhanced = vec![0x91];
		enhanced.extend_from_slice(b"hvc1");
		enhanced.extend_from_slice(&[0, 0, 40, 7]);
		let Some(Body::Video(v)) = parse_video(&enhanced) else { panic!() };
		assert_eq!((v.codec, v.keyframe, v.cts, v.data), ("hevc", true, 40, &[7u8][..]));
		assert!(parse_video(&[0x17, 1, 0]).is_none());
	}
}
