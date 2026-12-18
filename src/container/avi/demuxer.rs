//! AVI demuxing (FFmpeg's `avidec.c`).
//!
//! The header list (`hdrl`) is read into memory and parsed there; the
//! `movi` list is then read either
//!
//! * **by index**, when the file has one (`idx1`, or OpenDML `indx`
//!   super-indexes pointing at `ix##` chunk indexes): each read takes the
//!   stream whose next chunk has the earliest timestamp, so interleaved and
//!   non-interleaved files both come out in time order (FFmpeg switches to
//!   this "non-interleaved" mode only when it detects such a file; reading
//!   that way always gives the same packets in a time-sorted order). The
//!   index also gives keyframe flags and seeking.
//! * **sequentially**, chunk by chunk, when there is no usable index (a
//!   truncated capture, a non-seekable input). Seeking then only goes back
//!   to the start.
//!
//! Audio that the container cuts at arbitrary byte positions (MP3, AC-3
//! and DTS stored with a constant `dwSampleSize`) is re-cut into whole
//! frames, as FFmpeg's parsers do, and timed from the frames' sample
//! counts.
//!
//! Every size and offset read from the file is checked against the file
//! (and against fixed caps) before it is used, so a corrupt header cannot
//! cause a huge allocation or a read outside a chunk.

use std::collections::VecDeque;

use crate::Message;
use crate::container::reframe::{EsFormat, Reframer};
use crate::container::vfw::BitmapInfoHeader;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, Stream, StreamId, StreamKind, StreamSet, Time, TimeBase,
};
use crate::io::Io;
use crate::message::Result;

/// Largest header list (`hdrl`) read into memory.
const MAX_HEADER_LIST: u64 = 16 << 20;
/// Largest `INFO` list parsed for tags.
const MAX_INFO_LIST: u64 = 1 << 20;
/// Largest single chunk read as a packet. FFmpeg has no such cap, but
/// nothing real comes close (an uncompressed 8K frame is ~200 MB, which no
/// decoder here takes).
const MAX_CHUNK: u32 = 256 << 20;
/// Index entries kept per stream (24 hours of 240 fps video is ~21 M).
const MAX_ENTRIES: usize = 1 << 25;
/// Streams in one file (chunk IDs hold two decimal digits).
const MAX_STREAMS: usize = 100;
/// `AVIIF_KEYFRAME` in `idx1` flags.
const AVIIF_KEYFRAME: u32 = 0x10;

/// One chunk listed by an index.
#[derive(Debug, Clone, Copy)]
struct Entry {
	/// File position of the chunk header (data starts 8 bytes later).
	pos: u64,
	/// Running length before this chunk: bytes when the stream has a
	/// `sample_size`, chunks (or `block_align` units) otherwise.
	start: u64,
	keyframe: bool,
}

/// Per-stream state.
struct Track {
	stream_id: StreamId,
	kind: StreamKind,
	codec: String,
	/// `dwScale` / `dwRate`: one timestamp unit is `scale / rate` seconds.
	scale: u32,
	rate: u32,
	/// `dwSampleSize`: bytes per timestamp unit (0: one chunk per unit).
	sample_size: u32,
	/// `nBlockAlign` of an audio stream with no sample size (FFmpeg's
	/// `dshow_block_align`): chunk durations round up to whole blocks.
	block_align: u32,
	/// Initial delay (`dwStart`) in the same units as [`Entry::start`].
	initial: u64,
	entries: Vec<Entry>,
	/// Next index entry to read (indexed mode).
	next: usize,
	/// Running length (sequential mode).
	cum: u64,
	/// Audio cut into frames, with the sample rate and the next frame's
	/// timestamp in samples.
	reframe: Option<Reframe>,
}

struct Reframe {
	reframer: Reframer,
	sample_rate: u32,
	next_sample: Option<u64>,
}

impl Track {
	/// Timestamp units of a running length.
	fn units(&self, start: u64) -> u64 {
		if self.sample_size > 0 { start / u64::from(self.sample_size) } else { start }
	}

	/// What a chunk of `len` bytes adds to the running length (FFmpeg's
	/// `get_duration`).
	fn duration_of(&self, len: u32) -> u64 {
		if self.sample_size > 0 {
			u64::from(len)
		} else if self.block_align > 0 {
			u64::from(len).div_ceil(u64::from(self.block_align))
		} else {
			1
		}
	}

	fn time_base(&self) -> TimeBase {
		TimeBase::new(self.scale, self.rate)
	}

	/// `units` as seconds, as a fraction for exact comparison.
	fn seconds(&self, units: u64) -> (u128, u128) {
		(u128::from(units) * u128::from(self.scale), u128::from(self.rate))
	}
}

enum Mode {
	Indexed,
	/// Chunk-by-chunk reading: the position of the next chunk header and
	/// the end of the list it is in (sub-lists are entered, not skipped).
	Sequential {
		pos: u64,
	},
}

pub struct AviDemuxer {
	io: Box<dyn Io>,
	metadata: Metadata,
	streams: StreamSet,
	/// Tracks by AVI stream number (the `##` of `##dc` chunk IDs); `None`
	/// for streams RMP does not expose.
	tracks: Vec<Option<Track>>,
	mode: Mode,
	/// Start of the first `movi` list's data (after the `movi` FourCC).
	movi_start: u64,
	/// End of the file's data: the file size when known.
	file_end: u64,
	/// Reframed audio waiting to be returned.
	queue: VecDeque<Packet>,
	/// Where the reader is, to avoid seeking for every chunk.
	io_pos: u64,
	eof: bool,
}

/// Fields of the main AVI header (`avih`) used for defaults.
#[derive(Default)]
struct MainHeader {
	micro_sec_per_frame: u32,
}

/// A stream as described by its `strl` list.
struct StreamList {
	kind_tag: [u8; 4],
	handler: [u8; 4],
	scale: u32,
	rate: u32,
	start: u32,
	length: u32,
	sample_size: u32,
	format: Vec<u8>,
	name: Option<String>,
	index: Option<Vec<u8>>,
}

fn le16(b: &[u8], at: usize) -> Option<u16> {
	Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
	Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn le64(b: &[u8], at: usize) -> Option<u64> {
	Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Chunks in an in-memory list body: `(id, body)`. Stops at the first
/// chunk that runs past the end.
fn chunks(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
	std::iter::from_fn(move || {
		let id: [u8; 4] = data.get(0..4)?.try_into().ok()?;
		let size = le32(data, 4)? as usize;
		let body = data.get(8..8usize.checked_add(size)?)?;
		let next = (8 + size + (size & 1)).min(data.len());
		data = &data[next..];
		Some((id, body))
	})
}

/// The stream number of a chunk ID such as `01wb`, if it has one.
fn stream_number(id: &[u8]) -> Option<usize> {
	let (a, b) = (*id.first()?, *id.get(1)?);
	(a.is_ascii_digit() && b.is_ascii_digit())
		.then(|| usize::from(a - b'0') * 10 + usize::from(b - b'0'))
}

/// FFmpeg codec name for a WAVEFORMATEX format tag (the part of
/// `ff_codec_wav_tags` RMP decodes).
fn audio_codec(tag: u16, bits: u16) -> Option<&'static str> {
	Some(match (tag, bits) {
		(0x0001, 8) => "pcm_u8",
		(0x0001, 24) => "pcm_s24le",
		(0x0001, 32) => "pcm_s32le",
		(0x0001, _) => "pcm_s16le",
		(0x0003, 64) => "pcm_f64le",
		(0x0003, _) => "pcm_f32le",
		(0x0002, _) => "adpcm_ms",
		(0x0006, _) => "pcm_alaw",
		(0x0007, _) => "pcm_mulaw",
		(0x0011, _) => "adpcm_ima_wav",
		(0x0050, _) => "mp2",
		(0x0055, _) => "mp3",
		(0x00FF | 0x706D | 0x4143 | 0xA106, _) => "aac",
		(0x0160, _) => "wmav1",
		(0x0161, _) => "wmav2",
		(0x2000, _) => "ac3",
		(0x2001, _) => "dts",
		(0xF1AC, _) => "flac",
		_ => return None,
	})
}

/// Is this MPEG-4 Part 2 / H.263 chunk an intra picture? Used for
/// keyframe flags when there is no index, and with one for MPEG-4.
fn sniff_keyframe(codec: &str, data: &[u8]) -> bool {
	match codec {
		"mpeg4" => {
			// The first VOP start code (00 00 01 B6), then vop_coding_type.
			data.windows(5).find(|w| w[..4] == [0, 0, 1, 0xB6]).is_some_and(|w| w[4] >> 6 == 0)
		}
		_ => true,
	}
}

impl AviDemuxer {
	pub fn new(mut io: Box<dyn Io>) -> Result<Self> {
		let mut riff = [0u8; 12];
		read_exact(&mut *io, &mut riff)?;
		if !super::AviProbe::matches(&riff) {
			return Err(Message::Container("not an AVI file"));
		}
		let file_end = io.size().ok();
		let riff_end = 8 + u64::from(le32(&riff, 4).unwrap_or(0));

		let mut pos = 12u64;
		let mut metadata = Metadata::default();
		let mut header_list = None;
		let mut movi = None;
		loop {
			let mut head = [0u8; 12];
			let got = read_exact_or_eof(&mut *io, &mut head[..8])?;
			if got == 0 {
				break;
			}
			let size = u64::from(le32(&head, 4).unwrap_or(0));
			let padded = size + (size & 1);
			if &head[0..4] == b"LIST" && size >= 4 {
				read_exact(&mut *io, &mut head[8..12])?;
				let list_type = &head[8..12];
				let body_size = size - 4;
				if list_type == b"movi" {
					movi = Some((pos + 12, pos + 8 + size));
					break;
				}
				let cap = if list_type == b"hdrl" { MAX_HEADER_LIST } else { MAX_INFO_LIST };
				if (list_type == b"hdrl" || list_type == b"INFO") && body_size <= cap {
					let mut body = vec![0u8; body_size as usize];
					read_exact(&mut *io, &mut body)?;
					skip(&mut *io, padded - size)?;
					if list_type == b"hdrl" {
						header_list = Some(body);
					} else {
						let mut list = b"INFO".to_vec();
						list.extend_from_slice(&body);
						crate::container::riff::demuxer::parse_list_chunk(&list, &mut metadata);
					}
				} else {
					skip(&mut *io, padded - 4)?;
				}
			} else {
				skip(&mut *io, padded)?;
			}
			pos += 8 + padded;
		}

		let header_list = header_list.ok_or(Message::Container("avi: no header list"))?;
		let (movi_start, movi_end) = movi.ok_or(Message::Container("avi: no movi list"))?;
		let (main, lists) = parse_header_list(&header_list)?;

		let mut streams = StreamSet::default();
		let mut tracks = Vec::with_capacity(lists.len());
		for list in &lists {
			let track = make_track(list, &main, StreamId(streams.streams.len()));
			match track {
				Some((track, stream)) => {
					streams.add(stream);
					tracks.push(Some(track));
				}
				None => tracks.push(None),
			}
		}
		if streams.streams.is_empty() {
			return Err(Message::Container("avi: no supported streams"));
		}

		let mut demuxer = Self {
			io,
			metadata,
			streams,
			tracks,
			mode: Mode::Sequential { pos: movi_start },
			movi_start,
			file_end: file_end.unwrap_or(u64::MAX),
			queue: VecDeque::new(),
			io_pos: movi_start,
			eof: false,
		};

		// Indexes need random access; without it, read sequentially.
		if file_end.is_some() {
			let odml = demuxer.load_odml_indexes(&lists);
			let indexed = odml || demuxer.load_idx1(movi_start, movi_end, riff_end);
			if indexed && demuxer.tracks.iter().flatten().any(|t| !t.entries.is_empty()) {
				demuxer.mode = Mode::Indexed;
			} else {
				for track in demuxer.tracks.iter_mut().flatten() {
					track.entries.clear();
				}
			}
		}
		demuxer.set_durations(&lists);
		Ok(demuxer)
	}

	/// Reads `idx1` (after the first `movi` list). Returns `true` if one
	/// was found.
	fn load_idx1(&mut self, movi_start: u64, movi_end: u64, riff_end: u64) -> bool {
		let mut pos = movi_end + (movi_end & 1);
		let mut idx1 = None;
		while pos + 8 <= riff_end.min(self.file_end) {
			let Ok(head) = self.read_at(pos, 8) else { break };
			let size = u64::from(le32(&head, 4).unwrap_or(0));
			if &head[0..4] == b"idx1" {
				// 16 bytes per entry; a capped, sane allocation.
				let max = (MAX_ENTRIES as u64) * 16;
				let size = size.min(max).min(self.file_end.saturating_sub(pos + 8));
				idx1 = self.read_at(pos + 8, size as usize).ok();
				break;
			}
			pos += 8 + size + (size & 1);
		}
		let Some(idx1) = idx1 else { return false };

		// Offsets are relative to the `movi` FourCC by the spec, absolute in
		// some files; FFmpeg compares the first entry with the first real
		// chunk to tell.
		let movi_list = movi_start - 4;
		let first_packet = self.first_chunk(movi_start);
		let mut data_offset: i64 = 0;
		let mut first = true;
		let mut last_pos = None;
		let mut any_key = false;
		for entry in idx1.chunks_exact(16) {
			let id = &entry[0..4];
			let flags = le32(entry, 4).unwrap_or(0);
			let mut chunk_pos = u64::from(le32(entry, 8).unwrap_or(0));
			let len = le32(entry, 12).unwrap_or(0);
			let Some(number) = stream_number(id) else { continue };
			// `##pc`: palette changes.
			if &id[2..4] == b"pc" {
				continue;
			}
			if first {
				first = false;
				if let Some(fp) = first_packet {
					if movi_list + 4 != chunk_pos || chunk_pos + 500 > fp {
						data_offset = fp as i64 - chunk_pos as i64;
					}
				}
			}
			chunk_pos = match chunk_pos.checked_add_signed(data_offset) {
				Some(p) => p,
				None => continue,
			};
			let Some(Some(track)) = self.tracks.get_mut(number) else { continue };
			if track.entries.len() >= MAX_ENTRIES {
				continue;
			}
			if last_pos != Some(chunk_pos) && len > 0 && chunk_pos < self.file_end {
				track.entries.push(Entry {
					pos: chunk_pos,
					start: track.cum,
					keyframe: flags & AVIIF_KEYFRAME != 0 || track.kind != StreamKind::Video,
				});
			}
			track.cum += track.duration_of(len);
			last_pos = Some(chunk_pos);
			any_key |= flags & AVIIF_KEYFRAME != 0;
		}
		if !any_key {
			for track in self.tracks.iter_mut().flatten() {
				if let Some(e) = track.entries.first_mut() {
					e.keyframe = true;
				}
			}
		}
		true
	}

	/// Position of the first stream chunk in the `movi` list.
	fn first_chunk(&mut self, movi_start: u64) -> Option<u64> {
		let mut pos = movi_start;
		for _ in 0..64 {
			let head = self.read_at(pos, 12).ok()?;
			let size = u64::from(le32(&head, 4)?);
			if stream_number(&head[0..4]).is_some() {
				return Some(pos);
			}
			if &head[0..4] == b"LIST" {
				pos += 12;
			} else {
				pos += 8 + size + (size & 1);
			}
		}
		None
	}

	/// Reads the OpenDML indexes of every stream. Returns `true` if every
	/// exposed stream had one (FFmpeg then ignores `idx1`, which only
	/// covers the first RIFF form).
	fn load_odml_indexes(&mut self, lists: &[StreamList]) -> bool {
		let mut all = true;
		let mut any = false;
		for (number, list) in lists.iter().enumerate() {
			if self.tracks.get(number).is_none_or(|t| t.is_none()) {
				continue;
			}
			let Some(index) = &list.index else {
				all = false;
				continue;
			};
			let mut entries = Vec::new();
			let mut cum = 0u64;
			let ok = self.read_odml_index(number, index, 0, &mut entries, &mut cum);
			let Some(Some(track)) = self.tracks.get_mut(number) else { continue };
			if ok && !entries.is_empty() {
				track.entries = entries;
				track.cum = cum;
				any = true;
			} else {
				all = false;
			}
		}
		if !(all && any) {
			for track in self.tracks.iter_mut().flatten() {
				track.entries.clear();
				track.cum = 0;
			}
			return false;
		}
		true
	}

	/// Parses one OpenDML index (`indx` or `ix##` body): a super index is
	/// followed one level down; a chunk index adds entries.
	fn read_odml_index(
		&mut self,
		number: usize,
		body: &[u8],
		depth: u32,
		entries: &mut Vec<Entry>,
		cum: &mut u64,
	) -> bool {
		let (Some(longs), Some(&sub_type), Some(&index_type), Some(in_use), Some(base)) =
			(le16(body, 0), body.get(2), body.get(3), le32(body, 4), le64(body, 12))
		else {
			return false;
		};
		if sub_type != 0 || index_type > 1 {
			return false;
		}
		let Some(Some(track)) = self.tracks.get(number) else { return false };
		let (sample_size, block_align, kind) = (track.sample_size, track.block_align, track.kind);
		let duration_of = |len: u32| -> u64 {
			if sample_size > 0 {
				u64::from(len)
			} else if block_align > 0 {
				u64::from(len).div_ceil(u64::from(block_align))
			} else {
				1
			}
		};
		let table = body.get(24..).unwrap_or_default();
		if index_type == 1 {
			// AVI_INDEX_OF_CHUNKS: {offset from base to data, size | !key << 31}.
			if longs != 2 || base >= self.file_end {
				return false;
			}
			let mut last = None;
			for e in table.chunks_exact(8).take(in_use as usize) {
				let off = u64::from(le32(e, 0).unwrap_or(0));
				let raw = le32(e, 4).unwrap_or(0);
				let len = raw & 0x7FFF_FFFF;
				let key = raw & 0x8000_0000 == 0;
				let Some(pos) = (base + off).checked_sub(8) else { continue };
				if last != Some(pos) && len > 0 && pos < self.file_end && entries.len() < MAX_ENTRIES {
					entries.push(Entry { pos, start: *cum, keyframe: key || kind != StreamKind::Video });
				}
				*cum += duration_of(len);
				last = Some(pos);
			}
			return true;
		}
		// AVI_INDEX_OF_INDEXES: {offset of an ix## chunk, size, duration}.
		if depth > 0 || longs != 4 {
			return false;
		}
		for e in table.chunks_exact(16).take(in_use as usize) {
			let offset = le64(e, 0).unwrap_or(u64::MAX);
			if offset >= self.file_end {
				return false;
			}
			let Ok(head) = self.read_at(offset, 8) else { return false };
			let size = u64::from(le32(&head, 4).unwrap_or(0));
			let size = size.min(self.file_end - offset).min(8 * MAX_ENTRIES as u64 + 32);
			let Ok(sub) = self.read_at(offset + 8, size as usize) else { return false };
			if !self.read_odml_index(number, &sub, depth + 1, entries, cum) {
				return false;
			}
		}
		true
	}

	fn set_durations(&mut self, lists: &[StreamList]) {
		let mut number = 0;
		for (avi_number, slot) in self.tracks.iter().enumerate() {
			let Some(track) = slot else { continue };
			let list = &lists[avi_number];
			let units = if !track.entries.is_empty() {
				track.units(track.cum)
			} else if track.sample_size == 0 {
				u64::from(list.length)
			} else {
				0
			};
			let duration = (units > 0)
				.then(|| Time::new(units, track.time_base()))
				.and_then(|t| t.rescale(self.streams.streams[number].time_base));
			self.streams.streams[number].duration = duration;
			number += 1;
		}
	}

	fn read_at(&mut self, pos: u64, len: usize) -> Result<Vec<u8>> {
		if self.io_pos != pos {
			self.io.seek(pos)?;
		}
		let mut buf = vec![0u8; len];
		let got = read_exact_or_eof(&mut *self.io, &mut buf);
		self.io_pos = pos + len as u64;
		match got {
			Ok(n) if n == len => Ok(buf),
			_ => {
				// Position unknown after a failed read.
				self.io_pos = u64::MAX;
				Err(Message::Container("avi: unexpected end of file"))
			}
		}
	}

	/// Makes the packet for `data` of track `number` at running length
	/// `start`, or queues reframed audio.
	fn emit(&mut self, number: usize, data: Vec<u8>, start: u64, keyframe: bool) -> Option<Packet> {
		let track = self.tracks.get_mut(number)?.as_mut()?;
		let units = track.units(start + track.initial);
		if let Some(reframe) = &mut track.reframe {
			if reframe.next_sample.is_none() {
				let tb = TimeBase::new(track.scale, track.rate);
				let to = TimeBase::new(1, reframe.sample_rate);
				reframe.next_sample = Time::new(units, tb).rescale(to).map(|t| t.ticks());
			}
			reframe.reframer.push(&data);
			while let Some(frame) = reframe.reframer.next_frame() {
				let tb = TimeBase::new(1, reframe.sample_rate);
				let sample = reframe.next_sample.unwrap_or(0);
				let mut packet = Packet::new(track.stream_id, frame.data);
				packet.pts = Some(Time::new(sample, tb));
				packet.dts = packet.pts;
				packet.duration = Some(Time::new(u64::from(frame.samples), tb));
				reframe.next_sample = Some(sample + u64::from(frame.samples));
				self.queue.push_back(packet);
			}
			return None;
		}
		let tb = track.time_base();
		let mut packet = Packet::new(track.stream_id, data);
		packet.pts = Some(Time::new(units, tb));
		packet.dts = packet.pts;
		packet.keyframe = keyframe;
		if track.kind == StreamKind::Video {
			packet.duration = Some(Time::new(1, tb));
		}
		Some(packet)
	}

	/// Flushes the last frames of reframed audio at end of file.
	fn finish(&mut self) {
		for track in self.tracks.iter_mut().flatten() {
			let Some(reframe) = &mut track.reframe else { continue };
			while let Some(frame) = reframe.reframer.finish() {
				let tb = TimeBase::new(1, reframe.sample_rate);
				let sample = reframe.next_sample.unwrap_or(0);
				let mut packet = Packet::new(track.stream_id, frame.data);
				packet.pts = Some(Time::new(sample, tb));
				packet.dts = packet.pts;
				reframe.next_sample = Some(sample + u64::from(frame.samples));
				self.queue.push_back(packet);
			}
		}
	}

	/// The next chunk by index: the track whose next chunk starts first.
	fn read_indexed(&mut self) -> Result<Option<Packet>> {
		loop {
			let mut best: Option<(usize, (u128, u128), u64)> = None;
			for (number, track) in self.tracks.iter().enumerate() {
				let Some(track) = track else { continue };
				let Some(entry) = track.entries.get(track.next) else { continue };
				let (n, d) = track.seconds(track.units(entry.start));
				let better = match best {
					None => true,
					Some((_, (bn, bd), bpos)) => {
						let (l, r) = (n * bd, bn * d);
						l < r || (l == r && entry.pos < bpos)
					}
				};
				if better {
					best = Some((number, (n, d), entry.pos));
				}
			}
			let Some((number, _, _)) = best else { return Ok(None) };
			let Some(Some(track)) = self.tracks.get_mut(number) else { return Ok(None) };
			let entry = track.entries[track.next];
			track.next += 1;

			let Ok(head) = self.read_at(entry.pos, 8) else { continue };
			let size = le32(&head, 4).unwrap_or(0);
			if stream_number(&head[0..4]) != Some(number) || size > MAX_CHUNK {
				continue;
			}
			let size = (u64::from(size)).min(self.file_end.saturating_sub(entry.pos + 8));
			let Ok(data) = self.read_at(entry.pos + 8, size as usize) else { continue };
			// FFmpeg's MPEG-4 parser also flags chunks whose first VOP is
			// intra (Xvid's placeholder after a packed I frame among them).
			let intra = self.tracks[number].as_ref().is_some_and(|t| t.codec == "mpeg4")
				&& sniff_keyframe("mpeg4", &data);
			if let Some(packet) = self.emit(number, data, entry.start, entry.keyframe || intra) {
				return Ok(Some(packet));
			}
			if let Some(packet) = self.queue.pop_front() {
				return Ok(Some(packet));
			}
		}
	}

	/// The next chunk in file order.
	fn read_sequential(&mut self) -> Result<Option<Packet>> {
		loop {
			let Mode::Sequential { pos } = self.mode else { return Ok(None) };
			if pos >= self.file_end {
				return Ok(None);
			}
			let head = match self.read_next(pos, 8) {
				Ok(h) => h,
				Err(_) => return Ok(None),
			};
			let id: [u8; 4] = head[0..4].try_into().unwrap_or_default();
			let size = u64::from(le32(&head, 4).unwrap_or(0));
			let padded = size + (size & 1);
			// Lists and RIFF forms are entered: their chunks follow.
			if &id == b"LIST" || &id == b"RIFF" {
				self.mode = Mode::Sequential { pos: pos + 12 };
				if self.read_next(pos + 8, 4).is_err() {
					return Ok(None);
				}
				continue;
			}
			let next = pos + 8 + padded;
			self.mode = Mode::Sequential { pos: next };
			let number = stream_number(&id).filter(|n| self.tracks.get(*n).is_some_and(|t| t.is_some()));
			let Some(number) =
				number.filter(|_| &id[2..4] != b"pc" && size > 0 && size <= u64::from(MAX_CHUNK))
			else {
				// Index chunks, padding, junk; or a broken size, which
				// ends the stream rather than being trusted.
				if size > self.file_end.saturating_sub(pos) {
					return Ok(None);
				}
				continue;
			};
			let size = size.min(self.file_end.saturating_sub(pos + 8));
			let Ok(data) = self.read_next(pos + 8, size as usize) else { return Ok(None) };
			let Some(Some(track)) = self.tracks.get_mut(number) else { continue };
			let start = track.cum;
			track.cum += track.duration_of(size as u32);
			let keyframe = track.kind != StreamKind::Video || sniff_keyframe(&track.codec, &data);
			if let Some(packet) = self.emit(number, data, start, keyframe) {
				return Ok(Some(packet));
			}
			if let Some(packet) = self.queue.pop_front() {
				return Ok(Some(packet));
			}
		}
	}

	/// Reads `len` bytes at `pos`, skipping forward by reading when the
	/// input cannot seek.
	fn read_next(&mut self, pos: u64, len: usize) -> Result<Vec<u8>> {
		if self.io_pos != pos {
			if self.io.seek(pos).is_err() {
				if self.io_pos > pos {
					return Err(Message::Container("avi: cannot seek backwards"));
				}
				skip(&mut *self.io, pos - self.io_pos)?;
			}
			self.io_pos = pos;
		}
		let mut buf = vec![0u8; len];
		let n = read_exact_or_eof(&mut *self.io, &mut buf);
		match n {
			Ok(n) if n == len => {
				self.io_pos = pos + len as u64;
				Ok(buf)
			}
			_ => {
				self.io_pos = u64::MAX;
				Err(Message::Container("avi: unexpected end of file"))
			}
		}
	}
}

/// Parses `hdrl`: the main header and each stream list.
fn parse_header_list(hdrl: &[u8]) -> Result<(MainHeader, Vec<StreamList>)> {
	let mut main = MainHeader::default();
	let mut lists = Vec::new();
	for (id, body) in chunks(hdrl) {
		match &id {
			b"avih" => main.micro_sec_per_frame = le32(body, 0).unwrap_or(0),
			b"LIST" if body.get(0..4) == Some(b"strl") => {
				if lists.len() >= MAX_STREAMS {
					return Err(Message::Container("avi: too many streams"));
				}
				lists.push(parse_stream_list(&body[4..]));
			}
			_ => {}
		}
	}
	Ok((main, lists))
}

fn parse_stream_list(strl: &[u8]) -> StreamList {
	let mut list = StreamList {
		kind_tag: [0; 4],
		handler: [0; 4],
		scale: 0,
		rate: 0,
		start: 0,
		length: 0,
		sample_size: 0,
		format: Vec::new(),
		name: None,
		index: None,
	};
	for (id, body) in chunks(strl) {
		match &id {
			b"strh" => {
				if let Some(t) = body.get(0..4) {
					list.kind_tag.copy_from_slice(t);
				}
				if let Some(h) = body.get(4..8) {
					list.handler.copy_from_slice(h);
				}
				list.scale = le32(body, 20).unwrap_or(0);
				list.rate = le32(body, 24).unwrap_or(0);
				list.start = le32(body, 28).unwrap_or(0);
				list.length = le32(body, 32).unwrap_or(0);
				list.sample_size = le32(body, 44).unwrap_or(0);
			}
			b"strf" => list.format = body.to_vec(),
			b"strn" => {
				let end = body.iter().position(|&b| b == 0).unwrap_or(body.len());
				let name = String::from_utf8_lossy(&body[..end]).trim().to_string();
				list.name = (!name.is_empty()).then_some(name);
			}
			b"indx" => list.index = Some(body.to_vec()),
			_ => {}
		}
	}
	list
}

/// Builds the track and stream for a stream list, or `None` for streams
/// RMP does not expose (unknown codecs, text, data).
fn make_track(list: &StreamList, main: &MainHeader, id: StreamId) -> Option<(Track, Stream)> {
	let (mut scale, mut rate) = (list.scale, list.rate);
	if scale == 0 || rate == 0 {
		// FFmpeg's fallback for broken muxers.
		if main.micro_sec_per_frame > 0 {
			(scale, rate) = (main.micro_sec_per_frame, 1_000_000);
		} else {
			(scale, rate) = (1, 25);
		}
	}
	let mut initial = u64::from(list.start);
	// FFmpeg: "crazy start time" (over an hour) is ignored.
	if initial > 3600 * u64::from(rate) / u64::from(scale) {
		initial = 0;
	}
	let mut track = Track {
		stream_id: id,
		kind: StreamKind::Other,
		codec: String::new(),
		scale,
		rate,
		sample_size: list.sample_size,
		block_align: 0,
		initial: 0,
		entries: Vec::new(),
		next: 0,
		cum: 0,
		reframe: None,
	};
	let mut stream = match &list.kind_tag {
		b"vids" => {
			let bih = BitmapInfoHeader::parse(&list.format)?;
			// The handler FourCC names the codec in a few files whose
			// `biCompression` is unknown.
			let codec = bih.codec().or_else(|| crate::container::vfw::codec_for_fourcc(list.handler))?;
			track.kind = StreamKind::Video;
			track.sample_size = 0;
			let mut stream = Stream::video(id, bih.width, bih.height, "yuv420p", CodecId::new(codec));
			stream.parameters.pixel_format = None;
			// The extradata, without the odd padding byte some muxers add.
			let mut extradata = bih.extradata;
			if extradata.len() & 1 == 1 && extradata.last() == Some(&0) {
				extradata.pop();
			}
			stream.parameters.extradata = extradata;
			stream
		}
		b"auds" => {
			let f = &list.format;
			let mut tag = le16(f, 0)?;
			let channels = le16(f, 2)?;
			let sample_rate = le32(f, 4)?;
			let byte_rate = le32(f, 8)?;
			let block_align = le16(f, 12)?;
			let bits = le16(f, 14).unwrap_or(0);
			let cb_size = le16(f, 16).unwrap_or(0) as usize;
			let extension = f.get(18..(18 + cb_size).min(f.len())).unwrap_or_default();
			if tag == 0xFFFE {
				tag = le16(extension, 6)?;
			}
			let codec = audio_codec(tag, bits)?;
			if channels == 0 || channels > 255 || sample_rate == 0 {
				return None;
			}
			track.kind = StreamKind::Audio;
			track.block_align = u32::from(block_align);
			if track.sample_size > 0 && block_align > 0 && track.sample_size != u32::from(block_align) {
				track.sample_size = u32::from(block_align);
			}
			let mut stream = Stream::audio(id, sample_rate, channels as u8, CodecId::new(codec));
			stream.parameters.bitrate = byte_rate.checked_mul(8);
			if bits > 0 && bits <= 64 {
				stream.parameters.bits_per_sample = Some(bits as u8);
			}
			if tag != 0xFFFE && !extension.is_empty() && !matches!(codec, "mp3" | "mp2") {
				stream.parameters.extradata = extension.to_vec();
			}
			if let Some(format) = EsFormat::for_codec(codec) {
				track.reframe =
					Some(Reframe { reframer: Reframer::new(format), sample_rate, next_sample: None });
				stream.time_base = TimeBase::new(1, sample_rate);
			}
			stream
		}
		_ => return None,
	};
	track.codec = stream.parameters.codec.id.clone();
	track.initial =
		if track.sample_size > 0 { initial * u64::from(track.sample_size) } else { initial };
	if track.reframe.is_none() {
		stream.time_base = track.time_base();
	}
	if let Some(name) = &list.name {
		stream.metadata.title = Some(name.clone());
	}
	Some((track, stream))
}

impl Demuxer for AviDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		if let Some(packet) = self.queue.pop_front() {
			return Ok(Some(packet));
		}
		if self.eof {
			return Ok(None);
		}
		let packet = match self.mode {
			Mode::Indexed => self.read_indexed()?,
			Mode::Sequential { .. } => self.read_sequential()?,
		};
		if packet.is_some() {
			return Ok(packet);
		}
		self.eof = true;
		self.finish();
		Ok(self.queue.pop_front())
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err("invalid seek time".into());
		}
		self.queue.clear();
		self.eof = false;
		for track in self.tracks.iter_mut().flatten() {
			if let Some(r) = &mut track.reframe {
				r.reframer.reset();
				r.next_sample = None;
			}
		}
		match self.mode {
			Mode::Sequential { .. } => {
				if time > 0.0 {
					return Err(Message::Container("avi: cannot seek in a file without an index"));
				}
				self.mode = Mode::Sequential { pos: self.movi_start };
				for track in self.tracks.iter_mut().flatten() {
					track.cum = 0;
				}
				Ok(())
			}
			Mode::Indexed => {
				let seconds_of = |t: &Track, e: &Entry| {
					t.units(e.start + t.initial) as f64 * f64::from(t.scale) / f64::from(t.rate)
				};
				// Video goes back to the keyframe at or before `time`; the
				// other streams start at that keyframe's time.
				let mut target = time;
				for track in self.tracks.iter_mut().flatten() {
					if track.kind != StreamKind::Video {
						continue;
					}
					let after = track.entries.partition_point(|e| seconds_of(track, e) <= time);
					let key = track.entries[..after].iter().rposition(|e| e.keyframe).unwrap_or(0);
					track.next = key;
					if let Some(e) = track.entries.get(key) {
						target = target.min(seconds_of(track, e));
					}
				}
				for track in self.tracks.iter_mut().flatten() {
					if track.kind == StreamKind::Video {
						continue;
					}
					let after = track.entries.partition_point(|e| seconds_of(track, e) <= target);
					track.next = after.saturating_sub(1);
				}
				Ok(())
			}
		}
	}

	fn duration(&self) -> Time {
		let base = TimeBase::new(1, 1000);
		self
			.streams
			.iter()
			.filter_map(|s| s.duration.and_then(|d| d.rescale(base)))
			.max()
			.unwrap_or(Time::zero(base))
	}

	fn metadata(&self) -> &Metadata {
		&self.metadata
	}

	fn streams(&self) -> &StreamSet {
		&self.streams
	}
}

fn read_exact(io: &mut dyn Io, buf: &mut [u8]) -> Result<()> {
	match read_exact_or_eof(io, buf)? {
		n if n == buf.len() => Ok(()),
		_ => Err(Message::Container("avi: unexpected end of file")),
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

fn skip(io: &mut dyn Io, mut n: u64) -> Result<()> {
	let mut buf = [0u8; 4096];
	while n > 0 {
		let chunk = (buf.len() as u64).min(n) as usize;
		let got = io.read(&mut buf[..chunk])?;
		if got == 0 {
			return Err(Message::Container("avi: unexpected end of file"));
		}
		n -= got as u64;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn stream_numbers() {
		assert_eq!(stream_number(b"01wb"), Some(1));
		assert_eq!(stream_number(b"12dc"), Some(12));
		assert_eq!(stream_number(b"ix00"), None);
	}

	#[test]
	fn chunk_iteration_stops_at_truncation() {
		let mut data = Vec::new();
		data.extend_from_slice(b"abcd");
		data.extend_from_slice(&3u32.to_le_bytes());
		data.extend_from_slice(&[1, 2, 3, 0]);
		data.extend_from_slice(b"efgh");
		data.extend_from_slice(&100u32.to_le_bytes());
		let got: Vec<_> = chunks(&data).collect();
		assert_eq!(got.len(), 1);
		assert_eq!(got[0].1, &[1, 2, 3]);
	}
}
