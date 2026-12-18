//! VobSub subtitles (`.idx` + `.sub`, FFmpeg's `vobsub` demuxer in
//! `libavformat/mpeg.c`).
//!
//! The `.idx` text file holds the header the decoder needs (`size:`,
//! `palette:` and the other lines before the first `id:`, passed on as
//! extradata) and, per language (`id: en, index: 0`), one
//! `timestamp: hh:mm:ss:mmm, filepos: 1a2b3c` line per subpicture. The
//! `.sub` file next to it is an MPEG program stream whose private stream 1
//! packets with sub-id `0x20 + index` carry the SPUs. Each packet here is
//! one whole SPU, gathered from the PES packets from its `filepos` up to
//! the next entry's, with the `.idx` time (plus `delay:`) in milliseconds.

use crate::container::mpegps::demuxer::parse_pes;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, RawValue, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::Io;
use crate::message::{Message, Result};

const TIME_BASE: TimeBase = TimeBase::new(1, 1000);
/// Most `.sub` bytes read for one SPU (an SPU is at most 64 KiB, plus the
/// pack and PES headers around its pieces).
const MAX_READ: u64 = 256 << 10;

/// The first line of every `.idx` file.
pub fn looks_like_idx(data: &[u8]) -> bool {
	data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data).starts_with(b"# VobSub index file")
}

/// Where the `.sub` file of the `.idx` at `location` is: the same name
/// with the extension changed (FFmpeg replaces a trailing `idx`, keeping
/// its case).
pub fn sub_location(location: &str) -> Option<String> {
	let (path, query) = match location.find(['?', '#']) {
		Some(at) if location.contains("://") => location.split_at(at),
		_ => (location, ""),
	};
	let stem = path.len().checked_sub(3).filter(|&i| path.is_char_boundary(i))?;
	let sub = match &path[stem..] {
		"idx" => "sub",
		"IDX" => "SUB",
		e if e.eq_ignore_ascii_case("idx") => "sub",
		_ => return None,
	};
	Some(format!("{}{sub}{query}", &path[..stem]))
}

/// One `timestamp:` line.
#[derive(Debug, Clone, Copy)]
struct Entry {
	pts: i64,
	pos: u64,
}

struct Track {
	/// `index:` of its `id:` line: the low 5 bits of the PES sub-id.
	index: u8,
	/// Sorted by position (FFmpeg's `SUB_SORT_POS_TS`).
	entries: Vec<Entry>,
	next: usize,
}

pub struct VobSubDemuxer {
	sub: Box<dyn Io>,
	sub_size: Option<u64>,
	tracks: Vec<Track>,
	streams: StreamSet,
	metadata: Metadata,
	duration: Time,
}

impl VobSubDemuxer {
	/// `idx` is the index file, `sub` the program stream next to it.
	pub fn new(mut idx: Box<dyn Io>, sub: Box<dyn Io>) -> Result<Self> {
		let mut text = Vec::new();
		let mut buf = [0u8; 16 << 10];
		loop {
			let n = idx.read(&mut buf)?;
			if n == 0 {
				break;
			}
			text.extend_from_slice(&buf[..n]);
		}
		if !looks_like_idx(&text) {
			return Err(Message::Container("vobsub: not a VobSub index file"));
		}
		let parsed = parse_idx(&String::from_utf8_lossy(&text))?;
		let mut streams = StreamSet::default();
		let mut tracks = Vec::new();
		let mut last = 0i64;
		for (n, t) in parsed.tracks.into_iter().enumerate() {
			let mut stream = Stream::subtitle(StreamId(n), CodecId::new("dvd_subtitle"));
			stream.time_base = TIME_BASE;
			stream.parameters.extradata = parsed.header.clone().into_bytes();
			stream.metadata.raw.insert("language".into(), RawValue::String(t.language));
			if let Some(alt) = t.alt {
				stream.metadata.title = Some(alt);
			}
			if parsed.langidx == Some(n) {
				stream.metadata.raw.insert("default".into(), RawValue::String("1".into()));
			}
			let mut entries = t.entries;
			last = entries.iter().map(|e| e.pts).fold(last, i64::max);
			// Stable, so equal positions keep their file order.
			entries.sort_by_key(|e| e.pos);
			streams.add(stream);
			tracks.push(Track { index: t.index, entries, next: 0 });
		}
		if tracks.is_empty() {
			return Err(Message::Container("vobsub: no subtitles in the index"));
		}
		let sub_size = sub.size().ok();
		Ok(Self {
			sub,
			sub_size,
			tracks,
			streams,
			metadata: Metadata::default(),
			duration: Time::new(last.max(0) as u64, TIME_BASE),
		})
	}

	/// The PES payloads of track `t` from `pos`, within `limit` bytes.
	fn spu(&mut self, t: usize, pos: u64, limit: u64) -> Result<Vec<u8>> {
		self.sub.seek(pos)?;
		let mut data = vec![0u8; limit.min(MAX_READ) as usize];
		let mut got = 0;
		while got < data.len() {
			let n = self.sub.read(&mut data[got..])?;
			if n == 0 {
				break;
			}
			got += n;
		}
		data.truncate(got);
		Ok(gather(&data, 0x20 | self.tracks[t].index))
	}
}

/// FFmpeg's `vobsub_read_packet` loop: the payloads of the PES packets of
/// sub-stream `sub` from the start of `data`, stopping at the first packet
/// of another stream or one that would run past the end.
fn gather(data: &[u8], sub: u8) -> Vec<u8> {
	let mut out = Vec::new();
	let mut at = 0;
	// Each step skips to the next start code (pack headers, padding, junk).
	while let Some(start) = data[at..].windows(3).position(|w| w == [0, 0, 1]).map(|i| at + i) {
		let Some(&code) = data.get(start + 3) else { break };
		let end = match code {
			0xBA => {
				// MPEG-2 pack header with its stuffing, or MPEG-1's.
				let Some(&b) = data.get(start + 4) else { break };
				if b & 0xC0 == 0x40 {
					let Some(&s) = data.get(start + 13) else { break };
					start + 14 + usize::from(s & 7)
				} else {
					start + 12
				}
			}
			0xBB..=0xFF => {
				let Some(len) = data.get(start + 4..start + 6) else { break };
				let end = start + 6 + usize::from(u16::from_be_bytes([len[0], len[1]]));
				if end > data.len() {
					break;
				}
				if code == 0xBD {
					let Some(info) = parse_pes(&data[start..end]) else { break };
					if info.key.sub != sub {
						break;
					}
					// The payload starts with the sub-id byte.
					let payload = &data[start..end][info.payload];
					out.extend_from_slice(payload.get(1..).unwrap_or(&[]));
				} else if code != 0xBE && code != 0xBB && code != 0xBF {
					// Video or audio in a .sub: not ours.
					break;
				}
				end
			}
			_ => start + 4,
		};
		at = end;
	}
	out
}

#[derive(Debug, Default)]
struct IdxTrack {
	language: String,
	index: u8,
	alt: Option<String>,
	entries: Vec<Entry>,
}

#[derive(Debug, Default)]
struct Idx {
	/// Lines before the first `id:`, `#` comments left out.
	header: String,
	tracks: Vec<IdxTrack>,
	langidx: Option<usize>,
}

/// `hh:mm:ss:mmm` in milliseconds.
fn clock(s: &str) -> Option<i64> {
	let mut parts = s.trim().splitn(4, ':').map(|p| p.trim().parse::<i64>().ok());
	let (h, m, sec, ms) = (parts.next()??, parts.next()??, parts.next()??, parts.next()??);
	Some((h * 3600 + m * 60 + sec) * 1000 + ms)
}

fn parse_idx(text: &str) -> Result<Idx> {
	let mut idx = Idx::default();
	let mut header_parsed = false;
	let mut delay = 0i64;
	// The current `id:` (language, index) and `alt:`.
	let mut id: Option<(String, u8)> = None;
	let mut alt: Option<String> = None;
	// Whether the last track was made for the current `id:`.
	let mut open = false;
	for line in text.lines() {
		let line = line.trim_start_matches('\u{feff}').trim_end();
		if let Some(rest) = line.strip_prefix("id:") {
			let Some((language, index)) = rest.split_once(',') else { continue };
			let Some(index) =
				index.trim().strip_prefix("index:").and_then(|i| i.trim().parse::<u8>().ok())
			else {
				continue;
			};
			id = Some((language.trim().to_string(), index & 0x1f));
			alt = None;
			open = false;
			header_parsed = true;
		} else if let Some(rest) = line.strip_prefix("timestamp:") {
			let Some((language, index)) = id.clone() else {
				return Err(Message::Container("vobsub: timestamp before any id: line"));
			};
			let Some((time, pos)) = rest.split_once(',') else { continue };
			let (Some(time), Some(pos)) = (
				clock(time),
				pos.trim().strip_prefix("filepos:").and_then(|p| u64::from_str_radix(p.trim(), 16).ok()),
			) else {
				continue;
			};
			if !open {
				idx.tracks.push(IdxTrack { language, index, alt: alt.clone(), entries: Vec::new() });
				open = true;
			}
			if let Some(t) = idx.tracks.last_mut() {
				t.entries.push(Entry { pts: time + delay, pos });
			}
		} else if let Some(rest) = line.strip_prefix("alt:") {
			alt = Some(rest.trim_start().to_string());
			header_parsed = true;
		} else if let Some(rest) = line.strip_prefix("delay:") {
			let rest = rest.trim_start();
			let (sign, rest) = match rest.strip_prefix('-') {
				Some(r) => (-1, r),
				None => (1, rest.strip_prefix('+').unwrap_or(rest)),
			};
			if let Some(ms) = clock(rest) {
				delay = ms * sign;
			}
		} else if let Some(rest) = line.strip_prefix("langidx:") {
			idx.langidx = rest.trim().parse().ok();
		} else if !header_parsed && !line.is_empty() && !line.starts_with('#') {
			idx.header.push_str(line);
			idx.header.push('\n');
		}
	}
	Ok(idx)
}

impl Demuxer for VobSubDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			// The track whose next entry comes first.
			let Some(t) = (0..self.tracks.len())
				.filter(|&t| self.tracks[t].next < self.tracks[t].entries.len())
				.min_by_key(|&t| {
					let track = &self.tracks[t];
					(track.entries[track.next].pts, t)
				})
			else {
				return Ok(None);
			};
			let track = &mut self.tracks[t];
			let entry = track.entries[track.next];
			track.next += 1;
			let limit = match track.entries.get(track.next) {
				Some(next) => next.pos.saturating_sub(entry.pos),
				None => self.sub_size.map_or(0xffff, |s| s.saturating_sub(entry.pos)),
			};
			let data = self.spu(t, entry.pos, limit)?;
			if data.is_empty() {
				continue;
			}
			let mut packet = Packet::new(StreamId(t), data);
			// Negative times (a negative delay) clamp to zero.
			packet.pts = Some(Time::new(entry.pts.max(0) as u64, TIME_BASE));
			packet.dts = packet.pts;
			packet.keyframe = true;
			return Ok(Some(packet));
		}
	}

	/// Goes to the last subpicture of each track starting at or before
	/// `time`, so the one on screen then is shown.
	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("invalid seek time"));
		}
		let ms = (time * 1000.0).round() as i64;
		for track in &mut self.tracks {
			let best =
				track.entries.iter().enumerate().filter(|(_, e)| e.pts <= ms).max_by_key(|(_, e)| e.pts);
			track.next = match best {
				Some((i, _)) => i,
				None => track.entries.iter().position(|e| e.pts > ms).unwrap_or(track.entries.len()),
			};
		}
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

#[cfg(test)]
mod tests {
	use super::*;

	const IDX: &str = "# VobSub index file, v7 (do not modify this line!)\n\
		# comment\n\
		size: 720x480\n\
		palette: 000000, ffffff, 808080, ff0000, 00ff00, 0000ff, ffff00, 00ffff, ff00ff, 101010, 202020, 303030, 404040, 505050, 606060, 707070\n\
		\n\
		langidx: 1\n\
		id: en, index: 0\n\
		timestamp: 00:00:01:000, filepos: 000000000\n\
		timestamp: 00:00:03:500, filepos: 000000800\n\
		id: fr, index: 1\n\
		alt: Français\n\
		delay: -00:00:00:250\n\
		timestamp: 00:01:00:000, filepos: 000001000\n";

	#[test]
	fn index_lines() {
		let idx = parse_idx(IDX).unwrap();
		assert!(idx.header.starts_with("size: 720x480\npalette: 000000, ffffff"));
		assert!(!idx.header.contains('#'));
		assert_eq!(idx.langidx, Some(1));
		assert_eq!(idx.tracks.len(), 2);
		assert_eq!(idx.tracks[0].language, "en");
		let en: Vec<_> = idx.tracks[0].entries.iter().map(|e| (e.pts, e.pos)).collect();
		assert_eq!(en, [(1000, 0), (3500, 0x800)]);
		assert_eq!(idx.tracks[1].index, 1);
		assert_eq!(idx.tracks[1].alt.as_deref(), Some("Français"));
		assert_eq!(idx.tracks[1].entries[0].pts, 59_750);
	}

	#[test]
	fn sub_file_name() {
		assert_eq!(sub_location("/a/movie.idx").as_deref(), Some("/a/movie.sub"));
		assert_eq!(sub_location("MOVIE.IDX").as_deref(), Some("MOVIE.SUB"));
		assert_eq!(sub_location("https://x/m.idx?t=1").as_deref(), Some("https://x/m.sub?t=1"));
		assert_eq!(sub_location("movie.txt"), None);
	}

	/// A pack header and a private stream 1 PES with `payload` behind
	/// sub-id `sub`.
	fn pack(sub: u8, pts: Option<u64>, payload: &[u8]) -> Vec<u8> {
		let mut v = vec![0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 1, 0x89, 0xC3, 0xF8];
		let header: Vec<u8> = match pts {
			Some(p) => vec![
				0x21 | ((p >> 29) as u8 & 0x0E),
				(p >> 22) as u8,
				((p >> 14) as u8 & 0xFE) | 1,
				(p >> 7) as u8,
				((p << 1) as u8) | 1,
			],
			None => Vec::new(),
		};
		let len = 3 + header.len() + 1 + payload.len();
		v.extend_from_slice(&[0, 0, 1, 0xBD, (len >> 8) as u8, len as u8, 0x81]);
		v.push(if pts.is_some() { 0x80 } else { 0 });
		v.push(header.len() as u8);
		v.extend_from_slice(&header);
		v.push(sub);
		v.extend_from_slice(payload);
		v
	}

	#[test]
	fn gathers_one_streams_pieces() {
		let mut sub = pack(0x20, Some(90_000), b"abc");
		sub.extend(pack(0x20, None, b"def"));
		sub.extend(pack(0x21, None, b"other"));
		sub.extend(pack(0x20, None, b"late"));
		assert_eq!(gather(&sub, 0x20), b"abcdef");
		assert_eq!(gather(&sub, 0x21), b"");
	}

	#[test]
	fn packets_in_time_order() {
		let mut sub = vec![0u8; 0x1800];
		for (pos, s, data) in [(0usize, 0x20, b"one"), (0x800, 0x20, b"two"), (0x1000, 0x21, b"tri")] {
			let p = pack(s, Some(0), data);
			sub[pos..pos + p.len()].copy_from_slice(&p);
		}
		let mut d = VobSubDemuxer::new(
			Box::new(crate::io::MemoryIo::from_vec(IDX.as_bytes().to_vec())),
			Box::new(crate::io::MemoryIo::from_vec(sub)),
		)
		.unwrap();
		assert_eq!(d.streams().streams.len(), 2);
		assert_eq!(d.streams().streams[1].metadata.title.as_deref(), Some("Français"));
		let mut got = Vec::new();
		while let Some(p) = d.read().unwrap() {
			got.push((p.stream_id.0, p.pts.unwrap().ticks(), p.data));
		}
		assert_eq!(
			got,
			[(0, 1000, b"one".to_vec()), (0, 3500, b"two".to_vec()), (1, 59_750, b"tri".to_vec())]
		);
		d.seek(3.6).unwrap();
		assert_eq!(d.read().unwrap().unwrap().data, b"two");
	}
}
