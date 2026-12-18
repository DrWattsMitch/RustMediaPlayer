use std::collections::VecDeque;

use super::guid::{self, Guid};
use crate::container::vfw::BitmapInfoHeader;
use crate::core::{
	CodecId, Demuxer, Metadata, Packet, RawValue, Stream, StreamId, StreamSet, Time, TimeBase,
};
use crate::io::{BufferedReader, Io};
use crate::message::{Message, Result};

/// Header objects larger than this are refused (real headers are a few
/// KiB, rarely more than a few hundred with embedded artwork).
const MAX_HEADER: u64 = 64 << 20;
/// FFmpeg's `FRAME_HEADER_SIZE`.
const FRAME_HEADER_SIZE: i64 = 6;
/// FFmpeg reads at most this many bytes looking for a packet sync when the
/// file uses standard error correction.
const SYNC_SEARCH: usize = 32768;
/// Largest data packet accepted (FFmpeg allows up to 2^29; real files use
/// a few KiB).
const MAX_PACKET: u64 = 1 << 22;
/// Payload objects of 16 MiB or more are invalid (FFmpeg's check).
const MAX_OBJECT: u32 = 1 << 24;
const TIME_BASE: TimeBase = TimeBase::new(1, 1000);

/// A payload extension system declared for a stream (`ASFPayload`).
#[derive(Debug, Clone, Copy, Default)]
struct PayloadExt {
	kind: u8,
	size: u16,
}

/// Per ASF stream number state (`ASFStream`).
#[derive(Debug, Clone, Default)]
struct AsfStream {
	/// Index in [`StreamSet`], if the stream is exposed.
	index: Option<usize>,
	is_audio: bool,
	is_video: bool,
	/// `block_align` of a WMA stream: payloads are split into superframes.
	split: usize,
	payload_ext: Vec<PayloadExt>,
	ds_span: u8,
	ds_packet_size: u16,
	ds_chunk_size: u16,
	// Reassembly of the current media object.
	pkt: Vec<u8>,
	pkt_live: bool,
	pkt_ts: Option<i64>,
	pkt_key: bool,
	pkt_clean: bool,
	frag_offset: usize,
	packet_obj_size: u32,
	skip_to_key: bool,
}

/// Little-endian reader over a byte slice whose reads past the end give
/// zeros and still advance, like FFmpeg's `avio_r8` at EOF.
struct Cur<'a> {
	data: &'a [u8],
	pos: i64,
}

impl<'a> Cur<'a> {
	fn new(data: &'a [u8]) -> Self {
		Self { data, pos: 0 }
	}

	fn u8(&mut self) -> u32 {
		let v = usize::try_from(self.pos).ok().and_then(|p| self.data.get(p)).copied().unwrap_or(0);
		self.pos += 1;
		u32::from(v)
	}

	fn u16(&mut self) -> u32 {
		self.u8() | self.u8() << 8
	}

	fn u32(&mut self) -> u32 {
		self.u16() | self.u16() << 16
	}

	fn u64(&mut self) -> u64 {
		u64::from(self.u32()) | u64::from(self.u32()) << 32
	}

	fn guid(&mut self) -> Guid {
		std::array::from_fn(|_| self.u8() as u8)
	}

	fn skip(&mut self, n: i64) {
		self.pos += n;
	}

	fn eof(&self) -> bool {
		self.pos >= self.data.len() as i64
	}

	fn bytes(&self, n: usize) -> &'a [u8] {
		let start = usize::try_from(self.pos).unwrap_or(usize::MAX).min(self.data.len());
		&self.data[start..(start + n).min(self.data.len())]
	}

	/// UTF-16LE string of `len` bytes (`avio_get_str16le`), up to a NUL.
	fn str16(&mut self, len: usize) -> String {
		let raw = self.bytes(len);
		self.skip(len as i64);
		let units: Vec<u16> = raw
			.chunks_exact(2)
			.map(|c| u16::from_le_bytes([c[0], c[1]]))
			.take_while(|&u| u != 0)
			.collect();
		String::from_utf16_lossy(&units)
	}
}

/// FFmpeg's `DO_2BITS`: a 0-, 1-, 2- or 4-byte field selected by two bits.
fn two_bits(c: &mut Cur, bits: u32, default: u32, rsize: &mut i64) -> u32 {
	match bits & 3 {
		3 => {
			*rsize += 4;
			c.u32()
		}
		2 => {
			*rsize += 2;
			c.u16()
		}
		1 => {
			*rsize += 1;
			c.u8()
		}
		_ => default,
	}
}

/// FFmpeg codec name for an ASF video FourCC.
fn video_codec(fourcc: [u8; 4]) -> Option<&'static str> {
	let upper = fourcc.map(|b| b.to_ascii_uppercase());
	Some(match &upper {
		b"WMV1" => "wmv1",
		b"WMV2" => "wmv2",
		b"WMV3" | b"WMVP" => "wmv3",
		b"WVC1" | b"WMVA" | b"WVP2" => "vc1",
		b"MP43" | b"DIV3" => "msmpeg4v3",
		b"MP42" => "msmpeg4v2",
		b"MPG4" | b"MP41" => "msmpeg4v1",
		b"M4S2" | b"MP4S" | b"XVID" | b"DIVX" | b"DX50" | b"FMP4" => "mpeg4",
		b"H264" | b"AVC1" | b"X264" => "h264",
		b"HEVC" | b"H265" => "hevc",
		_ => return crate::container::vfw::codec_for_fourcc(fourcc),
	})
}

/// FFmpeg codec name for a WAVEFORMATEX tag.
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
		(0x0162, _) => "wmapro",
		(0x0163, _) => "wmalossless",
		(0x000A, _) => "wmavoice",
		(0x2000, _) => "ac3",
		(0x2001, _) => "dts",
		(0xF1AC, _) => "flac",
		_ => return None,
	})
}

pub struct AsfDemuxer {
	reader: BufferedReader,
	metadata: Metadata,
	streams: StreamSet,
	asf: Vec<AsfStream>,
	preroll: i64,
	packet_size: u32,
	min_pktsize: u32,
	data_offset: u64,
	/// End of the data object, if its size is known.
	data_end: Option<u64>,
	duration_ms: u64,
	/// Packets ready to return.
	ready: VecDeque<Packet>,
	/// `uses_std_ecc`: 0 unknown, 1 standard 0x82 0 0 error correction
	/// (packets resynchronise on it), -1 other.
	uses_std_ecc: i8,
	ts_is_pts: bool,
	/// Simple index: data packet number per index interval.
	index: Option<(u64, Vec<u32>)>,
	index_read: bool,
	eof: bool,
}

impl AsfDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut reader = BufferedReader::new(io);
		let head = reader.read_vec(30)?;
		if head[..16] != guid::HEADER {
			return Err(Message::Container("not an ASF file"));
		}
		let header_size = u64::from_le_bytes(head[16..24].try_into().unwrap_or_default());
		if !(30..=MAX_HEADER).contains(&header_size) {
			return Err(Message::Container("ASF header object size invalid"));
		}
		let header = reader.read_vec((header_size - 30) as usize)?;
		let mut demuxer = Self {
			reader,
			metadata: Metadata::default(),
			streams: StreamSet::default(),
			asf: vec![AsfStream::default(); 128],
			preroll: 0,
			packet_size: 0,
			min_pktsize: 0,
			data_offset: 0,
			data_end: None,
			duration_ms: 0,
			ready: VecDeque::new(),
			uses_std_ecc: 0,
			ts_is_pts: false,
			index: None,
			index_read: false,
			eof: false,
		};
		demuxer.parse_header(&header)?;

		// The data object follows the header object.
		let data = demuxer.reader.read_vec(50)?;
		if data[..16] != guid::DATA_HEADER {
			return Err(Message::Container("ASF data object missing"));
		}
		let size = u64::from_le_bytes(data[16..24].try_into().unwrap_or_default());
		let object_start = header_size;
		demuxer.data_offset = demuxer.reader.position();
		if size >= 100 {
			demuxer.data_end = Some(object_start + size);
		}
		if demuxer.streams.streams.is_empty() {
			return Err(Message::Container("ASF file has no supported streams"));
		}
		Ok(demuxer)
	}

	/// Walks the header objects the way `asf_read_header` does: an
	/// extended stream properties object and the header extension are
	/// entered rather than skipped, so objects nested in them are read.
	fn parse_header(&mut self, header: &[u8]) -> Result<()> {
		let mut c = Cur::new(header);
		let mut flags = 0u32;
		let mut play_time = 0u64;
		let mut file_size = 0u64;
		while c.pos + 24 <= header.len() as i64 {
			let gpos = c.pos;
			let g = c.guid();
			let gsize = c.u64();
			if gsize < 24 {
				return Err(Message::Container("ASF header object too small"));
			}
			match g {
				guid::FILE_HEADER => {
					c.guid();
					file_size = c.u64();
					c.u64(); // creation time
					c.u64(); // packet count
					play_time = c.u64();
					c.u64(); // send time
					self.preroll = i64::from(c.u32());
					c.u32();
					flags = c.u32();
					self.min_pktsize = c.u32();
					self.packet_size = c.u32();
					if self.min_pktsize >= 1 << 29 {
						return Err(Message::Container("ASF packet size invalid"));
					}
					c.u32(); // max bitrate
				}
				guid::STREAM_HEADER => {
					let body = c.bytes((gsize - 24).min(header.len() as u64) as usize);
					let duration = if flags & 1 == 0 {
						let fsize = self.reader.size().unwrap_or(0) as i64;
						let declared = file_size as i64;
						let ok =
							fsize <= 0 || declared <= 0 || (fsize - declared).abs() < fsize.min(declared) / 20;
						ok.then(|| (play_time / 10_000) as i64 - self.preroll)
					} else {
						None
					};
					self.parse_stream(body, gsize, duration);
				}
				guid::COMMENT_HEADER => {
					let lens = [c.u16(), c.u16(), c.u16(), c.u16(), c.u16()];
					let keys = ["title", "author", "copyright", "comment"];
					for (key, len) in keys.iter().zip(lens) {
						let v = c.str16(len as usize);
						self.set_tag(key, v);
					}
					c.skip(i64::from(lens[4]));
				}
				guid::EXTENDED_CONTENT_HEADER => {
					let count = c.u16();
					for _ in 0..count {
						let mut name_len = c.u16() as usize;
						name_len += name_len & 1;
						let name = c.str16(name_len);
						let ty = c.u16();
						let mut len = c.u16() as usize;
						if ty == 0 {
							len += len & 1;
						}
						self.read_tag(&mut c, &name, ty, len, 32);
					}
				}
				guid::METADATA_HEADER | guid::METADATA_LIBRARY_HEADER => {
					let count = c.u16();
					for _ in 0..count {
						c.u16(); // language index
						c.u16(); // stream number
						let name_len = c.u16() as usize;
						let ty = c.u16();
						let len = c.u32();
						if len > u32::from(u16::MAX) {
							break;
						}
						let name = c.str16(name_len);
						self.read_tag(&mut c, &name, ty, len as usize, 16);
					}
				}
				guid::EXT_STREAM_HEADER => {
					self.parse_ext_stream(&mut c);
					// An embedded stream properties object may follow.
					continue;
				}
				guid::HEAD1 => {
					c.guid();
					c.skip(6);
					continue;
				}
				_ => {}
			}
			c.pos = gpos + gsize as i64;
		}
		self.duration_ms =
			self.streams.streams.iter().filter_map(|s| s.duration.map(|d| d.ticks())).max().unwrap_or(0);
		Ok(())
	}

	fn set_tag(&mut self, key: &str, value: String) {
		if value.is_empty() {
			return;
		}
		let m = &mut self.metadata;
		match key {
			"title" => m.title = Some(value),
			"author" => m.artist = Some(value),
			"comment" | "Description" => m.comment = Some(value),
			"WM/AlbumTitle" => m.album = Some(value),
			"WM/AlbumArtist" => m.album_artist = Some(value),
			"WM/Genre" => m.genre = Some(value),
			"WM/Year" => m.date = Some(value),
			"WM/TrackNumber" => m.track_number = value.parse().ok(),
			_ => {
				m.raw.insert(key.to_string(), RawValue::String(value));
			}
		}
	}

	/// `get_tag` for string and integer values.
	fn read_tag(&mut self, c: &mut Cur, name: &str, ty: u32, len: usize, bool_size: u32) {
		let start = c.pos;
		let value = match ty {
			0 => Some(c.str16(len)),
			2 => Some(if bool_size == 32 { c.u32() } else { c.u16() }.to_string()),
			3 => Some(c.u32().to_string()),
			4 => Some(c.u64().to_string()),
			5 => Some(c.u16().to_string()),
			_ => None,
		};
		if let Some(v) = value {
			if !name.starts_with("xmp") {
				self.set_tag(name, v);
			}
		}
		c.pos = start + len as i64;
	}

	/// `asf_read_stream_properties`; `body` starts after the object header.
	fn parse_stream(&mut self, body: &[u8], size: u64, duration: Option<i64>) {
		let mut c = Cur::new(body);
		let g = c.guid();
		let (mut audio, video, mjpeg, ext_audio) = match g {
			guid::AUDIO_STREAM => (true, false, false, false),
			guid::VIDEO_STREAM => (false, true, false, false),
			guid::JFIF_MEDIA => (false, true, true, false),
			guid::EXT_STREAM_EMBED_STREAM_HEADER => (false, false, false, true),
			guid::COMMAND_STREAM => return,
			_ => return,
		};
		c.guid();
		c.skip(8);
		let type_specific_size = c.u32() as usize;
		c.u32();
		let id = (c.u16() & 0x7f) as usize;
		c.u32();
		if ext_audio {
			if c.guid() == guid::EXT_STREAM_AUDIO_STREAM {
				audio = true;
				c.guid();
				c.skip(12);
				c.guid();
				c.u32();
			} else {
				return;
			}
		}
		let stream_id = StreamId(self.streams.streams.len());
		let mut stream = if audio {
			let f = c.bytes(type_specific_size);
			if f.len() < 14 {
				return;
			}
			let le16 = |at: usize| f.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]));
			let le32 =
				|at: usize| f.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
			let mut tag = le16(0);
			let channels = le16(2);
			let rate = le32(4);
			let byte_rate = le32(8);
			let block_align = le16(12);
			let bits = le16(14);
			let cb = if f.len() >= 18 { usize::from(le16(16)) } else { 0 };
			let ext = f.get(18..(18 + cb).min(f.len())).unwrap_or_default();
			if tag == 0xFFFE && ext.len() >= 8 {
				tag = u16::from_le_bytes([ext[6], ext[7]]);
			}
			c.skip(type_specific_size as i64);
			let Some(codec) = audio_codec(tag, bits) else { return };
			if channels == 0 || channels > 255 || rate == 0 {
				return;
			}
			let mut s = Stream::audio(stream_id, rate, channels as u8, CodecId::new(codec));
			s.parameters.bitrate = byte_rate.checked_mul(8);
			if bits > 0 && bits <= 64 {
				s.parameters.bits_per_sample = Some(bits as u8);
			}
			if !ext.is_empty() && !matches!(codec, "mp3" | "mp2") {
				s.parameters.extradata = ext.to_vec();
			}
			let st = &mut self.asf[id];
			st.is_audio = true;
			if matches!(codec, "wmav1" | "wmav2") {
				st.split = usize::from(block_align);
			}
			// Audio error correction (spread / descrambling) parameters.
			if size as i64 >= c.pos + 8 + 24 {
				st.ds_span = c.u8() as u8;
				st.ds_packet_size = c.u16() as u16;
				st.ds_chunk_size = c.u16() as u16;
				c.u16();
				c.u8();
			}
			if st.ds_span > 1
				&& (st.ds_chunk_size == 0
					|| st.ds_packet_size / st.ds_chunk_size <= 1
					|| !st.ds_packet_size.is_multiple_of(st.ds_chunk_size))
			{
				st.ds_span = 0;
			}
			s
		} else if video && size as i64 - (c.pos + 24) >= 51 {
			c.u32();
			c.u32();
			c.u8();
			c.u16();
			let bih = c.bytes(body.len());
			let Some(bih) = BitmapInfoHeader::parse(bih) else { return };
			let size_x = u32::from_le_bytes(c.bytes(4).try_into().unwrap_or_default()) as usize;
			let codec = if mjpeg { Some("mjpeg") } else { video_codec(bih.compression) };
			let Some(codec) = codec else { return };
			let mut s = Stream::video(stream_id, bih.width, bih.height, "yuv420p", CodecId::new(codec));
			s.parameters.pixel_format = None;
			let extra = size_x.saturating_sub(40).min(bih.extradata.len());
			if bih.compression != *b"DVR " {
				s.parameters.extradata = bih.extradata[..extra].to_vec();
			}
			self.asf[id].is_video = true;
			s
		} else {
			return;
		};
		stream.time_base = TIME_BASE;
		stream.duration = duration.map(|d| Time::new(d.max(0) as u64, TIME_BASE));
		if let Some(old) = self.asf[id].index {
			// A repeated stream number replaces the earlier stream.
			stream.id = StreamId(old);
			self.streams.streams[old] = stream;
		} else {
			self.asf[id].index = Some(self.streams.streams.len());
			self.streams.add(stream);
		}
	}

	/// `asf_read_ext_stream_properties`: keeps the payload extension
	/// systems, which the payload parser must skip.
	fn parse_ext_stream(&mut self, c: &mut Cur) {
		c.skip(16);
		c.skip(4 * 8);
		let stream_num = c.u16() as usize;
		c.u16(); // language index
		c.u64(); // average time per frame
		let name_count = c.u16();
		let ext_count = c.u16();
		for _ in 0..name_count {
			c.u16();
			let len = c.u16();
			c.skip(i64::from(len));
		}
		let mut exts = Vec::new();
		for _ in 0..ext_count {
			let g = c.guid();
			let size = c.u16() as u16;
			let len = c.u32();
			if len > i32::MAX as u32 {
				return;
			}
			c.skip(i64::from(len));
			if exts.len() < 8 {
				exts.push(PayloadExt { kind: g[0], size });
			}
		}
		if let Some(st) = self.asf.get_mut(stream_num) {
			st.payload_ext = exts;
		}
	}

	/// Reads and parses the next data packet, queueing finished objects.
	/// `false` at the end of the data.
	fn next_packet(&mut self) -> Result<bool> {
		let start = self.reader.position();
		if self.data_end.is_some_and(|end| start >= end) {
			return Ok(false);
		}
		let want = (self.packet_size.max(self.min_pktsize) as usize).clamp(64, MAX_PACKET as usize)
			+ SYNC_SEARCH;
		let buf = self.reader.fill(want)?.to_vec();
		if buf.len() < 11 {
			return Ok(false);
		}
		let used = self.parse_packet(&buf);
		let target = start + used.max(1) as u64;
		self.reader.seek(target)?;
		Ok(true)
	}

	/// `asf_get_packet` + `asf_parse_packet` over one packet at the start of
	/// `buf`. Returns the bytes used.
	fn parse_packet(&mut self, buf: &[u8]) -> i64 {
		let mut c = Cur::new(buf);
		let mut rsize: i64 = 8;
		let (flags, property);
		if self.uses_std_ecc > 0 {
			// Resynchronise on the error correction header.
			let found = buf.windows(3).take(SYNC_SEARCH).position(|w| w == [0x82, 0, 0]);
			match found {
				Some(i) => c.pos = i as i64 + 3,
				None => return buf.len().min(SYNC_SEARCH) as i64,
			}
			flags = c.u8();
			property = c.u8();
			rsize += 3;
		} else {
			let mut b = c.u8();
			if b & 0x80 != 0 {
				rsize += 1;
				let (mut d, mut e) = (0, 0);
				if b & 0x60 == 0 {
					d = c.u8();
					e = c.u8();
					c.skip(i64::from(b & 0xf) - 2);
					rsize += i64::from(b & 0xf);
				}
				if self.uses_std_ecc == 0 {
					self.uses_std_ecc = if b == 0x82 && d == 0 && e == 0 { 1 } else { -1 };
				}
				b = c.u8();
			} else {
				self.uses_std_ecc = -1;
			}
			flags = b;
			property = c.u8();
		}
		let packet_length = two_bits(&mut c, flags >> 5, self.packet_size, &mut rsize);
		two_bits(&mut c, flags >> 1, 0, &mut rsize); // sequence
		let mut padsize = two_bits(&mut c, flags >> 3, 0, &mut rsize);
		if packet_length == 0 || packet_length >= 1 << 29 || padsize >= packet_length {
			return c.pos.max(1);
		}
		let packet_timestamp = i64::from(c.u32());
		c.u16(); // duration
		let (mut segments, segsizetype) = if flags & 1 != 0 {
			let t = c.u8();
			rsize += 1;
			(t & 0x3f, t)
		} else {
			(1, 0x80)
		};
		if rsize > i64::from(packet_length - padsize) {
			return c.pos;
		}
		let mut size_left = i64::from(packet_length - padsize) - rsize;
		if packet_length < self.min_pktsize {
			padsize += self.min_pktsize - packet_length;
		}
		let mut padsize = i64::from(padsize);

		// Payloads.
		let mut time_start: i64 = 0;
		let mut time_delta: i64 = 0;
		let mut multi_size: i64 = 0;
		let mut cur_id: usize = 0;
		let mut frag_offset: i64 = 0;
		let mut frag_size: i64 = 0;
		let mut frag_ts: Option<i64> = None;
		let mut replic_size: i64 = 0;
		let mut key = false;
		loop {
			if size_left < FRAME_HEADER_SIZE || (segments < 1 && time_start == 0) {
				c.skip(size_left + padsize);
				return c.pos;
			}
			if time_start == 0 {
				// `asf_read_frame_header`.
				let mut rs: i64 = 1;
				let num = c.u8();
				segments = segments.saturating_sub(1);
				key = num & 0x80 != 0;
				cur_id = (num & 0x7f) as usize;
				two_bits(&mut c, property >> 4, 0, &mut rs); // sequence
				frag_offset = i64::from(two_bits(&mut c, property >> 2, 0, &mut rs));
				replic_size = i64::from(two_bits(&mut c, property, 0, &mut rs));
				let ok = 'hdr: {
					if rs + replic_size > size_left {
						break 'hdr false;
					}
					if replic_size >= 8 {
						let end = c.pos + replic_size;
						let obj = c.u32();
						if obj >= MAX_OBJECT {
							self.asf[cur_id].packet_obj_size = 0;
							break 'hdr false;
						}
						self.asf[cur_id].packet_obj_size = obj;
						frag_ts = Some(i64::from(c.u32()));
						let exts = self.asf[cur_id].payload_ext.clone();
						for p in exts {
							let size = if p.size == 0xffff { i64::from(c.u16()) } else { i64::from(p.size) };
							let payend = c.pos + size;
							if payend > end {
								break;
							}
							if p.kind == 0x2a {
								c.skip(8);
								let ts0 = c.u64() as i64;
								c.u64();
								frag_ts = (ts0 != -1).then_some(ts0 / 10_000);
								self.ts_is_pts = true;
							}
							c.pos = payend;
						}
						c.pos = end;
						rs += replic_size;
					} else if replic_size == 1 {
						// Grouped payloads: frag_offset is the start time.
						time_start = frag_offset;
						frag_offset = 0;
						frag_ts = Some(packet_timestamp);
						time_delta = i64::from(c.u8());
						rs += 1;
					} else if replic_size != 0 {
						break 'hdr false;
					}
					if flags & 1 != 0 {
						frag_size = i64::from(two_bits(&mut c, segsizetype >> 6, 0, &mut rs));
						if rs > size_left {
							break 'hdr false;
						} else if frag_size > size_left - rs {
							if frag_size > size_left - rs + padsize {
								break 'hdr false;
							}
							let diff = frag_size - (size_left - rs);
							size_left += diff;
							padsize -= diff;
						}
					} else {
						frag_size = size_left - rs;
					}
					if replic_size == 1 {
						multi_size = frag_size;
						if multi_size > size_left {
							break 'hdr false;
						}
					}
					size_left -= rs;
					true
				};
				if !ok {
					time_start = 0;
					segments = 0;
					continue;
				}
				let st = &mut self.asf[cur_id];
				if st.index.is_none() || (!key && st.skip_to_key) {
					time_start = 0;
					c.skip(frag_size);
					size_left -= frag_size;
					continue;
				}
				if frag_offset == 0 {
					st.skip_to_key = false;
				}
			}
			if self.asf[cur_id].frag_offset == 0 && frag_offset != 0 {
				// The start of this object was lost.
				c.skip(frag_size);
				size_left -= frag_size;
				continue;
			}
			if replic_size == 1 {
				frag_ts = Some(time_start);
				time_start += time_delta;
				let obj = c.u8();
				self.asf[cur_id].packet_obj_size = obj;
				frag_size = i64::from(obj);
				size_left -= 1;
				multi_size -= 1;
				if multi_size < frag_size {
					time_start = 0;
					c.skip(multi_size);
					size_left -= multi_size;
					continue;
				}
				multi_size -= frag_size;
			}
			let st = &mut self.asf[cur_id];
			if !st.pkt_live
				|| st.pkt.len() != st.packet_obj_size as usize
				|| st.frag_offset as i64 + frag_size > st.pkt.len() as i64
			{
				// A new object (an unfinished one is dropped).
				st.frag_offset = 0;
				st.pkt = vec![0; st.packet_obj_size as usize];
				st.pkt_live = true;
				st.pkt_ts = frag_ts.map(|t| t - self.preroll);
				st.pkt_clean = false;
				st.pkt_key = key || st.is_audio;
			}
			size_left -= frag_size;
			if size_left < 0 {
				continue;
			}
			let plen = st.pkt.len() as i64;
			if frag_offset >= plen || frag_size > plen - frag_offset {
				continue;
			}
			if frag_offset != st.frag_offset as i64 && !st.pkt_clean {
				let from = st.frag_offset;
				st.pkt[from..].fill(0);
				st.pkt_clean = true;
			}
			let src = c.bytes(frag_size as usize);
			let got = src.len();
			st.pkt[frag_offset as usize..frag_offset as usize + got].copy_from_slice(src);
			c.skip(frag_size);
			if got as i64 != frag_size {
				// End of file inside the fragment.
				if frag_offset + got as i64 == 0 {
					return c.pos;
				}
				if st.ds_span > 1 {
					// Scrambled: the rest of the fragment stays zero.
				} else {
					st.pkt.truncate(frag_offset as usize + got);
				}
			}
			st.frag_offset += if st.ds_span > 1 { frag_size as usize } else { got };
			if st.frag_offset >= st.pkt.len() {
				self.finish_object(cur_id);
			}
		}
	}

	/// Queues a complete media object (descrambled, and split into WMA
	/// superframes).
	fn finish_object(&mut self, id: usize) {
		let st = &mut self.asf[id];
		let mut data = std::mem::take(&mut st.pkt);
		st.pkt_live = false;
		st.frag_offset = 0;
		if st.ds_span > 1 {
			let span = usize::from(st.ds_span);
			let chunk = usize::from(st.ds_chunk_size);
			let packet = usize::from(st.ds_packet_size);
			if data.len() == packet * span {
				let mut out = vec![0u8; data.len()];
				let mut offset = 0;
				while offset < data.len() {
					let off = offset / chunk;
					let row = off / span;
					let col = off % span;
					let idx = row + col * packet / chunk;
					out[offset..offset + chunk].copy_from_slice(&data[idx * chunk..idx * chunk + chunk]);
					offset += chunk;
				}
				data = out;
			}
		}
		let Some(index) = st.index else { return };
		let ts = st.pkt_ts.map(|t| Time::new(t.max(0) as u64, TIME_BASE));
		let key = st.pkt_key;
		let split = st.split;
		if split > 0 && data.len() > split {
			// One WMA superframe per packet; a partial tail is dropped as
			// FFmpeg's decoder does.
			for (i, chunk) in data.chunks_exact(split).enumerate() {
				self.ready.push_back(Packet {
					stream_id: StreamId(index),
					data: chunk.to_vec(),
					pts: if i == 0 { ts } else { None },
					dts: if i == 0 { ts } else { None },
					duration: None,
					keyframe: true,
				});
			}
			return;
		}
		self.ready.push_back(Packet {
			stream_id: StreamId(index),
			data,
			pts: ts,
			dts: ts,
			duration: None,
			keyframe: key,
		});
	}

	/// `asf_reset_header`.
	fn reset(&mut self) {
		self.ready.clear();
		for st in &mut self.asf {
			st.pkt.clear();
			st.pkt_live = false;
			st.packet_obj_size = 0;
			st.frag_offset = 0;
		}
		self.eof = false;
	}

	/// Timestamp (ms, preroll removed) of the data packet at `n`: its
	/// first payload's presentation time (FFmpeg's muxer writes send times
	/// without the preroll, Microsoft's with it), else the send time.
	fn packet_time(&mut self, n: u64) -> Result<Option<i64>> {
		let pos = self.data_offset + n * u64::from(self.packet_size);
		self.reader.seek(pos)?;
		let buf = self.reader.fill(64)?;
		let mut c = Cur::new(buf);
		let mut rsize = 0;
		let mut flags = c.u8();
		if flags & 0x80 != 0 {
			if flags & 0x60 == 0 {
				c.skip(i64::from(flags & 0xf));
			}
			flags = c.u8();
		}
		let property = c.u8();
		two_bits(&mut c, flags >> 5, 0, &mut rsize);
		two_bits(&mut c, flags >> 1, 0, &mut rsize);
		two_bits(&mut c, flags >> 3, 0, &mut rsize);
		let send = i64::from(c.u32());
		c.u16();
		if flags & 1 != 0 {
			c.u8();
		}
		c.u8(); // stream number
		two_bits(&mut c, property >> 4, 0, &mut rsize);
		let offset = two_bits(&mut c, property >> 2, 0, &mut rsize);
		let replic = two_bits(&mut c, property, 0, &mut rsize);
		if c.eof() {
			return Ok(None);
		}
		let t = match replic {
			1 => i64::from(offset),
			r if r >= 8 => {
				c.u32();
				i64::from(c.u32())
			}
			_ => send + self.preroll,
		};
		Ok(Some(t - self.preroll))
	}

	/// Whether the data packet at `n` starts a key video object.
	fn packet_has_video_key(&mut self, n: u64) -> Result<bool> {
		let size = self.packet_size as usize;
		self.reader.seek(self.data_offset + n * size as u64)?;
		let buf = self.reader.fill(size)?;
		let mut c = Cur::new(buf);
		let mut rsize = 0;
		let mut flags = c.u8();
		if flags & 0x80 != 0 {
			if flags & 0x60 == 0 {
				c.skip(i64::from(flags & 0xf));
			}
			flags = c.u8();
		}
		let property = c.u8();
		two_bits(&mut c, flags >> 5, 0, &mut rsize);
		two_bits(&mut c, flags >> 1, 0, &mut rsize);
		let pad = two_bits(&mut c, flags >> 3, 0, &mut rsize);
		c.skip(6);
		let (count, segsize) = if flags & 1 != 0 {
			let t = c.u8();
			(t & 0x3f, t >> 6)
		} else {
			(1, 0)
		};
		let end = size as i64 - i64::from(pad);
		for _ in 0..count {
			if c.pos >= end {
				break;
			}
			let num = c.u8();
			two_bits(&mut c, property >> 4, 0, &mut rsize);
			let offset = two_bits(&mut c, property >> 2, 0, &mut rsize);
			let replic = two_bits(&mut c, property, 0, &mut rsize);
			c.skip(i64::from(replic));
			let len = if flags & 1 != 0 {
				i64::from(two_bits(&mut c, segsize, 0, &mut rsize))
			} else {
				end - c.pos
			};
			let id = (num & 0x7f) as usize;
			if num & 0x80 != 0
				&& offset == 0
				&& replic != 1
				&& self.asf[id].is_video
				&& self.asf[id].index.is_some()
			{
				return Ok(true);
			}
			c.skip(len);
		}
		Ok(false)
	}

	/// Loads the simple index object after the data object, if any.
	fn read_simple_index(&mut self) -> Result<()> {
		self.index_read = true;
		let Some(mut pos) = self.data_end else { return Ok(()) };
		for _ in 0..16 {
			self.reader.seek(pos)?;
			let head = self.reader.fill(56)?;
			if head.len() < 24 {
				return Ok(());
			}
			let g: Guid = head[..16].try_into().unwrap_or_default();
			let size = u64::from_le_bytes(head[16..24].try_into().unwrap_or_default());
			if g == guid::SIMPLE_INDEX_HEADER && head.len() >= 56 {
				let interval = u64::from_le_bytes(head[40..48].try_into().unwrap_or_default());
				let count = u32::from_le_bytes(head[52..56].try_into().unwrap_or_default()) as usize;
				if interval == 0 || count > 1 << 22 {
					return Ok(());
				}
				self.reader.consume(56);
				let raw = self.reader.read_vec(count * 6)?;
				let entries =
					raw.chunks_exact(6).map(|e| u32::from_le_bytes([e[0], e[1], e[2], e[3]])).collect();
				if count > 1 {
					self.index = Some((interval, entries));
				}
				return Ok(());
			}
			if size < 24 {
				return Ok(());
			}
			pos += size;
		}
		Ok(())
	}
}

impl Demuxer for AsfDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			if let Some(p) = self.ready.pop_front() {
				return Ok(Some(p));
			}
			if self.eof || !self.next_packet()? {
				self.eof = true;
				return Ok(None);
			}
		}
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("invalid seek time"));
		}
		self.reset();
		let target = (time * 1000.0) as i64;
		if target == 0 || self.packet_size == 0 {
			return self.reader.seek(self.data_offset);
		}
		if !self.index_read {
			self.read_simple_index()?;
		}
		let packets = self
			.data_end
			.or(self.reader.size())
			.map_or(0, |end| end.saturating_sub(self.data_offset) / u64::from(self.packet_size));
		let mut n = 0;
		if let Some((interval, entries)) = &self.index {
			// Index entry i is at i * interval (100 ns units), preroll
			// included.
			let t = (target + self.preroll) as u64 * 10_000;
			let i = ((t / interval) as usize).min(entries.len() - 1);
			n = u64::from(entries[i]);
		} else if packets > 0 {
			// Binary search on packet send times.
			let (mut lo, mut hi) = (0u64, packets - 1);
			while lo < hi {
				let mid = lo + (hi - lo).div_ceil(2);
				match self.packet_time(mid)? {
					Some(t) if t <= target => lo = mid,
					_ => hi = mid - 1,
				}
			}
			n = lo;
			// Back to the packet starting the key frame before it.
			if self.asf.iter().any(|st| st.is_video && st.index.is_some()) {
				let mut k = n;
				while k > 0 && n - k < 1024 && !self.packet_has_video_key(k)? {
					k -= 1;
				}
				n = k;
			}
		}
		self.reader.seek(self.data_offset + n * u64::from(self.packet_size))?;
		for st in &mut self.asf {
			st.skip_to_key = st.is_video;
		}
		Ok(())
	}

	fn duration(&self) -> Time {
		Time::new(self.duration_ms, TIME_BASE)
	}

	fn metadata(&self) -> &Metadata {
		&self.metadata
	}

	fn streams(&self) -> &StreamSet {
		&self.streams
	}
}
