//! Still images as inputs: JPEG and PNG files, so `rmp -i cover.jpg`
//! opens like any other media file (one `mjpeg` or `png` video stream, one
//! key-frame packet per image).
//!
//! Like FFmpeg's `jpeg_pipe` / `png_pipe` demuxers (`libavformat/img2dec.c`)
//! the input may also hold several images back to back (`cat *.jpg`, raw
//! Motion JPEG `.mjpeg` files): each image is cut at its end — PNG's `IEND`
//! chunk, JPEG's EOI marker after the entropy-coded data — and becomes one
//! frame at FFmpeg's default image rate of 25 fps. Bytes between images
//! that don't start a new one are skipped.

use crate::codecs::image::{self, Kind};
use crate::core::{
	CodecId, Demuxer, HdrMetadata, Hint, Metadata, Muxer, Packet, Parameters, Probe, Stream,
	StreamId, StreamKind, StreamSet, Time, TimeBase,
};
use crate::io::Io;
use crate::message::{Message, Result};

/// FFmpeg's `image2` default frame rate.
const TIME_BASE: TimeBase = TimeBase::new(1, 25);

/// Largest single image accepted, in bytes. Big enough for any real cover
/// or Motion JPEG frame; keeps a corrupt length from buffering a whole disk.
const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// First read, and the floor for later reads (which double the buffer).
const READ_CHUNK: usize = 64 * 1024;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

/// Where the image at the start of a buffer ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scan {
	/// The image is the first `n` bytes.
	Complete(usize),
	/// More data is needed to find the end.
	Incomplete,
	/// The structure is broken at this offset; the image is cut there.
	Broken(usize),
}

fn be16(d: &[u8], at: usize) -> Option<usize> {
	Some(usize::from(u16::from_be_bytes([*d.get(at)?, *d.get(at + 1)?])))
}

/// End of a PNG: the chunk walk up to and including `IEND`.
fn png_end(d: &[u8]) -> Scan {
	let mut at = PNG_SIGNATURE.len();
	loop {
		let Some(head) = d.get(at..at + 8) else { return Scan::Incomplete };
		let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
		// PNG limits chunk lengths to 2^31 - 1.
		if len > 0x7FFF_FFFF {
			return Scan::Broken(at);
		}
		let end = at.saturating_add(12).saturating_add(len as usize);
		if end > d.len() {
			return Scan::Incomplete;
		}
		if &head[4..8] == b"IEND" {
			return Scan::Complete(end);
		}
		at = end;
	}
}

/// End of a JPEG: marker segments, with the entropy-coded data after each
/// SOS skipped up to the next marker that isn't a stuffed byte or a
/// restart (the cut FFmpeg's MJPEG parser makes).
fn jpeg_end(d: &[u8]) -> Scan {
	let mut at = 2;
	loop {
		while d.get(at) == Some(&0xFF) && d.get(at + 1) == Some(&0xFF) {
			at += 1;
		}
		let (Some(&first), Some(&marker)) = (d.get(at), d.get(at + 1)) else {
			return Scan::Incomplete;
		};
		if first != 0xFF {
			return Scan::Broken(at);
		}
		match marker {
			0xD9 => return Scan::Complete(at + 2),
			// A new SOI before EOI: the previous image was truncated.
			0xD8 => return Scan::Broken(at),
			0x01 | 0xD0..=0xD7 => {
				at += 2;
				continue;
			}
			_ => {}
		}
		let Some(len) = be16(d, at + 2) else { return Scan::Incomplete };
		if len < 2 {
			return Scan::Broken(at);
		}
		at += 2 + len;
		if at > d.len() {
			return Scan::Incomplete;
		}
		if marker == 0xDA {
			// Entropy-coded data: FF 00 is a stuffed byte, FF D0..D7 a
			// restart marker, FF FF fill; anything else ends the scan.
			loop {
				let Some(offset) = d[at..].iter().position(|&b| b == 0xFF) else {
					return Scan::Incomplete;
				};
				at += offset;
				match d.get(at + 1) {
					None => return Scan::Incomplete,
					Some(0x00 | 0xD0..=0xD7) => at += 2,
					Some(0xFF) => at += 1,
					Some(_) => break,
				}
			}
		}
	}
}

fn image_end(kind: Kind, d: &[u8]) -> Scan {
	match kind {
		Kind::Jpeg => jpeg_end(d),
		Kind::Png => png_end(d),
	}
}

/// Offset of the next image signature of `kind` at or after `from`.
fn find_start(kind: Kind, d: &[u8], from: usize) -> Option<usize> {
	let signature: &[u8] = match kind {
		Kind::Jpeg => &[0xFF, 0xD8, 0xFF],
		Kind::Png => &PNG_SIGNATURE,
	};
	d.get(from..)?.windows(signature.len()).position(|w| w == signature).map(|p| p + from)
}

/// Frame size from the header: PNG's `IHDR`, a JPEG's first SOF marker.
pub fn dimensions(kind: Kind, d: &[u8]) -> Option<(u32, u32)> {
	match kind {
		Kind::Png => {
			if d.get(12..16)? != b"IHDR" {
				return None;
			}
			let be32 = |at: usize| Some(u32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?));
			Some((be32(16)?, be32(20)?))
		}
		Kind::Jpeg => {
			let mut at = 2;
			loop {
				while d.get(at) == Some(&0xFF) && d.get(at + 1) == Some(&0xFF) {
					at += 1;
				}
				if *d.get(at)? != 0xFF {
					return None;
				}
				let marker = *d.get(at + 1)?;
				match marker {
					0x01 | 0xD0..=0xD8 => {
						at += 2;
						continue;
					}
					0xD9 | 0xDA => return None,
					// SOF0..SOF15, except DHT (C4), JPG (C8) and DAC (CC).
					0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
						let height = be16(d, at + 5)? as u32;
						let width = be16(d, at + 7)? as u32;
						return Some((width, height));
					}
					_ => at += 2 + be16(d, at + 2)?,
				}
			}
		}
	}
}

fn codec_name(kind: Kind) -> &'static str {
	match kind {
		Kind::Jpeg => "mjpeg",
		Kind::Png => "png",
	}
}

pub struct ImageDemuxer {
	io: Box<dyn Io>,
	/// Bytes read but not yet returned; `buf[0]` is the next image's start.
	buf: Vec<u8>,
	eof: bool,
	kind: Kind,
	/// Index of the next image (its pts, in 1/25 s).
	index: u64,
	streams: StreamSet,
	metadata: Metadata,
	duration: Time,
}

impl ImageDemuxer {
	pub fn new(io: Box<dyn Io>) -> Result<Self> {
		let mut demuxer = Self {
			io,
			buf: Vec::new(),
			eof: false,
			kind: Kind::Png,
			index: 0,
			streams: StreamSet::default(),
			metadata: Metadata::default(),
			duration: Time::zero(TIME_BASE),
		};
		demuxer.fill(READ_CHUNK)?;
		demuxer.kind =
			image::sniff(&demuxer.buf).ok_or(Message::Container("image: not a JPEG or PNG file"))?;

		// The first image's size, from its header (JPEG headers come before
		// the scan data, so they are almost always in the first read).
		let (width, height) = dimensions(demuxer.kind, &demuxer.buf).unzip();
		// A file that is exactly one image lasts one frame.
		let size = demuxer.io.size().ok();
		if let (Scan::Complete(end), Some(size)) = (image_end(demuxer.kind, &demuxer.buf), size) {
			if end as u64 == size {
				demuxer.duration = Time::new(1, TIME_BASE);
			}
		}
		demuxer.streams.add(Stream {
			id: StreamId(0),
			kind: StreamKind::Video,
			time_base: TIME_BASE,
			duration: Some(demuxer.duration).filter(|d| d.ticks() > 0),
			parameters: Parameters {
				codec: CodecId::new(codec_name(demuxer.kind)),
				profile: None,
				bitrate: None,
				sample_rate: None,
				channels: None,
				width: width.filter(|&w| w > 0),
				height: height.filter(|&h| h > 0),
				pixel_format: None,
				extradata: Vec::new(),
				bits_per_sample: None,
				hdr: HdrMetadata::default(),
			},
			metadata: Metadata::default(),
		});
		Ok(demuxer)
	}

	/// Reads until at least `want` bytes are buffered or the input ends.
	fn fill(&mut self, want: usize) -> Result<()> {
		while self.buf.len() < want && !self.eof {
			let start = self.buf.len();
			self.buf.resize(want, 0);
			let n = self.io.read(&mut self.buf[start..])?;
			self.buf.truncate(start + n);
			self.eof = n == 0;
		}
		Ok(())
	}

	/// Cuts the next image off the front of the buffer.
	fn next_image(&mut self) -> Result<Option<Vec<u8>>> {
		loop {
			// Drop anything before the next signature (junk between images,
			// or the tail of a broken one).
			match find_start(self.kind, &self.buf, 0) {
				Some(0) => {}
				Some(at) => {
					self.buf.drain(..at);
				}
				None if self.eof => {
					self.buf.clear();
					return Ok(None);
				}
				None => {
					// Keep a possible partial signature at the end.
					let keep = self.buf.len().min(PNG_SIGNATURE.len() - 1);
					self.buf.drain(..self.buf.len() - keep);
					self.fill(self.buf.len() + READ_CHUNK)?;
					continue;
				}
			}
			let cut = match image_end(self.kind, &self.buf) {
				Scan::Complete(end) => end,
				// Cut at the break, but never return an empty image.
				Scan::Broken(at) => find_start(self.kind, &self.buf, at.max(1)).unwrap_or(self.buf.len()),
				Scan::Incomplete if self.eof => self.buf.len(),
				Scan::Incomplete => {
					if self.buf.len() >= MAX_IMAGE_BYTES {
						return Err(Message::Container("image: image larger than 256 MiB"));
					}
					// Doubling keeps the re-scans linear in the image size.
					let want = (self.buf.len() * 2).clamp(READ_CHUNK, MAX_IMAGE_BYTES);
					self.fill(want)?;
					continue;
				}
			};
			let rest = self.buf.split_off(cut);
			return Ok(Some(std::mem::replace(&mut self.buf, rest)));
		}
	}
}

impl Demuxer for ImageDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		let Some(data) = self.next_image()? else { return Ok(None) };
		let mut packet = Packet::new(StreamId(0), data);
		packet.pts = Some(Time::new(self.index, TIME_BASE));
		packet.dts = packet.pts;
		packet.duration = Some(Time::new(1, TIME_BASE));
		packet.keyframe = true;
		self.index += 1;
		Ok(Some(packet))
	}

	/// Images have no index: rewinds, then skips to the frame at `time`.
	fn seek(&mut self, time: f64) -> Result<()> {
		if !time.is_finite() || time < 0.0 {
			return Err(Message::Other("image: invalid seek time"));
		}
		self.io.seek(0)?;
		self.buf.clear();
		self.eof = false;
		self.index = 0;
		let target = (time * f64::from(TIME_BASE.den) / f64::from(TIME_BASE.num)) as u64;
		while self.index < target {
			if self.next_image()?.is_none() {
				break;
			}
			self.index += 1;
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

pub struct ImageProbe;

impl Probe for ImageProbe {
	/// A JPEG SOI followed by a marker, or the PNG signature.
	fn demuxer_matches(data: &[u8]) -> bool {
		image::sniff(data).is_some()
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(ImageDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("image output is not supported"))
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::io::MemoryIo;

	fn fixture(name: &str) -> Vec<u8> {
		std::fs::read(format!("{}/tests/fixtures/image/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
	}

	fn packets(data: Vec<u8>) -> Vec<Packet> {
		let mut demuxer = ImageDemuxer::new(Box::new(MemoryIo::from_vec(data))).unwrap();
		std::iter::from_fn(|| demuxer.read().unwrap()).collect()
	}

	#[test]
	fn single_images_are_one_packet() {
		for (name, codec) in [("baseline_420.jpg", "mjpeg"), ("rgb.png", "png")] {
			let data = fixture(name);
			let demuxer = ImageDemuxer::new(Box::new(MemoryIo::from_vec(data.clone()))).unwrap();
			let stream = &demuxer.streams().streams[0];
			assert_eq!(stream.parameters.codec.id, codec);
			let image = image::decode(&data).unwrap();
			assert_eq!(stream.parameters.width, Some(image.width), "{name}");
			assert_eq!(stream.parameters.height, Some(image.height), "{name}");
			let all = packets(data.clone());
			assert_eq!(all.len(), 1, "{name}");
			assert_eq!(all[0].data, data, "{name}");
		}
	}

	#[test]
	fn concatenated_images_split_with_junk_skipped() {
		let jpegs = ["baseline_420.jpg", "progressive_444.jpg", "restart_420.jpg", "gray.jpg"];
		let mut stream = Vec::new();
		for name in jpegs {
			stream.extend(fixture(name));
			stream.extend_from_slice(b"\0\0junk");
		}
		let all = packets(stream);
		assert_eq!(all.len(), jpegs.len());
		for (packet, name) in all.iter().zip(jpegs) {
			assert_eq!(packet.data, fixture(name), "{name}");
		}
		assert_eq!(all[3].pts.map(|t| t.ticks()), Some(3));

		let pngs = ["rgb.png", "palette_trns.png", "gray16.png"];
		let all = packets(pngs.iter().flat_map(|n| fixture(n)).collect());
		assert_eq!(all.iter().map(|p| p.data.clone()).collect::<Vec<_>>(), pngs.map(fixture));
	}

	#[test]
	fn truncated_image_is_returned_whole() {
		let data = fixture("baseline_420.jpg");
		let cut = data[..data.len() / 2].to_vec();
		let all = packets(cut.clone());
		assert_eq!(all.len(), 1);
		assert_eq!(all[0].data, cut);
	}

	#[test]
	fn seeks_by_frame() {
		let data: Vec<u8> = ["rgb.png", "palette_trns.png"].iter().flat_map(|n| fixture(n)).collect();
		let mut demuxer = ImageDemuxer::new(Box::new(MemoryIo::from_vec(data))).unwrap();
		demuxer.seek(0.04).unwrap();
		let packet = demuxer.read().unwrap().unwrap();
		assert_eq!(packet.data, fixture("palette_trns.png"));
		demuxer.seek(0.0).unwrap();
		assert_eq!(demuxer.read().unwrap().unwrap().data, fixture("rgb.png"));
	}
}
