//! MPEG-1/2 video access units from an elementary stream (FFmpeg's
//! `mpegvideo_parser.c`): the bytes from a sequence header, GOP header or
//! picture start code up to the next picture's. A frame coded as two field
//! pictures is one access unit, as FFmpeg packs it.
//!
//! Timestamps follow ISO/IEC 13818-1 §2.4.3.7: a PES timestamp belongs to
//! the first picture whose start code begins in that PES.

use std::collections::VecDeque;

use crate::codecs::mpeg2::header::{self, Picture, PictureType, Sequence, Structure};

/// One complete access unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccessUnit {
	pub data: Vec<u8>,
	pub pts: Option<u64>,
	pub dts: Option<u64>,
	/// The (first) picture is an I picture.
	pub keyframe: bool,
	pub temporal_reference: u16,
	/// A GOP or sequence header precedes the picture.
	pub starts_gop: bool,
}

/// Splits a video elementary stream into access units.
#[derive(Debug, Default)]
pub struct VideoFramer {
	buf: Vec<u8>,
	/// Absolute stream offset of `buf[0]`.
	base: u64,
	/// Where scanning for the next start code resumes (relative to `buf`).
	scan: usize,
	/// The access unit being collected starts at `buf[0]` and has a picture.
	has_picture: bool,
	/// Its pictures so far: 1 for a frame, 1 or 2 for fields.
	fields: u8,
	first_structure: Option<Structure>,
	/// Picture coding type and temporal reference of its first picture.
	kind: Option<(PictureType, u16)>,
	starts_gop: bool,
	/// Absolute offset of the unit's first picture start code.
	picture_at: Option<u64>,
	stamps: VecDeque<(u64, Option<u64>, Option<u64>)>,
	/// The latest sequence header (+ extension) seen, for stream parameters.
	pub sequence: Option<Sequence>,
	pending_sequence: Option<Sequence>,
	/// The stream has a sequence extension (MPEG-2, not MPEG-1).
	pub mpeg2: bool,
}

impl VideoFramer {
	pub fn new() -> Self {
		Self::default()
	}

	/// Forgets everything buffered (after a seek).
	pub fn reset(&mut self) {
		let sequence = self.sequence.take();
		let mpeg2 = self.mpeg2;
		*self = Self::default();
		self.sequence = sequence;
		self.mpeg2 = mpeg2;
	}

	/// Adds PES payload bytes with that PES's timestamps.
	pub fn push(
		&mut self,
		data: &[u8],
		pts: Option<u64>,
		dts: Option<u64>,
		out: &mut Vec<AccessUnit>,
	) {
		if pts.is_some() {
			self.stamps.push_back((self.base + self.buf.len() as u64, pts, dts.or(pts)));
		}
		self.buf.extend_from_slice(data);
		self.split(false, out);
	}

	/// Emits the last access unit at the end of the stream.
	pub fn finish(&mut self, out: &mut Vec<AccessUnit>) {
		self.split(true, out);
	}

	fn split(&mut self, at_end: bool, out: &mut Vec<AccessUnit>) {
		loop {
			let Some(at) = find_start(&self.buf, self.scan) else {
				// Keep the last bytes: a start code may straddle the push.
				self.scan = self.buf.len().saturating_sub(3).max(self.scan);
				break;
			};
			let Some(&code) = self.buf.get(at + 3) else {
				self.scan = at;
				break;
			};
			// Header fields after the code must be present (a sequence
			// header with both matrices is 136 bytes).
			let body_needed = match code {
				// A P/B picture header is 33 bits; a coding extension 30.
				header::PICTURE_START | header::EXTENSION => 5,
				header::SEQUENCE_HEADER => 136,
				_ => 0,
			};
			if !at_end && self.buf.len() < at + 4 + body_needed {
				self.scan = at;
				break;
			}
			let boundary = match code {
				header::SEQUENCE_HEADER | header::GOP | header::PICTURE_START => {
					self.has_picture && self.fields_complete()
				}
				_ => false,
			};
			if boundary {
				self.emit(at, out);
				continue;
			}
			if body_needed > 0 {
				let end = (at + 4 + body_needed).min(self.buf.len());
				let body = self.buf[at + 4..end].to_vec();
				self.note(code, at, &body);
			}
			self.scan = at + 3;
		}
		if at_end && self.has_picture {
			let len = self.buf.len();
			self.emit(len, out);
		}
		// Without a picture yet, drop leading junk but keep any header.
		if !self.has_picture && !self.starts_gop && self.scan > 3 {
			let drop = self.scan - 3;
			self.buf.drain(..drop);
			self.base += drop as u64;
			self.scan -= drop;
		}
	}

	/// The unit holds a frame picture or both fields of a pair.
	fn fields_complete(&self) -> bool {
		self.first_structure.is_none() || self.fields >= 2
	}

	fn note(&mut self, code: u8, at: usize, body: &[u8]) {
		match code {
			header::SEQUENCE_HEADER => {
				if !self.has_picture {
					self.starts_gop = true;
				}
				self.pending_sequence = Sequence::parse(body);
				if let Some(seq) = &self.pending_sequence {
					if self.sequence.is_none() {
						self.sequence = Some(seq.clone());
					}
				}
			}
			header::GOP => {
				if !self.has_picture {
					self.starts_gop = true;
				}
			}
			header::EXTENSION => match body.first().map(|b| b >> 4) {
				Some(1) => {
					self.mpeg2 = true;
					if let Some(seq) = &mut self.pending_sequence {
						if seq.apply_sequence_extension(body).is_some() {
							self.sequence = Some(seq.clone());
						}
					}
				}
				Some(8) if self.fields == 1 => {
					self.first_structure =
						header::coding_extension_structure(body).filter(|&s| s != Structure::Frame);
				}
				_ => {}
			},
			header::PICTURE_START => {
				if !self.has_picture {
					self.has_picture = true;
					self.picture_at = Some(self.base + at as u64);
					self.kind = Picture::parse(body).map(|p| (p.kind, p.temporal_reference));
				}
				self.fields += 1;
			}
			_ => {}
		}
	}

	fn emit(&mut self, end: usize, out: &mut Vec<AccessUnit>) {
		let data: Vec<u8> = self.buf.drain(..end).collect();
		let picture_at = self.picture_at.unwrap_or(self.base);
		self.base += end as u64;
		let mut stamp = (None, None);
		while self.stamps.front().is_some_and(|&(o, _, _)| o <= picture_at) {
			if let Some((_, pts, dts)) = self.stamps.pop_front() {
				stamp = (pts, dts);
			}
		}
		let (kind, temporal_reference) = self.kind.unwrap_or((PictureType::B, 0));
		out.push(AccessUnit {
			data,
			pts: stamp.0,
			dts: stamp.1,
			keyframe: kind == PictureType::I,
			temporal_reference,
			starts_gop: self.starts_gop,
		});
		self.has_picture = false;
		self.fields = 0;
		self.first_structure = None;
		self.kind = None;
		self.starts_gop = false;
		self.picture_at = None;
		self.scan = 0;
	}
}

/// Position of the next `00 00 01` at or after `from`.
pub fn find_start(data: &[u8], from: usize) -> Option<usize> {
	let mut i = from;
	while i + 3 <= data.len() {
		match data[i + 2] {
			1 if data[i] == 0 && data[i + 1] == 0 => return Some(i),
			0 => i += 1,
			_ => i += 3,
		}
	}
	None
}

#[cfg(test)]
mod tests {
	use super::*;

	fn picture(kind: u8, tref: u16) -> Vec<u8> {
		let mut v =
			vec![0, 0, 1, 0x00, (tref >> 2) as u8, ((tref & 3) << 6) as u8 | (kind << 3), 0xFF, 0xF8];
		v.extend_from_slice(&[0, 0, 1, 0x01, 0x12, 0x34]); // a slice
		v
	}

	#[test]
	fn splits_at_pictures_and_assigns_timestamps() {
		let mut f = VideoFramer::new();
		let mut out = Vec::new();
		let mut seq = vec![0, 0, 1, 0xB3, 0x2D, 0x02, 0x40, 0x23, 0xFF, 0xFF, 0xE0, 0x00];
		seq.extend(picture(1, 2));
		f.push(&seq, Some(1000), None, &mut out);
		f.push(&picture(3, 0), Some(400), None, &mut out);
		f.push(&picture(3, 1), None, None, &mut out);
		f.finish(&mut out);
		assert_eq!(out.len(), 3);
		assert!(out[0].keyframe && out[0].starts_gop);
		assert_eq!(out[0].pts, Some(1000));
		assert_eq!((out[1].pts, out[1].temporal_reference), (Some(400), 0));
		assert_eq!(out[2].pts, None);
		assert_eq!(f.sequence.as_ref().map(|s| s.width), Some(720));
	}

	#[test]
	fn start_codes_split_across_pushes() {
		let mut all = picture(1, 0);
		all.extend(picture(2, 1));
		let mut f = VideoFramer::new();
		let mut out = Vec::new();
		for chunk in all.chunks(3) {
			f.push(chunk, None, None, &mut out);
		}
		f.finish(&mut out);
		assert_eq!(out.len(), 2);
		assert_eq!(out.concat_data(), all);
	}

	trait Concat {
		fn concat_data(&self) -> Vec<u8>;
	}
	impl Concat for Vec<AccessUnit> {
		fn concat_data(&self) -> Vec<u8> {
			self.iter().flat_map(|u| u.data.clone()).collect()
		}
	}
}
