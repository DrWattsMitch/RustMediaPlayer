//! ISO Base Media File Format (ISO/IEC 14496-12) box primitives.
//!
//! Reading works on in-memory slices (the `moov` box is loaded whole, like
//! FFmpeg's `mov_read_header` walk), so every access is a bounds-checked
//! slice operation. Writing appends to a `Vec<u8>` and back-patches sizes.

use crate::io::ByteCursor;
use crate::message::{Message, Result};

pub type FourCC = [u8; 4];

/// Iterates over the boxes contained in a byte slice.
///
/// A truncated final box is clamped to the available bytes (FFmpeg also
/// tolerates this, which keeps partially-downloaded files playable); a box
/// whose size is smaller than its own header is an error.
pub struct BoxIter<'a> {
	cursor: ByteCursor<'a>,
	failed: bool,
}

impl<'a> BoxIter<'a> {
	pub fn new(data: &'a [u8]) -> Self {
		Self { cursor: ByteCursor::new(data), failed: false }
	}
}

impl<'a> Iterator for BoxIter<'a> {
	type Item = Result<(FourCC, &'a [u8])>;

	fn next(&mut self) -> Option<Self::Item> {
		if self.failed || self.cursor.remaining() < 8 {
			return None;
		}
		let result = (|| {
			let size = u64::from(self.cursor.read_u32()?);
			let kind = self.cursor.read_fourcc()?;
			let (size, header) = match size {
				0 => (8 + self.cursor.remaining() as u64, 8),
				1 => (self.cursor.read_u64()?, 16),
				_ => (size, 8),
			};
			if size < header {
				return Err(Message::Container("invalid mp4 box size"));
			}
			let body_len = usize::try_from(size - header).unwrap_or(usize::MAX);
			let body = self.cursor.read_bytes(body_len.min(self.cursor.remaining()))?;
			Ok((kind, body))
		})();
		if result.is_err() {
			self.failed = true;
		}
		Some(result)
	}
}

/// Box types from ISO/IEC 14496-12, its codec bindings and QuickTime that
/// the damage-tolerant walk ([`walk`]) trusts: it resyncs only onto these,
/// and only these may run past the end of their parent (a file cut short).
const KNOWN: &[FourCC] = &[
	*b"ftyp", *b"styp", *b"moov", *b"mvhd", *b"iods", *b"trak", *b"tkhd", *b"tref", *b"edts",
	*b"elst", *b"mdia", *b"mdhd", *b"hdlr", *b"minf", *b"vmhd", *b"smhd", *b"nmhd", *b"sthd",
	*b"gmhd", *b"dinf", *b"dref", *b"stbl", *b"stsd", *b"stts", *b"ctts", *b"cslg", *b"stss",
	*b"stps", *b"sdtp", *b"stsc", *b"stsz", *b"stz2", *b"stco", *b"co64", *b"sgpd", *b"sbgp",
	*b"subs", *b"udta", *b"meta", *b"ilst", *b"keys", *b"mvex", *b"mehd", *b"trex", *b"free",
	*b"skip", *b"wide", *b"uuid", *b"mdat", *b"moof", *b"mfhd", *b"traf", *b"tfhd", *b"tfdt",
	*b"trun", *b"mfra", *b"tfra", *b"mfro", *b"sidx", *b"pssh", *b"senc", *b"saiz", *b"saio",
	*b"colr", *b"pasp", *b"btrt", *b"avcC", *b"hvcC", *b"av1C", *b"vpcC", *b"esds", *b"dOps",
	*b"dfLa", *b"chan", *b"mdcv", *b"clli",
];

/// Containers that never hold a child of their own type, so a nested one
/// marks where a container with a damaged (too large) size really ended.
const NO_SELF_NESTING: &[FourCC] = &[
	*b"moov", *b"trak", *b"mdia", *b"minf", *b"stbl", *b"edts", *b"dinf", *b"udta", *b"mvex",
	*b"moof", *b"traf",
];

/// Printable four-character code (`©` allowed, as in iTunes tags).
fn plausible_kind(kind: &FourCC) -> bool {
	kind.iter().all(|&b| (0x20..=0x7E).contains(&b) || b == 0xA9)
}

/// A box header found by [`walk`]: type, body range, and whether its size
/// ran past the end of the parent and was clamped.
struct Header {
	kind: FourCC,
	body: usize,
	end: usize,
	clamped: bool,
}

/// Reads the box header at `pos`. `None` if it can't be a box: smaller than
/// its own header, an unprintable type, or an unknown type that runs past
/// the end of `data`. `cut`: shorten a clamped container at the first
/// nested box of its own type (one level deep, so damaged input can't
/// recurse).
fn header_at(data: &[u8], pos: usize, cut: bool) -> Option<Header> {
	let head = data.get(pos..pos.checked_add(8)?)?;
	let size32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
	let kind: FourCC = [head[4], head[5], head[6], head[7]];
	if !plausible_kind(&kind) {
		return None;
	}
	let left = (data.len() - pos) as u64;
	let (size, header) = match size32 {
		0 => (left, 8),
		1 => {
			let large = data.get(pos + 8..pos + 16)?;
			(u64::from_be_bytes(large.try_into().ok()?), 16)
		}
		n => (u64::from(n), 8),
	};
	if size < header {
		return None;
	}
	let clamped = size > left;
	if clamped && !KNOWN.contains(&kind) {
		return None;
	}
	let mut end = pos + size.min(left) as usize;
	let body = pos + header as usize;
	if cut && clamped && NO_SELF_NESTING.contains(&kind) {
		// A size field that was damaged upwards swallows the boxes after
		// it; the first nested box of the same type is where they start.
		let mut at = body;
		while let Some(child) = header_at(&data[..end], at, false) {
			if child.kind == kind {
				end = at;
				break;
			}
			at = child.end;
		}
	}
	Some(Header { kind, body, end, clamped })
}

/// Damage-tolerant iteration over the boxes in a byte slice (the counterpart
/// of [`BoxIter`] for loading a possibly damaged `moov`).
///
/// FFmpeg's `mov_read_default` clamps a box that runs past its parent and
/// stops at one smaller than its header. This walk does the same clamping
/// (for known box types: a file cut short), and where FFmpeg would stop it
/// skips the damage instead: it scans forward for the next header of a
/// known box type and carries on from there, so the boxes after a damaged
/// one are still found. [`Boxes::damaged`] counts the skipped stretches.
pub struct Boxes<'a> {
	data: &'a [u8],
	pos: usize,
	damaged: usize,
	clamped: bool,
}

/// Walks the boxes of `data`, skipping damaged stretches.
pub fn walk(data: &[u8]) -> Boxes<'_> {
	Boxes { data, pos: 0, damaged: 0, clamped: false }
}

impl Boxes<'_> {
	/// Number of damaged stretches skipped so far.
	pub fn damaged(&self) -> usize {
		self.damaged
	}

	/// `true` if a box ran past the end of the data and was cut there.
	pub fn clamped(&self) -> bool {
		self.clamped
	}

	/// First offset after `from` that holds a believable known box header.
	fn resync(&self, from: usize) -> Option<usize> {
		(from..self.data.len().saturating_sub(7)).find(|&p| {
			let kind: FourCC = [self.data[p + 4], self.data[p + 5], self.data[p + 6], self.data[p + 7]];
			KNOWN.contains(&kind) && header_at(self.data, p, false).is_some()
		})
	}
}

impl<'a> Iterator for Boxes<'a> {
	type Item = (FourCC, &'a [u8]);

	fn next(&mut self) -> Option<Self::Item> {
		while self.data.len().saturating_sub(self.pos) >= 8 {
			match header_at(self.data, self.pos, true) {
				Some(h) => {
					self.pos = h.end;
					self.clamped |= h.clamped;
					return Some((h.kind, &self.data[h.body..h.end]));
				}
				None => {
					self.damaged += 1;
					self.pos = self.resync(self.pos + 1).unwrap_or(self.data.len());
				}
			}
		}
		None
	}
}

/// First direct child of `kind`, skipping damaged boxes ([`walk`]).
pub fn find<'a>(data: &'a [u8], kind: &FourCC) -> Option<&'a [u8]> {
	walk(data).find(|(k, _)| k == kind).map(|(_, body)| body)
}

/// Follows a path of nested boxes, e.g. `[b"mdia", b"minf", b"stbl"]`.
pub fn find_path<'a>(data: &'a [u8], path: &[&FourCC]) -> Option<&'a [u8]> {
	path.iter().try_fold(data, |current, kind| find(current, kind))
}

/// Splits a "full box" body into (version, flags, payload).
pub fn full_box(body: &[u8]) -> Result<(u8, u32, &[u8])> {
	let header = body.get(..4).ok_or(Message::Container("truncated mp4 full box"))?;
	let flags = u32::from_be_bytes([0, header[1], header[2], header[3]]);
	Ok((header[0], flags, &body[4..]))
}

/// Human-readable four-character code (0xA9 → '©', as in iTunes tags).
pub fn fourcc_string(kind: &FourCC) -> String {
	kind.iter().map(|&b| char::from(b)).collect::<String>().trim_end().to_string()
}

/// Big-endian append helpers for building boxes.
pub trait Put {
	fn put_u8(&mut self, v: u8);
	fn put_u16(&mut self, v: u16);
	fn put_u24(&mut self, v: u32);
	fn put_u32(&mut self, v: u32);
	fn put_i32(&mut self, v: i32);
	fn put_u64(&mut self, v: u64);
	fn put(&mut self, bytes: &[u8]);
	fn put_zeros(&mut self, n: usize);
}

impl Put for Vec<u8> {
	fn put_u8(&mut self, v: u8) {
		self.push(v);
	}
	fn put_u16(&mut self, v: u16) {
		self.extend_from_slice(&v.to_be_bytes());
	}
	fn put_u24(&mut self, v: u32) {
		self.extend_from_slice(&v.to_be_bytes()[1..]);
	}
	fn put_u32(&mut self, v: u32) {
		self.extend_from_slice(&v.to_be_bytes());
	}
	fn put_i32(&mut self, v: i32) {
		self.extend_from_slice(&v.to_be_bytes());
	}
	fn put_u64(&mut self, v: u64) {
		self.extend_from_slice(&v.to_be_bytes());
	}
	fn put(&mut self, bytes: &[u8]) {
		self.extend_from_slice(bytes);
	}
	fn put_zeros(&mut self, n: usize) {
		self.resize(self.len() + n, 0);
	}
}

/// Starts a box; returns the offset to pass to [`end_box`].
pub fn begin_box(out: &mut Vec<u8>, kind: &FourCC) -> usize {
	let at = out.len();
	out.put_u32(0);
	out.put(kind);
	at
}

/// Starts a full box (version + flags).
pub fn begin_full_box(out: &mut Vec<u8>, kind: &FourCC, version: u8, flags: u32) -> usize {
	let at = begin_box(out, kind);
	out.put_u8(version);
	out.put_u24(flags);
	at
}

/// Back-patches the size of the box started at `at`.
pub fn end_box(out: &mut [u8], at: usize) -> Result<()> {
	let size = u32::try_from(out.len() - at).map_err(|_| Message::Container("mp4 box too large"))?;
	out[at..at + 4].copy_from_slice(&size.to_be_bytes());
	Ok(())
}

/// Writes a complete box whose body is produced by `body`.
pub fn write_box(
	out: &mut Vec<u8>,
	kind: &FourCC,
	body: impl FnOnce(&mut Vec<u8>) -> Result<()>,
) -> Result<()> {
	let at = begin_box(out, kind);
	body(out)?;
	end_box(out, at)
}

/// Writes a complete full box whose body is produced by `body`.
pub fn write_full_box(
	out: &mut Vec<u8>,
	kind: &FourCC,
	version: u8,
	flags: u32,
	body: impl FnOnce(&mut Vec<u8>) -> Result<()>,
) -> Result<()> {
	let at = begin_full_box(out, kind, version, flags);
	body(out)?;
	end_box(out, at)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn iterates_and_round_trips() {
		let mut out = Vec::new();
		write_box(&mut out, b"moov", |o| {
			write_full_box(o, b"mvhd", 0, 0, |o| {
				o.put_u32(7);
				Ok(())
			})?;
			write_box(o, b"trak", |_| Ok(()))
		})
		.unwrap();
		let moov = find(&out, b"moov").unwrap();
		let kinds: Vec<_> = BoxIter::new(moov).map(|r| r.unwrap().0).collect();
		assert_eq!(kinds, vec![*b"mvhd", *b"trak"]);
		let (version, _, payload) = full_box(find(moov, b"mvhd").unwrap()).unwrap();
		assert_eq!((version, payload), (0, &[0, 0, 0, 7][..]));
	}

	fn boxed(kind: &FourCC, body: &[u8]) -> Vec<u8> {
		let mut out = Vec::new();
		write_box(&mut out, kind, |o| {
			o.put(body);
			Ok(())
		})
		.unwrap();
		out
	}

	#[test]
	fn walk_skips_damaged_boxes_and_resyncs() {
		let mvhd = boxed(b"mvhd", &[1; 12]);
		let trak = boxed(b"trak", &boxed(b"tkhd", &[2; 8]));
		// Undersized header, then an unprintable type, between good boxes.
		let mut data = mvhd.clone();
		data.extend_from_slice(&[0, 0, 0, 3, b'x', b'x', b'x', b'x', 9, 9]);
		data.extend_from_slice(&trak);
		data.extend_from_slice(&[0, 0, 0, 12, 0, 1, 2, 3, 0, 0, 0, 0]);
		data.extend_from_slice(&trak);
		let mut boxes = walk(&data);
		let kinds: Vec<_> = boxes.by_ref().map(|(k, _)| k).collect();
		assert_eq!(kinds, vec![*b"mvhd", *b"trak", *b"trak"]);
		assert_eq!(boxes.damaged(), 2);
		// The strict iterator stops at the first damage.
		assert_eq!(BoxIter::new(&data).map_while(|r| r.ok()).count(), 1);
		assert_eq!(find(&data, b"trak"), Some(&trak[8..]));
	}

	#[test]
	fn walk_cuts_an_oversized_container_at_its_sibling() {
		let first = boxed(b"trak", &boxed(b"tkhd", &[1; 8]));
		let second = boxed(b"trak", &boxed(b"tkhd", &[2; 8]));
		let mut data = first.clone();
		data[..4].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
		data.extend_from_slice(&second);
		let mut boxes = walk(&data);
		let bodies: Vec<_> = boxes.by_ref().map(|(_, b)| b).collect();
		assert_eq!(bodies, vec![&first[8..], &second[8..]]);
		assert!(boxes.clamped());
		// An unknown type that overruns its parent is damage, not a box.
		let mut bad = boxed(b"zzzz", &[0; 8]);
		bad[..4].copy_from_slice(&1000u32.to_be_bytes());
		bad.extend_from_slice(&second);
		let mut boxes = walk(&bad);
		assert_eq!(boxes.by_ref().map(|(k, _)| k).collect::<Vec<_>>(), vec![*b"trak"]);
		assert_eq!(boxes.damaged(), 1);
	}

	#[test]
	fn walk_survives_deep_oversized_nesting() {
		// trak/mdia/trak/mdia/... all claiming 4 GB: no deep recursion.
		let mut data = Vec::new();
		for i in 0..200_000 {
			data.put_u32(u32::MAX);
			data.put(if i % 2 == 0 { b"trak" } else { b"mdia" });
		}
		assert_eq!(walk(&data).count(), 1);
		assert!(find_path(&data, &[b"trak", b"mdia", b"stbl"]).is_none());
	}

	#[test]
	fn rejects_undersized_box_and_clamps_truncated_box() {
		let bad = [0, 0, 0, 4, b'f', b'r', b'e', b'e'];
		assert!(BoxIter::new(&bad).next().unwrap().is_err());
		let truncated = [0, 0, 0, 100, b'm', b'd', b'a', b't', 1, 2];
		let (kind, body) = BoxIter::new(&truncated).next().unwrap().unwrap();
		assert_eq!((&kind, body), (b"mdat", &[1, 2][..]));
	}
}
