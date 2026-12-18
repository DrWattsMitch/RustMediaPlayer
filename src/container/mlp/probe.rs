use crate::codecs::mlp::MajorSync;
use crate::core::{Demuxer, Hint, Muxer, Probe};
use crate::io::Io;
use crate::message::{Message, Result};

/// Access units that must follow the first major sync back to back.
const REQUIRED_UNITS: usize = 8;
/// Bytes searched for the first major sync.
const SEARCH: usize = 4096;

pub struct MlpProbe;

/// Access-unit length from its first two bytes.
pub(crate) fn unit_length(data: &[u8]) -> usize {
	usize::from(u16::from_be_bytes([data[0], data[1]]) & 0xfff) * 2
}

/// The major sync of an access unit starting at `at`, if it has one.
pub(crate) fn major_sync_at(data: &[u8], at: usize) -> Option<MajorSync> {
	let unit = data.get(at..)?;
	if unit.len() < 8 || unit[4..7] != [0xf8, 0x72, 0x6f] || !matches!(unit[7], 0xba | 0xbb) {
		return None;
	}
	MajorSync::parse(&unit[4..])
}

/// Number of chained access units from a major sync at `start` (0 if
/// there is none); stops at the end of `data`.
pub(crate) fn unit_chain(data: &[u8], start: usize) -> (usize, bool) {
	if major_sync_at(data, start).is_none() {
		return (0, false);
	}
	let mut at = start;
	let mut count = 0;
	while at + 4 <= data.len() {
		let len = unit_length(&data[at..]);
		if len < 4 {
			return (count, false);
		}
		count += 1;
		at += len;
	}
	(count, at == data.len() || at > data.len())
}

impl Probe for MlpProbe {
	fn demuxer_matches(data: &[u8]) -> bool {
		let end = data.len().min(SEARCH);
		(0..end).any(|i| {
			let (n, reached_end) = unit_chain(data, i);
			n >= REQUIRED_UNITS || (n >= 1 && reached_end)
		})
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(super::MlpDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("raw MLP/TrueHD output is not supported"))
	}
}
