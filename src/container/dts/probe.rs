use crate::codecs::dts::FrameHeader;
use crate::core::{Demuxer, Hint, Muxer, Probe};
use crate::io::Io;
use crate::message::{Message, Result};

/// Back-to-back frames required to claim a stream (FFmpeg's `dts_probe`
/// also wants several consistent frames).
const REQUIRED_FRAMES: usize = 3;
/// Bytes searched for the first frame.
const SEARCH: usize = 4096;

pub struct DtsProbe;

/// Number of consecutive frames from `start`, each header agreeing with the
/// first on packing, rate and layout.
pub(crate) fn frame_chain(data: &[u8], start: usize) -> usize {
	let Some(first) = data.get(start..).and_then(FrameHeader::parse) else { return 0 };
	let mut count = 0;
	let mut at = start;
	while let Some(h) = data.get(at..).and_then(FrameHeader::parse) {
		if h.packing != first.packing || h.sr_code != first.sr_code || h.audio_mode != first.audio_mode
		{
			break;
		}
		count += 1;
		at += h.frame_size;
	}
	count
}

impl Probe for DtsProbe {
	fn demuxer_matches(data: &[u8]) -> bool {
		let end = data.len().min(SEARCH);
		(0..end).any(|i| {
			let n = frame_chain(data, i);
			n >= REQUIRED_FRAMES
				|| (n >= 1
					&& i == 0
					&& FrameHeader::parse(data).is_some_and(|h| 2 * h.frame_size > data.len()))
		})
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(super::DtsDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("raw DTS output is not supported"))
	}
}
