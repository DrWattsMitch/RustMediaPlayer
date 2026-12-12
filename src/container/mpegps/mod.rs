//! MPEG program streams (DVD `.vob`, `.mpg`) and raw MPEG-1/2 video
//! elementary streams (`.m2v`). See [`demuxer`] and [`elementary`].

pub mod demuxer;
pub mod elementary;
pub mod video;

pub use demuxer::PsDemuxer;
pub use elementary::MpegVideoDemuxer;

use crate::codecs::mpeg2::header::Sequence;
use crate::core::{Demuxer, Hint, Muxer, Probe};
use crate::io::Io;
use crate::message::{Message, Result};

/// Program streams: a pack header at the start, then another pack or a
/// system/PES start code where the first pack's length says (FFmpeg's
/// `mpegps_probe` scores pack and PES start codes similarly).
pub struct PsProbe;

impl Probe for PsProbe {
	fn demuxer_matches(data: &[u8]) -> bool {
		let Some(start) = (0..data.len().min(2048)).find(|&i| data[i..].starts_with(&[0, 0, 1, 0xBA]))
		else {
			return false;
		};
		let pack = &data[start..];
		let len = match pack.get(4) {
			Some(b) if b & 0xC0 == 0x40 => 14 + usize::from(pack.get(13).map_or(0, |b| b & 7)),
			Some(b) if b & 0xF0 == 0x20 => 12,
			_ => return false,
		};
		match pack.get(len..len + 4) {
			Some([0, 0, 1, code]) => *code >= 0xBA,
			// A probe window that ends right after the pack header.
			None => true,
			_ => false,
		}
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(PsDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("mpeg program stream output is not supported"))
	}
}

/// Raw video: a valid sequence header at the very start.
pub struct MpegVideoProbe;

impl Probe for MpegVideoProbe {
	fn demuxer_matches(data: &[u8]) -> bool {
		data.starts_with(&[0, 0, 1, 0xB3])
			&& Sequence::parse(&data[4..])
				.is_some_and(|s| (1..=8).contains(&s.frame_rate_code) && s.aspect_ratio_code != 0)
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(MpegVideoDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("raw mpeg video output is not supported"))
	}
}
