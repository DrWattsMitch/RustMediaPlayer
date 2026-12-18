use crate::core::{Demuxer, Hint, Muxer, Probe};
use crate::io::Io;
use crate::message::{Message, Result};

/// Form types FFmpeg's `avi_probe` accepts after `RIFF`/`ON2 `: plain
/// AVI, `AVIX` continuation forms written first by broken muxers, and the
/// `AVI\x19` of one especially broken muxer.
const FORMS: [&[u8; 4]; 3] = [b"AVI ", b"AVIX", b"AVI\x19"];

pub struct AviProbe;

impl AviProbe {
	/// `true` if `data` starts an AVI file.
	pub fn matches(data: &[u8]) -> bool {
		data.len() >= 12
			&& (&data[0..4] == b"RIFF" || &data[0..4] == b"ON2 ")
			&& FORMS.iter().any(|f| &data[8..12] == *f)
	}
}

impl Probe for AviProbe {
	fn demuxer_matches(data: &[u8]) -> bool {
		Self::matches(data)
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(super::AviDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("AVI muxing is not supported"))
	}
}
