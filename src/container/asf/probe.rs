use super::guid;
use crate::core::{Demuxer, Hint, Muxer, Probe};
use crate::io::Io;
use crate::message::{Message, Result};

pub struct AsfProbe;

impl Probe for AsfProbe {
	/// FFmpeg's `asf_probe`: the header object GUID.
	fn demuxer_matches(data: &[u8]) -> bool {
		data.starts_with(&guid::HEADER)
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(super::AsfDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("ASF output is not supported"))
	}
}
