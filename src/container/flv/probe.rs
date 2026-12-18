use crate::core::{Demuxer, Hint, Muxer, Probe};
use crate::io::Io;
use crate::message::{Message, Result};

pub struct FlvProbe;

impl FlvProbe {
	/// `true` if `data` starts an FLV file: FFmpeg's `flv_probe` test of
	/// the signature, a small version number, and a header size past the
	/// fixed 9-byte header.
	pub fn matches(data: &[u8]) -> bool {
		data.len() >= 9
			&& &data[0..3] == b"FLV"
			&& data[3] < 5
			&& data[5] == 0
			&& u32::from_be_bytes([data[5], data[6], data[7], data[8]]) > 8
	}
}

impl Probe for FlvProbe {
	fn demuxer_matches(data: &[u8]) -> bool {
		Self::matches(data)
	}

	fn muxer_matches(_hint: &Hint) -> bool {
		false
	}

	fn create_demuxer(io: Box<dyn Io>) -> Result<Box<dyn Demuxer>> {
		Ok(Box::new(super::FlvDemuxer::new(io)?))
	}

	fn create_muxer(_io: Box<dyn Io>) -> Result<Box<dyn Muxer>> {
		Err(Message::Container("FLV muxing is not supported"))
	}
}
