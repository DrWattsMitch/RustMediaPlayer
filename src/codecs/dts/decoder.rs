//! [`core::Decoder`] for `dts`: one core frame (with or without a DTS-HD
//! extension substream after it) per packet in, one planar `s32` frame
//! out, 24-bit samples in the top bits as FFmpeg's bit-exact decoder gives
//! them.

use super::core::{CoreDecoder, CoreError};
use super::header::{Packing, convert};
use crate::core::{
	self, AudioFrame, AudioState, Channels, CodecPrivate, CodecState, DecodeOut, Frame, Packet,
	Parameters, SampleFormat, SampleLayout, State,
};
use crate::message::{Message, Result};

/// FFmpeg's `MIN_PACKET_SIZE`.
const MIN_PACKET: usize = 16;

/// Decoder state kept in [`CodecPrivate::Dts`].
#[derive(Default, Clone)]
pub struct DtsDecoderState {
	core: CoreDecoder,
	/// Big-endian copy of a 14-bit or little-endian packet.
	converted: Vec<u8>,
}

impl std::fmt::Debug for DtsDecoderState {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("DtsDecoderState").finish_non_exhaustive()
	}
}

#[derive(Debug, Clone, Default)]
pub struct DtsDecoder;

impl DtsDecoder {
	pub fn new() -> Self {
		Self
	}
}

impl core::Decoder for DtsDecoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Audio(AudioState {
			sample_rate: parameters.sample_rate.unwrap_or(48_000),
			channels: Channels::from_count(parameters.channels.unwrap_or(2)),
			format: SampleFormat::S32,
			layout: SampleLayout::Planar,
			frame_size: 512,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			samples_consumed: 0,
			samples_produced: 0,
			buffer: Vec::new(),
			private: CodecPrivate::Dts(Box::default()),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Audio(audio) = state else {
			return Err(Message::Codec("dts decoder requires an audio state"));
		};
		if !matches!(audio.private, CodecPrivate::Dts(_)) {
			audio.private = CodecPrivate::Dts(Box::default());
		}
		let CodecPrivate::Dts(dec) = &mut audio.private else {
			return Err(Message::Codec("dts decoder state missing"));
		};
		if packet.data.len() < MIN_PACKET {
			return Err(Message::Codec("dts: packet too small"));
		}
		let Some(packing) = Packing::detect(&packet.data) else {
			// A packet holding only an extension substream (DTS-HD with
			// no core) or garbage: nothing this decoder can use.
			return Err(Message::Codec("dts: no core sync word"));
		};
		let decoded = if packing == Packing::Be16 {
			dec.core.decode(&packet.data)
		} else {
			let mut buf = std::mem::take(&mut dec.converted);
			convert(&packet.data, packing, &mut buf);
			let out = dec.core.decode(&buf);
			dec.converted = buf;
			out
		};
		let f = match decoded {
			Ok(f) => f,
			Err(CoreError::Unsupported) => return Err(Message::Codec("dts: unsupported stream")),
			Err(_) => return Err(Message::Codec("dts: invalid core frame")),
		};
		let n = f.planes.first().map_or(0, Vec::len);
		let channels = f.planes.len();
		let mut data = Vec::with_capacity(n * channels * 4);
		for plane in &f.planes {
			for &v in plane {
				data.extend_from_slice(&(v << 8).to_le_bytes());
			}
		}
		let mut out = AudioFrame::new(
			data,
			f.sample_rate,
			Channels::from_count(channels as u8),
			SampleFormat::S32,
			SampleLayout::Planar,
		);
		out.pts = packet.pts;
		audio.sample_rate = f.sample_rate;
		audio.channels = Channels::from_count(channels as u8);
		audio.samples_produced += n as u64;
		audio.samples_consumed += packet.data.len() as u64;
		Ok(DecodeOut { value: vec![Frame::Audio(out)] })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		if let State::Audio(audio) = state {
			if let CodecPrivate::Dts(dec) = &mut audio.private {
				dec.core.reset();
			}
		}
		Ok(DecodeOut { value: Vec::new() })
	}
}
