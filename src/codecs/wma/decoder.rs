//! [`core::Decoder`] for `wmav1` / `wmav2`. Each packet is one superframe
//! of `block_align` bytes (the ASF demuxer splits payloads that hold
//! several); output is planar `f32` like FFmpeg's. The first two frames
//! are decoder delay and are dropped, and the last frame comes out at
//! flush, as FFmpeg does.

use super::core::{Planes, WmaCore, WmaError};
use crate::core::{
	self, AudioFrame, AudioState, Channels, CodecPrivate, CodecState, DecodeOut, Frame, Packet,
	Parameters, SampleFormat, SampleLayout, State,
};
use crate::message::{Message, Result};

/// Decoder state kept in [`CodecPrivate::Wma`]; `None` when the stream
/// parameters are unusable.
#[derive(Debug, Clone)]
pub struct WmaDecoderState {
	core: Option<WmaCore>,
}

#[derive(Debug, Clone)]
pub struct WmaDecoder {
	version: u32,
}

impl WmaDecoder {
	pub fn v1() -> Self {
		Self { version: 1 }
	}

	pub fn v2() -> Self {
		Self { version: 2 }
	}

	fn new_state(&self, p: &Parameters) -> Box<WmaDecoderState> {
		let core = WmaCore::new(
			self.version,
			p.sample_rate.unwrap_or(0),
			usize::from(p.channels.unwrap_or(0)),
			p.bitrate.unwrap_or(0),
			&p.extradata,
		)
		.ok();
		Box::new(WmaDecoderState { core })
	}
}

fn frame_from(planes: Planes, sample_rate: u32) -> AudioFrame {
	let channels = planes.len();
	let data = planes.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
	AudioFrame::new(
		data,
		sample_rate,
		Channels::from_count(channels as u8),
		SampleFormat::F32,
		SampleLayout::Planar,
	)
}

impl core::Decoder for WmaDecoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Audio(AudioState {
			sample_rate: parameters.sample_rate.unwrap_or(44_100),
			channels: Channels::from_count(parameters.channels.unwrap_or(2)),
			format: SampleFormat::F32,
			layout: SampleLayout::Planar,
			frame_size: 2048,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			samples_consumed: 0,
			samples_produced: 0,
			buffer: Vec::new(),
			private: CodecPrivate::Wma(self.new_state(parameters)),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Audio(audio) = state else {
			return Err(Message::Codec("wma decoder requires an audio state"));
		};
		let CodecPrivate::Wma(dec) = &mut audio.private else {
			return Err(Message::Codec("wma decoder state missing"));
		};
		let Some(core) = &mut dec.core else {
			return Err(Message::Codec("wma: unsupported stream parameters"));
		};
		let planes = match core.decode_superframe(&packet.data) {
			Ok(p) => p,
			Err(WmaError::Unsupported) => return Err(Message::Codec("wma: unsupported stream")),
			Err(WmaError::Invalid) => return Err(Message::Codec("wma: invalid superframe")),
		};
		audio.samples_consumed += packet.data.len() as u64;
		let n = planes.first().map_or(0, Vec::len);
		if n == 0 {
			return Ok(DecodeOut { value: Vec::new() });
		}
		audio.samples_produced += n as u64;
		let mut frame = frame_from(planes, audio.sample_rate);
		frame.pts = packet.pts;
		Ok(DecodeOut { value: vec![Frame::Audio(frame)] })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		let State::Audio(audio) = state else {
			return Ok(DecodeOut { value: Vec::new() });
		};
		let rate = audio.sample_rate;
		let CodecPrivate::Wma(dec) = &mut audio.private else {
			return Ok(DecodeOut { value: Vec::new() });
		};
		let Some(core) = &mut dec.core else {
			return Ok(DecodeOut { value: Vec::new() });
		};
		let tail = core.drain();
		core.reset();
		Ok(DecodeOut {
			value: tail.map(|p| vec![Frame::Audio(frame_from(p, rate))]).unwrap_or_default(),
		})
	}
}
