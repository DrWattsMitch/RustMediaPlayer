//! [`core::Decoder`] for `truehd` and `mlp`: packets hold one or more
//! access units; each becomes one interleaved frame (`s32` for 24-bit
//! streams, `s16` for 16-bit MLP) in FFmpeg's native channel order.

use super::core::{DecodedUnit, Kind, MlpCore, MlpError};
use crate::core::{
	self, AudioFrame, AudioState, Channels, CodecPrivate, CodecState, DecodeOut, Frame, Packet,
	Parameters, SampleFormat, SampleLayout, State, Time, TimeBase,
};
use crate::message::{Message, Result};

/// Decoder state kept in [`CodecPrivate::Mlp`].
#[derive(Debug, Clone)]
pub struct MlpDecoderState {
	core: MlpCore,
}

#[derive(Debug, Clone)]
pub struct MlpDecoder {
	kind: Kind,
}

impl MlpDecoder {
	pub fn truehd() -> Self {
		Self { kind: Kind::TrueHd }
	}

	pub fn mlp() -> Self {
		Self { kind: Kind::Mlp }
	}

	fn new_state(&self, channels: Option<u8>) -> Box<MlpDecoderState> {
		Box::new(MlpDecoderState { core: MlpCore::new(self.kind, channels.map(u32::from)) })
	}
}

fn frame_from(unit: DecodedUnit) -> AudioFrame {
	let (format, data) = if unit.is32 {
		(SampleFormat::S32, unit.samples.iter().flat_map(|v| v.to_le_bytes()).collect())
	} else {
		(SampleFormat::S16, unit.samples.iter().flat_map(|&v| (v as i16).to_le_bytes()).collect())
	};
	AudioFrame::new(
		data,
		unit.sample_rate,
		Channels::from_count(unit.channels as u8),
		format,
		SampleLayout::Interleaved,
	)
}

impl core::Decoder for MlpDecoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Audio(AudioState {
			sample_rate: parameters.sample_rate.unwrap_or(48_000),
			channels: Channels::from_count(parameters.channels.unwrap_or(2)),
			format: if self.kind == Kind::TrueHd { SampleFormat::S32 } else { SampleFormat::S16 },
			layout: SampleLayout::Interleaved,
			frame_size: 40,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			samples_consumed: 0,
			samples_produced: 0,
			buffer: Vec::new(),
			private: CodecPrivate::Mlp(self.new_state(parameters.channels)),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Audio(audio) = state else {
			return Err(Message::Codec("mlp decoder requires an audio state"));
		};
		if !matches!(audio.private, CodecPrivate::Mlp(_)) {
			audio.private = CodecPrivate::Mlp(self.new_state(Some(audio.channels.count())));
		}
		let CodecPrivate::Mlp(dec) = &mut audio.private else {
			return Err(Message::Codec("mlp decoder state missing"));
		};
		let mut frames = Vec::new();
		let mut rest = &packet.data[..];
		let mut pts = packet.pts;
		let mut error = None;
		while rest.len() >= 4 {
			let (used, res) = dec.core.decode_unit(rest);
			rest = &rest[used..];
			match res {
				Ok(Some(unit)) => {
					let n = unit.samples.len() / unit.channels.max(1);
					audio.sample_rate = unit.sample_rate;
					audio.channels = Channels::from_count(unit.channels as u8);
					audio.format = if unit.is32 { SampleFormat::S32 } else { SampleFormat::S16 };
					let mut frame = frame_from(unit);
					frame.pts = pts;
					// Later units in the same packet follow on.
					let rate = audio.sample_rate.max(1);
					pts = pts.and_then(|t| {
						let step = Time::new(n as u64, TimeBase::new(1, rate)).rescale(t.base())?;
						t.checked_add(step)
					});
					audio.samples_produced += n as u64;
					frames.push(Frame::Audio(frame));
				}
				Ok(None) => {}
				Err(e) => error = Some(e),
			}
		}
		audio.samples_consumed += packet.data.len() as u64;
		if frames.is_empty() {
			match error {
				Some(MlpError::Unsupported) => return Err(Message::Codec("mlp: unsupported stream")),
				Some(MlpError::Invalid) => return Err(Message::Codec("mlp: invalid access unit")),
				None => {}
			}
		}
		Ok(DecodeOut { value: frames })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		if let State::Audio(audio) = state {
			if let CodecPrivate::Mlp(dec) = &mut audio.private {
				dec.core.flush();
			}
		}
		Ok(DecodeOut { value: Vec::new() })
	}
}
