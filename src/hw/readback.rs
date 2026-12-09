//! A hardware decoder in a software pipeline.

use std::sync::Mutex;

use super::{GpuFrame, HwDecoder};
use crate::core::{
	self, CodecPrivate, CodecState, DecodeOut, Frame, Packet, Parameters, State, VideoState, video,
};
use crate::message::{Message, Result};

/// Runs an [`HwDecoder`] behind the [`core::Decoder`] interface by
/// downloading every frame into system memory (FFmpeg's
/// `-hwaccel X` without `-hwaccel_output_format`).
///
/// This is for transcoding and tests. A player should call the
/// [`HwDecoder`] directly and keep frames on the GPU.
pub struct ReadbackDecoder {
	inner: Mutex<Box<dyn HwDecoder>>,
}

impl ReadbackDecoder {
	pub fn new(decoder: Box<dyn HwDecoder>) -> Self {
		Self { inner: Mutex::new(decoder) }
	}

	fn run(&self, f: impl FnOnce(&mut dyn HwDecoder) -> Result<Vec<GpuFrame>>) -> Result<DecodeOut> {
		let mut guard = self.inner.lock().map_err(|_| Message::Codec("hardware decoder poisoned"))?;
		let frames = f(guard.as_mut())?;
		let value =
			frames.iter().map(|f| f.download().map(Frame::Video)).collect::<Result<Vec<_>>>()?;
		Ok(DecodeOut { value })
	}
}

impl core::Decoder for ReadbackDecoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Video(VideoState {
			width: parameters.width.unwrap_or(0),
			height: parameters.height.unwrap_or(0),
			pixel: video::Pixel::default(),
			reorder: Vec::new(),
			has_keyframe: false,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: CodecPrivate::None,
		})
	}

	fn decode(&self, _state: &mut State, packet: Packet) -> Result<DecodeOut> {
		self.run(|d| d.decode(&packet))
	}

	fn flush(&self, _state: &mut State) -> Result<DecodeOut> {
		self.run(|d| d.flush())
	}
}
