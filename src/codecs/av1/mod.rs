//! AV1 decoding through `rav1d`, the Rust port of dav1d (BSD-2-Clause).
//!
//! The decoder proper (OBU parsing, prediction, transforms, loop filters,
//! CDEF, loop restoration, film grain, frame and tile threading, SIMD) is
//! rav1d's. RMP adds the [`core::Decoder`] glue and keeps every `unsafe`
//! call in [`dav1d`], a small wrapper that copies pictures into owned
//! frames. Enabled by the default `av1` feature.

mod dav1d;
pub mod encoder;

pub use dav1d::{Layout, Picture};

use crate::codecs::resilience::{ErrorPolicy, ErrorStats, Recovery, default_error_policy};
use crate::codecs::threading;
use crate::core::Keyframe;
use crate::core::{
	self, CodecPrivate, CodecState, DecodeOut, Frame, Packet, Parameters, State, Time, TimeBase,
	VideoFrame, VideoState, video,
};
use crate::message::{Message, Result};

/// Decoder state: an open rav1d context (re-opened lazily, so cloning a
/// state yields a fresh decoder rather than sharing one).
pub struct Av1DecoderState {
	ctx: Option<dav1d::Context>,
	threads: usize,
	/// `configOBUs` from the `av1C` box, sent ahead of the first packet.
	config_obus: Vec<u8>,
	time_base: Option<TimeBase>,
	/// From the last sequence header seen: every frame is a key frame.
	reduced_still_picture: bool,
	/// Error policy and concealment state, used by [`Av1Decoder`].
	recovery: Recovery,
}

impl std::fmt::Debug for Av1DecoderState {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("Av1DecoderState")
			.field("open", &self.ctx.is_some())
			.field("threads", &self.threads)
			.finish()
	}
}

impl Clone for Av1DecoderState {
	fn clone(&self) -> Self {
		Self {
			ctx: None,
			threads: self.threads,
			config_obus: self.config_obus.clone(),
			time_base: self.time_base,
			reduced_still_picture: self.reduced_still_picture,
			recovery: self.recovery.clone(),
		}
	}
}

impl Av1DecoderState {
	/// `threads` worker threads (0: one per core, as dav1d does).
	pub fn new(extradata: &[u8], threads: usize) -> Self {
		// av1C: 4 header bytes (marker/version, profile/level, tier/depth...,
		// presentation delay) followed by configOBUs.
		let config_obus = if extradata.len() > 4 && extradata[0] & 0x80 != 0 {
			extradata[4..].to_vec()
		} else {
			Vec::new()
		};
		let mut reduced_still_picture = false;
		is_key_temporal_unit(&config_obus, &mut reduced_still_picture);
		Self {
			ctx: None,
			threads,
			config_obus,
			time_base: None,
			reduced_still_picture,
			recovery: Recovery::default(),
		}
	}

	/// What [`Av1Decoder`] does with a packet that fails to decode.
	pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
		self.recovery.set_policy(policy);
		self
	}

	/// Decode errors, skipped packets and concealed pictures so far.
	pub fn error_stats(&self) -> ErrorStats {
		self.recovery.stats()
	}

	fn context(&mut self) -> Result<&mut dav1d::Context> {
		if self.ctx.is_none() {
			let mut ctx =
				dav1d::Context::open(self.threads).ok_or(Message::Codec("av1: cannot open decoder"))?;
			if !self.config_obus.is_empty() {
				// Sequence header ahead of the first temporal unit; no picture.
				let _ = ctx.decode(&self.config_obus, i64::MIN);
			}
			self.ctx = Some(ctx);
		}
		Ok(self.ctx.as_mut().expect("opened above"))
	}

	/// Decodes one temporal unit; returns the pictures now available.
	pub fn decode_packet(&mut self, data: &[u8], timestamp: i64) -> Result<Vec<Picture>> {
		self.context()?.decode(data, timestamp).map_err(|_| Message::Codec("av1: invalid bitstream"))
	}

	/// Returns the pictures still queued in the decoder.
	pub fn drain(&mut self) -> Result<Vec<Picture>> {
		match self.ctx.as_mut() {
			Some(c) => c.flush_out().map_err(|_| Message::Codec("av1: invalid bitstream")),
			None => Ok(Vec::new()),
		}
	}

	pub fn reset(&mut self) {
		if let Some(c) = self.ctx.as_mut() {
			c.flush();
		}
		self.recovery.restart();
	}

	/// Pictures still in rav1d's frame threads after a failure, then a
	/// fresh context (re-sent the `av1C` sequence header) for the resync:
	/// dav1d keeps a broken context's error and references, so it is closed.
	fn salvage(&mut self) -> Vec<Picture> {
		let rescued = self.ctx.as_mut().and_then(|c| c.flush_out().ok()).unwrap_or_default();
		self.ctx = None;
		rescued
	}
}

/// Whether a temporal unit starts with a key frame: the first frame header
/// (`OBU_FRAME` or `OBU_FRAME_HEADER`) has `show_existing_frame = 0` and
/// `frame_type = KEY_FRAME`, or the sequence is a reduced still picture
/// (spec §5.3, §5.5, §5.9.2). Sequence headers on the way update
/// `reduced_still`. Only the OBU headers and the first bits are read.
fn is_key_temporal_unit(data: &[u8], reduced_still: &mut bool) -> bool {
	const OBU_SEQUENCE_HEADER: u8 = 1;
	const OBU_FRAME_HEADER: u8 = 3;
	const OBU_FRAME: u8 = 6;
	let mut at = 0usize;
	while at < data.len() {
		let header = data[at];
		if header & 0x80 != 0 {
			return false; // forbidden bit
		}
		let kind = (header >> 3) & 0xF;
		let extension = header & 0x04 != 0;
		let has_size = header & 0x02 != 0;
		at += 1 + usize::from(extension);
		let size = if has_size {
			let Some((size, len)) = leb128(data.get(at..).unwrap_or_default()) else { return false };
			at += len;
			size
		} else {
			data.len().saturating_sub(at)
		};
		let Some(payload) = at.checked_add(size).and_then(|end| data.get(at..end)) else {
			return false;
		};
		match kind {
			// seq_profile (3), still_picture (1), reduced_still_picture_header (1)
			OBU_SEQUENCE_HEADER => {
				if let Some(&b) = payload.first() {
					*reduced_still = b & 0x08 != 0;
				}
			}
			OBU_FRAME | OBU_FRAME_HEADER => {
				if *reduced_still {
					return true;
				}
				// show_existing_frame (1), frame_type (2): KEY_FRAME is 0.
				return payload.first().is_some_and(|&b| b & 0xE0 == 0);
			}
			_ => {}
		}
		at += size;
	}
	false
}

/// An unsigned LEB128 value (at most 8 bytes, spec §4.10.5) and its length.
fn leb128(data: &[u8]) -> Option<(usize, usize)> {
	let mut value = 0u64;
	for (i, &b) in data.iter().take(8).enumerate() {
		value |= u64::from(b & 0x7F) << (7 * i);
		if b & 0x80 == 0 {
			return usize::try_from(value).ok().map(|v| (v, i + 1));
		}
	}
	None
}

fn pixel_of(p: &Picture) -> video::Pixel {
	let format = match p.layout {
		Layout::I400 => video::PixelFormat::Gray,
		Layout::I420 => video::PixelFormat::YUV420,
		Layout::I422 => video::PixelFormat::YUV422,
		Layout::I444 => video::PixelFormat::YUV444,
	};
	video::Pixel { depth: p.bit_depth, format }
}

/// [`core::Decoder`] for `av1`: one temporal unit per packet in, decoded
/// pictures out in presentation order (planar YUV, 8 or 10/12-bit).
/// Bad packets are handled by the error policy
/// ([`crate::codecs::resilience`]): concealed by default.
#[derive(Debug, Clone, Default)]
pub struct Av1Decoder {
	threads: usize,
	/// `None`: [`default_error_policy`] when the state is created.
	policy: Option<ErrorPolicy>,
}

impl Av1Decoder {
	pub fn new() -> Self {
		Self::default()
	}

	/// Worker threads for rav1d (0: [`threading::default_threads`], which
	/// honours `RMP_THREADS`).
	pub fn with_threads(threads: usize) -> Self {
		Self { threads, policy: None }
	}

	pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
		self.policy = Some(policy);
		self
	}

	fn new_state(&self, extradata: &[u8]) -> Av1DecoderState {
		Av1DecoderState::new(extradata, self.thread_count())
			.with_error_policy(self.policy.unwrap_or_else(default_error_policy))
	}

	fn thread_count(&self) -> usize {
		if self.threads == 0 { threading::default_threads() } else { self.threads }
	}
}

fn to_frames(pictures: Vec<Picture>, base: Option<TimeBase>) -> Vec<Frame> {
	pictures
		.into_iter()
		.map(|p| {
			let pts = base.filter(|_| p.timestamp >= 0).map(|b| Time::new(p.timestamp as u64, b));
			let key = if p.keyframe { Keyframe::Key } else { Keyframe::NonKey };
			let (w, h, pixel) = (p.width as u32, p.height as u32, pixel_of(&p));
			Frame::Video(VideoFrame::from_packed(p.data, w, h, pixel, key, pts).with_hdr(p.hdr))
		})
		.collect()
}

/// The stream's shape from the decoded pictures (concealed ones repeat an
/// earlier picture and tell nothing new).
fn note_shape(video: &mut VideoState, frames: &[Frame]) {
	for frame in frames {
		if let Frame::Video(v) = frame {
			if !v.corrupt {
				video.width = v.width;
				video.height = v.height;
				video.pixel = v.pixel.clone();
				video.has_keyframe |= v.keyframe == Keyframe::Key;
			}
		}
	}
}

impl Av1DecoderState {
	/// One packet under the error policy: decoded pictures, with a
	/// concealed one (marked [`VideoFrame::corrupt`]) in place of a packet
	/// that failed or was skipped while waiting for a key frame.
	fn decode_resilient(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
		if let Some(t) = packet.pts {
			self.time_base = Some(t.base());
		}
		let ts = packet.pts.map_or(-1, |t| t.ticks() as i64);
		let key = is_key_temporal_unit(&packet.data, &mut self.reduced_still_picture);
		if !self.recovery.admits(key) {
			return Ok(self.recovery.skipped(packet.pts));
		}
		// Failing to open the decoder is not the stream's fault: no concealing.
		self.context()?;
		let base = self.time_base;
		match self.decode_packet(&packet.data, ts) {
			Ok(pictures) => {
				if key {
					self.recovery.resynced();
				}
				let frames = to_frames(pictures, base);
				self.recovery.decoded(&frames);
				Ok(frames)
			}
			Err(e) => {
				let mut frames = Vec::new();
				if self.recovery.policy() == ErrorPolicy::Conceal {
					// Pictures of earlier, good packets still in flight come
					// out first, then the concealed one for this packet.
					frames = to_frames(self.salvage(), base);
					self.recovery.decoded(&frames);
				}
				frames.extend(self.recovery.failed(e, packet.pts, "av1")?);
				Ok(frames)
			}
		}
	}

	fn drain_resilient(&mut self) -> Result<Vec<Frame>> {
		match self.drain() {
			Ok(pictures) => Ok(to_frames(pictures, self.time_base)),
			// Frame threads can report a bad packet only now; nothing
			// follows to conceal for, so the queued pictures are lost.
			Err(e) => {
				self.ctx = None;
				self.recovery.failed(e, None, "av1").map(|_| Vec::new())
			}
		}
	}
}

impl core::Decoder for Av1Decoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Video(VideoState {
			width: parameters.width.unwrap_or(0),
			height: parameters.height.unwrap_or(0),
			pixel: video::Pixel { depth: 8, format: video::PixelFormat::YUV420 },
			reorder: Vec::new(),
			has_keyframe: false,
			hdr: parameters.hdr,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: CodecPrivate::Av1(Box::new(self.new_state(&parameters.extradata))),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Video(video) = state else {
			return Err(Message::Codec("av1 decoder requires a video state"));
		};
		if !matches!(video.private, CodecPrivate::Av1(_)) {
			let dec = self.new_state(&video.codec_state.extradata);
			video.private = CodecPrivate::Av1(Box::new(dec));
		}
		let CodecPrivate::Av1(dec) = &mut video.private else {
			return Err(Message::Codec("av1 decoder state missing"));
		};
		let mut frames = dec.decode_resilient(&packet)?;
		note_shape(video, &frames);
		video.attach_hdr(&mut frames);
		Ok(DecodeOut { value: frames })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		let State::Video(video) = state else { return Ok(DecodeOut { value: Vec::new() }) };
		let CodecPrivate::Av1(dec) = &mut video.private else {
			return Ok(DecodeOut { value: Vec::new() });
		};
		let mut frames = dec.drain_resilient()?;
		note_shape(video, &frames);
		video.attach_hdr(&mut frames);
		Ok(DecodeOut { value: frames })
	}
}
