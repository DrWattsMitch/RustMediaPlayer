//! Android MediaCodec (NDK `AMediaCodec`): H.264, HEVC, VP8, VP9, AV1.
//!
//! FFmpeg: `mediacodecdec.c` with an output surface. The codec renders
//! into an `AImageReader` created with `AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE`
//! and `AIMAGE_FORMAT_PRIVATE`, so each frame is an `AHardwareBuffer` in
//! the driver's own YUV layout: import it with
//! `vkGetAndroidHardwareBufferPropertiesANDROID` (external format +
//! `VkSamplerYcbcrConversion`) or `eglGetNativeClientBufferANDROID`
//! (`GL_TEXTURE_EXTERNAL_OES`). Nothing is copied.
//!
//! Only hardware codecs are used: the software ones (`c2.android.*`,
//! `OMX.google.*`) are refused so the caller falls back to RMP's own
//! decoders, which are faster than those.
//!
//! The `ndk` crate wraps the C API, so this module needs little `unsafe`
//! of its own: only the `Send`/`Sync` claims on the NDK objects.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ndk::hardware_buffer::{HardwareBuffer, HardwareBufferUsage};
use ndk::media::image_reader::{AcquireResult, Image, ImageFormat, ImageReader};
use ndk::media::media_codec::{
	DequeuedInputBufferResult, DequeuedOutputBufferInfoResult, MediaCodec, MediaCodecDirection,
};
use ndk::media::media_format::MediaFormat;
use rmp::core::{Keyframe, Packet, Time};
use rmp::hw::bitstream::{self, h264_kind, hevc_kind};
use rmp::hw::{
	GpuFrame, GpuTexture, HwBackend, HwCodec, HwDecoder, HwDevice, HwStreamConfig, NativeSurface,
	Packetization, RawHandle, SurfaceFormat,
};
use rmp::{Message, Result};

const BUFFER_FLAG_END_OF_STREAM: u32 = 4;
const INPUT_TIMEOUT: Duration = Duration::from_millis(20);
const IMAGE_TIMEOUT: Duration = Duration::from_millis(100);

fn unsupported(msg: impl Into<String>) -> Message {
	Message::Unsupported(msg.into())
}

fn media(what: &'static str) -> impl Fn(ndk::media_error::MediaError) -> Message {
	move |e| Message::Unsupported(format!("mediacodec {what}: {e:?}"))
}

fn mime(codec: HwCodec) -> &'static str {
	match codec {
		HwCodec::H264 => "video/avc",
		HwCodec::Hevc => "video/hevc",
		HwCodec::Vp8 => "video/x-vnd.on2.vp8",
		HwCodec::Vp9 => "video/x-vnd.on2.vp9",
		HwCodec::Av1 => "video/av01",
	}
}

fn is_software(name: &str) -> bool {
	let n = name.to_ascii_lowercase();
	n.starts_with("omx.google.")
		|| n.starts_with("c2.android.")
		|| n.contains(".sw.")
		|| n.ends_with(".sw")
}

/// MediaCodec: no device to open; codecs are found per stream.
#[derive(Debug, Clone, Default)]
pub struct MediaCodecDevice;

impl MediaCodecDevice {
	pub fn open() -> Result<Self> {
		Ok(Self)
	}

	fn hardware_codec(config: &HwStreamConfig) -> Result<(MediaCodec, String)> {
		let ty = mime(config.codec);
		let codec =
			MediaCodec::from_decoder_type(ty).ok_or_else(|| unsupported(format!("no {ty} decoder")))?;
		let name = codec.name().unwrap_or_default();
		if is_software(&name) {
			return Err(unsupported(format!("the only {ty} decoder is software ({name})")));
		}
		Ok((codec, name))
	}
}

impl HwDevice for MediaCodecDevice {
	fn backend(&self) -> HwBackend {
		HwBackend::MediaCodec
	}

	fn description(&self) -> String {
		"MediaCodec".into()
	}

	fn probe(&self, config: &HwStreamConfig) -> Result<()> {
		if config.width == 0 || config.height == 0 {
			return Err(unsupported("mediacodec needs the picture size up front"));
		}
		Self::hardware_codec(config).map(|_| ())
	}

	fn open(&self, config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
		Ok(Box::new(McDecoder::new(config)?))
	}
}

/// The image reader the codec renders into. Images must not outlive it
/// (`AImageReader_delete` frees them), so every frame holds an `Arc`.
struct Reader(ImageReader);

// SAFETY: AImageReader calls are thread-safe (the NDK documents
// acquire/delete as callable from any thread); this wrapper only acquires
// on the decoder's thread and drops from whichever thread lets go last.
unsafe impl Send for Reader {}
unsafe impl Sync for Reader {}

struct Codec(MediaCodec);

// SAFETY: an AMediaCodec may be used from any thread as long as calls are
// not concurrent; it is only reached through `&mut McDecoder`.
unsafe impl Send for Codec {}

struct FrameInfo {
	pts: Option<Time>,
	keyframe: Keyframe,
}

/// An [`HwDecoder`] on an `AMediaCodec` with an `AImageReader` surface.
pub struct McDecoder {
	codec: Codec,
	reader: Arc<Reader>,
	config: HwStreamConfig,
	pending: HashMap<u64, FrameInfo>,
	next_id: u64,
	need_key: bool,
	ended: bool,
}

impl McDecoder {
	fn new(config: &HwStreamConfig) -> Result<Self> {
		let (codec, _) = MediaCodecDevice::hardware_codec(config)?;
		let max_images = (config.extra_surfaces + 3) as i32;
		let reader = ImageReader::new_with_usage(
			config.width as i32,
			config.height as i32,
			ImageFormat::PRIVATE,
			HardwareBufferUsage::GPU_SAMPLED_IMAGE,
			max_images,
		)
		.map_err(media("AImageReader_newWithUsage"))?;
		let window = reader.window().map_err(media("AImageReader_getWindow"))?;
		let mut format = MediaFormat::new();
		format.set_str("mime", mime(config.codec));
		format.set_i32("width", config.width as i32);
		format.set_i32("height", config.height as i32);
		let sets = &config.parameter_sets;
		match config.codec {
			HwCodec::H264 if !sets.sps.is_empty() => {
				format.set_buffer("csd-0", &bitstream::annex_b(sets.sps.iter().map(Vec::as_slice)));
				format.set_buffer("csd-1", &bitstream::annex_b(sets.pps.iter().map(Vec::as_slice)));
			}
			HwCodec::Hevc if !sets.sps.is_empty() => {
				format.set_buffer("csd-0", &bitstream::parameter_sets_annex_b(sets));
			}
			HwCodec::Av1 | HwCodec::Vp9 if !config.extradata.is_empty() => {
				format.set_buffer("csd-0", &config.extradata);
			}
			_ => {}
		}
		codec
			.configure(&format, Some(&window), MediaCodecDirection::Decoder)
			.map_err(media("configure"))?;
		codec.start().map_err(media("start"))?;
		Ok(Self {
			codec: Codec(codec),
			reader: Arc::new(Reader(reader)),
			config: config.clone(),
			pending: HashMap::new(),
			next_id: 1,
			need_key: true,
			ended: false,
		})
	}

	/// The packet as MediaCodec wants it: Annex B for H.264/HEVC.
	fn payload(&self, packet: &Packet) -> (Vec<u8>, bool) {
		match self.config.packetization {
			Packetization::AnnexB | Packetization::LengthPrefixed(_) => {
				let nals = bitstream::split_nals(&packet.data, self.config.packetization);
				let key = match self.config.codec {
					HwCodec::H264 => nals.iter().any(|n| bitstream::h264_nal_type(n) == Some(h264_kind::IDR)),
					_ => nals.iter().any(|n| {
						bitstream::hevc_nal_type(n)
							.is_some_and(|t| (hevc_kind::BLA_W_LP..=hevc_kind::CRA).contains(&t))
					}),
				};
				(bitstream::annex_b(nals), key)
			}
			_ => (packet.data.clone(), packet.keyframe),
		}
	}

	fn queue(&mut self, data: &[u8], id: u64, flags: u32) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		let start = Instant::now();
		loop {
			match self.codec.0.dequeue_input_buffer(INPUT_TIMEOUT).map_err(media("dequeueInputBuffer"))? {
				DequeuedInputBufferResult::Buffer(mut buffer) => {
					let dst = buffer.buffer_mut();
					if dst.len() < data.len() {
						return Err(Message::Codec("mediacodec input buffer too small for the packet"));
					}
					for (d, &s) in dst.iter_mut().zip(data) {
						d.write(s);
					}
					self
						.codec
						.0
						.queue_input_buffer(buffer, 0, data.len(), id, flags)
						.map_err(media("queueInputBuffer"))?;
					return Ok(out);
				}
				// Input full: make room by taking finished frames.
				DequeuedInputBufferResult::TryAgainLater => {
					out.extend(self.drain_output(Duration::ZERO)?);
					if start.elapsed() > Duration::from_secs(2) {
						return Err(Message::Codec("mediacodec stopped accepting input"));
					}
				}
			}
		}
	}

	/// Takes every frame the codec has finished, waiting up to `wait` for
	/// the first one.
	fn drain_output(&mut self, wait: Duration) -> Result<Vec<GpuFrame>> {
		let mut out = Vec::new();
		let mut timeout = wait;
		loop {
			let codec = &self.codec.0;
			match codec.dequeue_output_buffer(timeout).map_err(media("dequeueOutputBuffer"))? {
				DequeuedOutputBufferInfoResult::Buffer(buffer) => {
					let info = *buffer.info();
					let eos = info.flags() & BUFFER_FLAG_END_OF_STREAM != 0;
					let has_picture = info.size() > 0 || !eos;
					codec.release_output_buffer(buffer, has_picture).map_err(media("releaseOutputBuffer"))?;
					if has_picture && let Some(frame) = self.take_image(info.presentation_time_us() as u64)? {
						out.push(frame);
					}
					if eos {
						self.ended = true;
						return Ok(out);
					}
				}
				DequeuedOutputBufferInfoResult::TryAgainLater => return Ok(out),
				DequeuedOutputBufferInfoResult::OutputFormatChanged
				| DequeuedOutputBufferInfoResult::OutputBuffersChanged => {}
			}
			timeout = Duration::ZERO;
		}
	}

	/// The image rendered for input `id` (rendering is asynchronous).
	fn take_image(&mut self, id: u64) -> Result<Option<GpuFrame>> {
		let info =
			self.pending.remove(&id).unwrap_or(FrameInfo { pts: None, keyframe: Keyframe::NonKey });
		let start = Instant::now();
		let image = loop {
			match self.reader.0.acquire_next_image().map_err(media("acquireNextImage"))? {
				AcquireResult::Image(image) => break image,
				AcquireResult::MaxImagesAcquired => {
					return Err(Message::Codec(
						"hardware surface pool exhausted (the application holds too many frames)",
					));
				}
				_ if start.elapsed() < IMAGE_TIMEOUT => std::thread::sleep(Duration::from_millis(1)),
				_ => return Ok(None), // dropped by the codec
			}
		};
		let crop = image.crop_rect().ok();
		let (w, h) = match crop {
			Some(c) if c.right > c.left && c.bottom > c.top => {
				((c.right - c.left) as u32, (c.bottom - c.top) as u32)
			}
			_ => (image.width().unwrap_or(0) as u32, image.height().unwrap_or(0) as u32),
		};
		let buffer = image.hardware_buffer().map_err(media("AImage_getHardwareBuffer"))?;
		let texture = McTexture { buffer, image, _reader: self.reader.clone() };
		Ok(Some(GpuFrame::new(Arc::new(texture), w, h, SurfaceFormat::Opaque, info.pts, info.keyframe)))
	}
}

impl HwDecoder for McDecoder {
	fn backend(&self) -> HwBackend {
		HwBackend::MediaCodec
	}

	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>> {
		let (data, key) = self.payload(packet);
		if (self.need_key && !key) || data.is_empty() {
			return Ok(Vec::new());
		}
		self.need_key = false;
		let id = self.next_id;
		self.next_id += 1;
		self.pending.insert(
			id,
			FrameInfo { pts: packet.pts, keyframe: if key { Keyframe::Key } else { Keyframe::NonKey } },
		);
		let mut out = self.queue(&data, id, 0)?;
		out.extend(self.drain_output(Duration::ZERO)?);
		Ok(out)
	}

	fn flush(&mut self) -> Result<Vec<GpuFrame>> {
		let id = self.next_id;
		let mut out = self.queue(&[], id, BUFFER_FLAG_END_OF_STREAM)?;
		let start = Instant::now();
		while !self.ended && start.elapsed() < Duration::from_secs(2) {
			out.extend(self.drain_output(INPUT_TIMEOUT)?);
		}
		// Ready for more input (after a seek back, say).
		self.codec.0.flush().map_err(media("flush"))?;
		self.ended = false;
		self.need_key = true;
		self.pending.clear();
		Ok(out)
	}

	fn reset(&mut self) -> Result<()> {
		self.codec.0.flush().map_err(media("flush"))?;
		self.pending.clear();
		self.need_key = true;
		Ok(())
	}
}

/// A frame: the `AImage` (released on drop) and its `AHardwareBuffer`.
struct McTexture {
	/// Borrowed from `image`; valid while it is.
	buffer: HardwareBuffer,
	image: Image,
	/// Dropped after `image`.
	_reader: Arc<Reader>,
}

// SAFETY: AImage_delete and AHardwareBuffer handles may be used from any
// thread; the image is only read (its buffer handle) and deleted once.
unsafe impl Send for McTexture {}
unsafe impl Sync for McTexture {}

impl std::fmt::Debug for McTexture {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("McTexture").field("buffer", &self.buffer.as_ptr()).finish()
	}
}

impl GpuTexture for McTexture {
	fn native(&self) -> NativeSurface {
		let _ = &self.image;
		NativeSurface::AHardwareBuffer {
			buffer: RawHandle::new(self.buffer.as_ptr() as usize).expect("non-null buffer"),
		}
	}
}
