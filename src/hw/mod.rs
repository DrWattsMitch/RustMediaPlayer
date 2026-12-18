//! Hardware video decoding, the platform-neutral half (FFmpeg's
//! `AVHWAccel`, `AVHWDeviceContext` and `AVHWFramesContext`).
//!
//! Everything in this module is safe Rust. The platform APIs (VideoToolbox,
//! VAAPI, D3D11VA, MediaCodec) are called from the separate `rmp-hwaccel`
//! crate, which implements the traits defined here. That keeps every
//! `unsafe` block and every C type out of `rmp` itself.
//!
//! * [`HwDecoder`]: a running decoder. Packets in, [`GpuFrame`]s out, in
//!   display order. Frames stay in GPU memory; [`GpuFrame::native`] gives the
//!   platform handle (IOSurface/CVPixelBuffer, VA surface or DMA-BUF,
//!   `ID3D11Texture2D` + array slice, `AHardwareBuffer`) for a renderer to
//!   bind as a texture without copying.
//! * [`HwDevice`]: an opened GPU/driver that can [`HwDevice::probe`] a
//!   stream and [`HwDevice::open`] decoders for it.
//! * [`HwStreamConfig`]: what a backend needs to know about a stream,
//!   derived from the container's [`Parameters`] (codec, size, bit depth,
//!   chroma, profile, parameter sets, NAL framing).
//! * [`h264`]: a slice-level H.264 front end for the APIs that only
//!   accelerate the reconstruction (VAAPI, D3D11VA, Vulkan Video). It parses
//!   parameter sets and slice headers, keeps the DPB, builds reference lists
//!   and reorders output, and hands each picture to an [`h264::H264Accel`].
//!   VideoToolbox and MediaCodec take the bitstream themselves.
//! * [`bitstream`]: `avcC`/`hvcC` parsing and Annex B ↔ length-prefixed
//!   conversion.
//! * [`ReadbackDecoder`]: wraps an [`HwDecoder`] as a plain
//!   [`crate::core::Decoder`] by downloading each frame, for pipelines
//!   (transcoding) that need samples in system memory.
//!
//! Choosing a backend and falling back to software is [`open_first`]: it
//! tries each device in order and returns why each one declined.
//! [`choose`] layers FFmpeg's `-hwaccel` rules (none / auto / a named
//! backend) on top of it for the transcode pipeline.

pub mod accel;
pub mod av1;
pub mod bitstream;
pub mod h264;
pub mod hevc;
mod readback;
mod reorder;
mod select;
mod slots;
mod surface;
pub mod vp9;

use std::fmt;

pub use readback::ReadbackDecoder;
pub use reorder::ReorderQueue;
pub use select::{BACKENDS, DeviceList, HwAccel, HwChoice, HwDevices, choose};
pub use slots::{Slot, SlotPool};
pub use surface::{
	ColorInfo, DmaBuf, DmaBufPlane, GpuFrame, GpuTexture, NativeSurface, RawHandle, SurfaceFormat,
};

use crate::core::{Packet, Parameters, Pixel, PixelFormat, Stream};
use crate::message::{Message, Result};

/// A hardware decoding API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HwBackend {
	/// Apple VideoToolbox (macOS, iOS, tvOS).
	VideoToolbox,
	/// Video Acceleration API (Linux, BSD): Intel, AMD (Mesa), NVIDIA via
	/// `nvidia-vaapi-driver`.
	Vaapi,
	/// `VK_KHR_video_decode_queue` (Linux, Windows, Android).
	VulkanVideo,
	/// Direct3D 11 Video (DXVA) on Windows.
	D3d11va,
	/// Android `AMediaCodec` (NDK).
	MediaCodec,
	/// A test double; never a real device.
	Mock,
}

impl HwBackend {
	/// FFmpeg's `-hwaccel` name.
	pub const fn name(self) -> &'static str {
		match self {
			HwBackend::VideoToolbox => "videotoolbox",
			HwBackend::Vaapi => "vaapi",
			HwBackend::VulkanVideo => "vulkan",
			HwBackend::D3d11va => "d3d11va",
			HwBackend::MediaCodec => "mediacodec",
			HwBackend::Mock => "mock",
		}
	}
}

impl fmt::Display for HwBackend {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.name())
	}
}

/// Codecs a hardware backend may accelerate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HwCodec {
	H264,
	Hevc,
	Vp8,
	Vp9,
	Av1,
}

impl HwCodec {
	/// From RMP's (FFmpeg's) codec ID.
	pub fn from_id(id: &str) -> Option<Self> {
		Some(match id {
			"h264" => HwCodec::H264,
			"hevc" => HwCodec::Hevc,
			"vp8" => HwCodec::Vp8,
			"vp9" => HwCodec::Vp9,
			"av1" => HwCodec::Av1,
			_ => return None,
		})
	}

	pub const fn id(self) -> &'static str {
		match self {
			HwCodec::H264 => "h264",
			HwCodec::Hevc => "hevc",
			HwCodec::Vp8 => "vp8",
			HwCodec::Vp9 => "vp9",
			HwCodec::Av1 => "av1",
		}
	}
}

/// Chroma sampling of the coded pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChromaFormat {
	Mono,
	Yuv420,
	Yuv422,
	Yuv444,
}

/// How packets frame the bitstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packetization {
	/// H.264/HEVC with `00 00 01` start codes (MPEG-TS, raw `.h264`).
	AnnexB,
	/// H.264/HEVC with big-endian NAL lengths of this many bytes (MP4 and
	/// Matroska: `avcC` / `hvcC`).
	LengthPrefixed(usize),
	/// One compressed frame (or VP9 superframe) per packet.
	Frame,
	/// AV1 low-overhead OBUs (temporal units).
	Obu,
}

/// H.264/HEVC parameter sets, as escaped NAL units with their header bytes
/// and without start codes or length prefixes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParameterSets {
	pub vps: Vec<Vec<u8>>,
	pub sps: Vec<Vec<u8>>,
	pub pps: Vec<Vec<u8>>,
}

impl ParameterSets {
	pub fn is_empty(&self) -> bool {
		self.vps.is_empty() && self.sps.is_empty() && self.pps.is_empty()
	}
}

/// What a backend needs to know about a stream to probe and open it.
#[derive(Debug, Clone)]
pub struct HwStreamConfig {
	pub codec: HwCodec,
	/// Display size, or 0 when the container did not say (the backend
	/// takes it from the bitstream).
	pub width: u32,
	pub height: u32,
	pub bit_depth: u8,
	pub chroma: ChromaFormat,
	/// `profile_idc` (H.264), `general_profile_idc` (HEVC), `seq_profile`
	/// (AV1) or the VP9 profile, when known.
	pub profile: Option<u32>,
	/// `level_idc` (H.264), `general_level_idc` (HEVC), `seq_level_idx`
	/// (AV1).
	pub level: Option<u32>,
	/// The container's codec configuration, unchanged (`avcC`, `hvcC`,
	/// `av1C` body, VP9 `vpcC`, or Annex B parameter sets).
	pub extradata: Vec<u8>,
	pub packetization: Packetization,
	/// Parameter sets found in [`Self::extradata`] (H.264/HEVC). Empty
	/// when they only come in-band.
	pub parameter_sets: ParameterSets,
	/// Pictures held back for display reordering, when the stream says
	/// (`max_num_reorder_frames`, `sps_max_num_reorder_pics`).
	pub reorder_depth: Option<usize>,
	/// Surfaces to allocate on top of what the codec needs, for frames the
	/// application holds (queued for display, in a render pipeline...).
	/// FFmpeg's `extra_hw_frames`.
	pub extra_surfaces: usize,
}

/// Default for [`HwStreamConfig::extra_surfaces`]: a triple-buffered
/// swapchain plus a small display queue.
pub const DEFAULT_EXTRA_SURFACES: usize = 6;

impl HwStreamConfig {
	/// Describes `stream` for the hardware backends. Fails with
	/// [`Message::Unsupported`] for codecs no backend accelerates.
	pub fn from_stream(stream: &Stream) -> Result<Self> {
		Self::from_parameters(&stream.parameters)
	}

	pub fn from_parameters(params: &Parameters) -> Result<Self> {
		let id = params.codec.id.as_str();
		let codec = HwCodec::from_id(id)
			.ok_or_else(|| Message::Unsupported(format!("no hardware decoding for codec '{id}'")))?;
		let pixel = params.pixel_format.as_deref().and_then(Pixel::from_name);
		let mut cfg = Self {
			codec,
			width: params.width.unwrap_or(0),
			height: params.height.unwrap_or(0),
			bit_depth: pixel.as_ref().map_or(8, |p| p.depth),
			chroma: pixel.as_ref().map_or(ChromaFormat::Yuv420, |p| chroma_of(p.format)),
			profile: None,
			level: params.profile.as_ref().and_then(|p| p.level),
			extradata: params.extradata.clone(),
			packetization: Packetization::Frame,
			parameter_sets: ParameterSets::default(),
			reorder_depth: None,
			extra_surfaces: DEFAULT_EXTRA_SURFACES,
		};
		match codec {
			HwCodec::H264 => bitstream::describe_h264(&mut cfg),
			HwCodec::Hevc => bitstream::describe_hevc(&mut cfg),
			HwCodec::Av1 => {
				cfg.packetization = Packetization::Obu;
				bitstream::describe_av1(&mut cfg);
			}
			HwCodec::Vp8 => cfg.reorder_depth = Some(0),
			HwCodec::Vp9 => {
				// VP9 has no reordering visible to the decoder's caller:
				// hidden alt-refs come out as superframes.
				cfg.reorder_depth = Some(0);
				if let Some(name) = params.profile.as_ref().map(|p| p.name.as_str()) {
					cfg.profile = name.trim_start_matches("Profile ").parse().ok();
				}
			}
		}
		Ok(cfg)
	}

	/// `true` for H.264/HEVC packets that carry NAL length prefixes.
	pub fn is_length_prefixed(&self) -> bool {
		matches!(self.packetization, Packetization::LengthPrefixed(_))
	}
}

fn chroma_of(format: PixelFormat) -> ChromaFormat {
	match format {
		PixelFormat::Gray => ChromaFormat::Mono,
		PixelFormat::YUV422 => ChromaFormat::Yuv422,
		PixelFormat::YUV444 | PixelFormat::YUVA444 => ChromaFormat::Yuv444,
		_ => ChromaFormat::Yuv420,
	}
}

/// A running hardware decoder.
///
/// Frames come out in display order, each holding a GPU surface until it
/// is dropped. A decoder owns a fixed pool of surfaces (the codec's DPB
/// plus [`HwStreamConfig::extra_surfaces`]): holding more frames than that
/// makes [`HwDecoder::decode`] fail instead of blocking.
pub trait HwDecoder: Send {
	fn backend(&self) -> HwBackend;

	/// Decodes one packet (an access unit / temporal unit / frame) and
	/// returns the pictures that became ready for display.
	fn decode(&mut self, packet: &Packet) -> Result<Vec<GpuFrame>>;

	/// Drains every picture still held for reordering (end of stream).
	fn flush(&mut self) -> Result<Vec<GpuFrame>>;

	/// Drops all decoding state, as after a seek. The next packet must be
	/// a random access point. Frames already returned stay valid.
	fn reset(&mut self) -> Result<()>;
}

/// An opened hardware device (a GPU and its driver, through one API).
pub trait HwDevice: Send + Sync {
	fn backend(&self) -> HwBackend;

	/// Human-readable driver/device description, e.g.
	/// `"VAAPI 1.20 / Intel iHD 24.1.0 (/dev/dri/renderD128)"`.
	fn description(&self) -> String;

	/// `Ok(())` if [`HwDevice::open`] should succeed for `config`, or
	/// [`Message::Unsupported`] with the reason (profile, bit depth, size,
	/// chroma format the device can't do).
	fn probe(&self, config: &HwStreamConfig) -> Result<()>;

	fn open(&self, config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>>;
}

/// Opens a decoder on the first device that accepts `config`.
///
/// On failure the error lists why each device declined, so a player can
/// log it and fall back to the software decoder
/// ([`crate::core::Resolver::decoder_for`]).
pub fn open_first(
	devices: &[Box<dyn HwDevice>],
	config: &HwStreamConfig,
) -> Result<Box<dyn HwDecoder>> {
	let mut reasons = Vec::new();
	for device in devices {
		match device.probe(config).and_then(|()| device.open(config)) {
			Ok(decoder) => return Ok(decoder),
			Err(e) => reasons.push(format!("{}: {e}", device.backend())),
		}
	}
	if reasons.is_empty() {
		reasons.push("no hardware decoding device available".into());
	}
	Err(Message::Unsupported(format!(
		"no hardware decoder for {} {}x{} ({})",
		config.codec.id(),
		config.width,
		config.height,
		reasons.join("; ")
	)))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_codecs;
