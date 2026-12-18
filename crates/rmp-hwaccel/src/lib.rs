//! Hardware video decoding backends for RMP.
//!
//! This crate is the FFI half of [`rmp::hw`]: every `unsafe` block and C
//! type that hardware decoding needs lives here, so `rmp` itself stays
//! free of platform bindings. Each backend implements [`rmp::hw::HwDevice`]
//! and produces [`rmp::hw::HwDecoder`]s whose frames stay in GPU memory.
//!
//! | Platform | Backend | Codecs | Frames |
//! | --- | --- | --- | --- |
//! | macOS, iOS | [`videotoolbox`] | H.264, HEVC (Main, Main 10), AV1 (M3 and later) | IOSurface-backed `CVPixelBuffer` (NV12 / P010), Metal textures via [`videotoolbox::MetalTextureCache`] |
//! | Linux, BSD | [`vaapi`] | H.264, HEVC (Main, Main 10), VP9 (profiles 0 and 2), AV1 (Main) | VA surface (NV12 / P010), DMA-BUF export, readback |
//! | Windows | [`d3d11va`] | H.264, HEVC (Main, Main 10), VP9 (profiles 0 and 2), AV1 (Main) | `ID3D11Texture2D` array slice (NV12 / P010) |
//! | Linux, BSD, Windows | [`vulkan`] | H.264, HEVC (Main, Main 10), AV1 (Main, no film grain) | `VkImage` array layer (NV12 / P010), readback |
//! | Android | [`mediacodec`] | H.264, HEVC, VP8, VP9, AV1 | `AHardwareBuffer` (driver-private YUV) |
//!
//! VideoToolbox and MediaCodec parse the bitstream themselves. VAAPI,
//! D3D11VA and Vulkan Video only accelerate reconstruction, so they sit
//! behind RMP's safe front ends ([`rmp::hw::h264`], [`rmp::hw::hevc`],
//! [`rmp::hw::vp9`], [`rmp::hw::av1`]), which do the parsing, reference
//! management and output ordering.
//!
//! ```no_run
//! # fn demo(stream: &rmp::core::Stream, packets: Vec<rmp::core::Packet>) -> rmp::Result<()> {
//! let mut decoder = rmp_hwaccel::open(stream)?; // or fall back to rmp's software decoder
//! for packet in &packets {
//!     for frame in decoder.decode(packet)? {
//!         let surface = frame.native(); // bind as a texture; no copy
//!         # let _ = surface;
//!     }
//! }
//! # Ok(()) }
//! ```

#[cfg(target_os = "windows")]
pub mod d3d11va;
#[cfg(any(target_os = "windows", test))]
mod dxva;
#[cfg(target_os = "android")]
pub mod mediacodec;
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub mod vaapi;
#[cfg(target_vendor = "apple")]
pub mod videotoolbox;
#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "windows"))]
pub mod vulkan;

use rmp::Result;
use rmp::core::Stream;
use rmp::hw::{HwDecoder, HwDevice, HwStreamConfig, open_first};

/// The hardware devices this platform has, best first, and why the others
/// could not be opened.
pub fn devices() -> (Vec<Box<dyn HwDevice>>, Vec<String>) {
	#[allow(unused_mut)]
	let mut devices: Vec<Box<dyn HwDevice>> = Vec::new();
	#[allow(unused_mut)]
	let mut errors = Vec::new();
	#[allow(unused_macros)]
	macro_rules! try_open {
		($open:expr) => {
			match $open {
				Ok(d) => devices.push(Box::new(d)),
				Err(e) => errors.push(e.to_string()),
			}
		};
	}
	#[cfg(target_vendor = "apple")]
	try_open!(videotoolbox::VideoToolboxDevice::open());
	#[cfg(any(target_os = "linux", target_os = "freebsd"))]
	try_open!(vaapi::VaapiDevice::open());
	#[cfg(target_os = "windows")]
	try_open!(d3d11va::D3d11vaDevice::open());
	#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "windows"))]
	try_open!(vulkan::VulkanDevice::open());
	#[cfg(target_os = "android")]
	try_open!(mediacodec::MediaCodecDevice::open());
	(devices, errors)
}

/// Opens a hardware decoder for `stream` on the first device that takes
/// it. On error ([`rmp::Message::Unsupported`], with every device's
/// reason) use the software decoder from [`rmp::core::Resolver`].
pub fn open(stream: &Stream) -> Result<Box<dyn HwDecoder>> {
	open_config(&HwStreamConfig::from_stream(stream)?)
}

/// Like [`open`], with a config the caller adjusted (more
/// `extra_surfaces`, say).
pub fn open_config(config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
	let (devices, errors) = devices();
	open_first(&devices, config).map_err(|e| match (e, errors.is_empty()) {
		(rmp::Message::Unsupported(msg), false) => {
			rmp::Message::Unsupported(format!("{msg}; unavailable: {}", errors.join("; ")))
		}
		(e, _) => e,
	})
}
