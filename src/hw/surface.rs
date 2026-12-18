//! Decoded pictures that live in GPU memory.

use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::core::{HdrMetadata, Keyframe, Time, VideoFrame};
use crate::message::{Message, Result};

/// A platform object pointer (`CVPixelBufferRef`, `ID3D11Texture2D*`,
/// `AHardwareBuffer*`, `VADisplay`...), carried as an address.
///
/// `rmp` never dereferences it. It is *borrowed* from the [`GpuFrame`] it
/// came from: valid for as long as that frame (or a clone of it) is alive.
/// Retain it with the platform's own call (`CFRetain`, `AddRef`,
/// `AHardwareBuffer_acquire`) to keep it longer.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawHandle(NonZeroUsize);

impl RawHandle {
	pub fn new(addr: usize) -> Option<Self> {
		NonZeroUsize::new(addr).map(Self)
	}

	/// The address. Cast it back with `addr as *mut T` on the platform side.
	pub fn addr(self) -> usize {
		self.0.get()
	}
}

impl fmt::Debug for RawHandle {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "{:#x}", self.0)
	}
}

/// Memory layout of a GPU surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceFormat {
	/// 8-bit 4:2:0: a Y plane and an interleaved CbCr plane.
	Nv12,
	/// 10-bit 4:2:0 in the high bits of 16-bit samples, NV12-like.
	P010,
	/// 8-bit 4:2:2 semi-planar.
	Nv16,
	/// 10-bit 4:2:2 semi-planar (`P210`).
	P210,
	/// 8-bit packed B, G, R, A.
	Bgra,
	/// A driver-private YUV layout (Android `AIMAGE_FORMAT_PRIVATE`). Sample
	/// it through the platform's external-image path (an
	/// `GL_TEXTURE_EXTERNAL_OES` or a `VkSamplerYcbcrConversion` with
	/// `VkExternalFormatANDROID`).
	Opaque,
}

impl SurfaceFormat {
	/// Bit depth of the stored samples.
	pub const fn depth(self) -> u8 {
		match self {
			SurfaceFormat::P010 | SurfaceFormat::P210 => 10,
			_ => 8,
		}
	}
}

/// Color description from the bitstream (H.273 code points), when the
/// backend reports it. `None` fields are unspecified.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColorInfo {
	pub primaries: Option<u8>,
	pub transfer: Option<u8>,
	pub matrix: Option<u8>,
	/// `true` for full-range ("JPEG") samples.
	pub full_range: Option<bool>,
}

/// One plane of a [`DmaBuf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmaBufPlane {
	/// Index into [`DmaBuf::fds`].
	pub object: usize,
	pub offset: u32,
	pub pitch: u32,
}

/// A Linux DMA-BUF export of a surface (`VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2`),
/// importable by Vulkan (`VK_EXT_image_drm_format_modifier`), EGL
/// (`EGL_EXT_image_dma_buf_import_modifiers`) and wgpu's Vulkan backend.
///
/// The file descriptors are owned: they close when this is dropped. The
/// importer dups them as needed.
#[cfg(unix)]
#[derive(Debug)]
pub struct DmaBuf {
	/// DRM FourCC of the whole surface (`NV12`, `P010`).
	pub fourcc: u32,
	pub width: u32,
	pub height: u32,
	pub fds: Vec<std::os::fd::OwnedFd>,
	/// DRM format modifier of each object (same order as `fds`).
	pub modifiers: Vec<u64>,
	pub planes: Vec<DmaBufPlane>,
}

/// Placeholder so the [`GpuTexture`] trait has the same shape everywhere.
#[cfg(not(unix))]
#[derive(Debug)]
pub struct DmaBuf {
	_private: (),
}

/// The platform handle of a GPU frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeSurface {
	/// VideoToolbox output: an IOSurface-backed `CVPixelBufferRef`,
	/// Metal-compatible. Wrap it with `CVMetalTextureCacheCreateTextureFromImage`
	/// (one texture per plane) or `CVOpenGLESTextureCache`.
	CvPixelBuffer { pixel_buffer: RawHandle, io_surface: Option<RawHandle> },
	/// A VA surface on `display` (a `VADisplay`). Export it with
	/// [`GpuTexture::dma_buf`], or use it directly with VA-GLX/VPP.
	VaSurface { display: RawHandle, surface: u32 },
	/// Slice `array_index` of a `D3D11_BIND_DECODER` texture array (an
	/// `ID3D11Texture2D*` on `device`, an `ID3D11Device*`). Create an
	/// `ID3D11ShaderResourceView` per plane (`DXGI_FORMAT_R8_UNORM` for Y,
	/// `R8G8_UNORM` for CbCr) on that slice, or copy it with
	/// `CopySubresourceRegion`.
	D3d11Texture { texture: RawHandle, array_index: u32, device: RawHandle },
	/// An `AHardwareBuffer*` from MediaCodec's output `AImageReader`.
	/// Import with `vkGetAndroidHardwareBufferPropertiesANDROID` or
	/// `eglGetNativeClientBufferANDROID`.
	AHardwareBuffer { buffer: RawHandle },
	/// Layer `layer` of a `VkImage` (`image`, a 64-bit handle) on `device`
	/// (a `VkDevice`), from Vulkan Video. The format is `format` (a
	/// `VkFormat`: `G8_B8R8_2PLANE_420_UNORM` or
	/// `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`) and the image is in
	/// `VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR`, owned by the queue families
	/// `rmp-hwaccel` created it for (concurrent sharing). Sample it with a
	/// `VkSamplerYcbcrConversion` on the same device, after the decode is
	/// complete (the frame is handed out only then).
	VkImage { image: u64, layer: u32, device: RawHandle, format: i32 },
	/// A [`HwBackend::Mock`](crate::hw::HwBackend::Mock) surface: an index.
	Mock { id: u32 },
}

/// The surface behind a [`GpuFrame`], implemented by each backend.
///
/// Dropping the last reference gives the surface back to its decoder's
/// pool (or releases it to the platform).
pub trait GpuTexture: Send + Sync + fmt::Debug {
	fn native(&self) -> NativeSurface;

	/// Copies the picture into system memory (FFmpeg's
	/// `av_hwframe_transfer_data`). Slow; for transcoding, screenshots and
	/// tests, not for display.
	fn download(&self) -> Result<VideoFrame> {
		Err(Message::Unsupported("this surface cannot be read back".into()))
	}

	/// Exports the surface as DMA-BUF file descriptors (VAAPI). `None` if
	/// the backend has no such export.
	fn dma_buf(&self) -> Option<Result<DmaBuf>> {
		None
	}
}

/// A decoded picture in GPU memory (FFmpeg's `AVFrame` with a hardware
/// `format`). Cloning shares the surface.
#[derive(Debug, Clone)]
pub struct GpuFrame {
	/// Visible size (the crop of the coded size).
	pub width: u32,
	pub height: u32,
	pub format: SurfaceFormat,
	pub pts: Option<Time>,
	pub keyframe: Keyframe,
	/// The bitstream was damaged and the backend concealed this picture.
	pub corrupt: bool,
	pub color: ColorInfo,
	/// HDR static metadata for this picture (see
	/// [`crate::core::frame::video::hdr`]). Backends that report it fill it
	/// in; [`crate::hw::ReadbackDecoder`] falls back to the stream's.
	pub hdr: HdrMetadata,
	texture: Arc<dyn GpuTexture>,
}

impl GpuFrame {
	pub fn new(
		texture: Arc<dyn GpuTexture>,
		width: u32,
		height: u32,
		format: SurfaceFormat,
		pts: Option<Time>,
		keyframe: Keyframe,
	) -> Self {
		Self {
			width,
			height,
			format,
			pts,
			keyframe,
			corrupt: false,
			color: ColorInfo::default(),
			hdr: HdrMetadata::default(),
			texture,
		}
	}

	/// The platform handle to bind as a texture.
	pub fn native(&self) -> NativeSurface {
		self.texture.native()
	}

	pub fn texture(&self) -> &Arc<dyn GpuTexture> {
		&self.texture
	}

	/// See [`GpuTexture::download`]. The frame's `pts` and key-frame flag
	/// are carried over.
	pub fn download(&self) -> Result<VideoFrame> {
		let mut frame = self.texture.download()?;
		frame.pts = self.pts;
		frame.keyframe = self.keyframe;
		frame.corrupt |= self.corrupt;
		frame.hdr = self.hdr.or(frame.hdr);
		Ok(frame)
	}

	/// See [`GpuTexture::dma_buf`].
	pub fn dma_buf(&self) -> Option<Result<DmaBuf>> {
		self.texture.dma_buf()
	}
}
