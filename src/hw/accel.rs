//! What the slice-level front ends for HEVC, VP9 and AV1 need from a
//! platform API, apart from the per-codec picture description.
//!
//! [`super::h264::H264Accel`] predates this and keeps its own trait, which
//! takes the H.264 SPS. The newer front ends ([`super::hevc`],
//! [`super::vp9`], [`super::av1`]) describe the sequence with a
//! codec-neutral [`AccelSequence`], so a backend creates its decoder,
//! surfaces and readback path once for all three, and only fills the
//! codec's parameter buffers in `decode_*`.

use std::sync::Arc;

use super::slots::Slot;
use super::{ChromaFormat, GpuTexture, HwBackend, HwCodec, SurfaceFormat};
use crate::message::Result;

/// The coded sequence a decoder is created for. A change of any field
/// makes the front end call [`AccelSession::configure`] again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelSequence {
	pub codec: HwCodec,
	/// HEVC `general_profile_idc` (1 Main, 2 Main 10, 3 Main Still
	/// Picture), VP9 `profile` (0 to 3), AV1 `seq_profile` (0 Main, 1
	/// High, 2 Professional).
	pub profile: u32,
	pub bit_depth: u8,
	pub chroma: ChromaFormat,
	/// Size of the surfaces to allocate: the coded size (HEVC: the
	/// picture size in luma samples; VP9/AV1: the largest frame size the
	/// sequence allows, or the first frame's size).
	pub coded_width: u32,
	pub coded_height: u32,
	/// Visible area inside the surface: x, y, width, height.
	pub crop: [u32; 4],
	/// Surfaces to create, numbered `0..surfaces`.
	pub surfaces: usize,
}

impl AccelSequence {
	pub fn surface_format(&self) -> SurfaceFormat {
		if self.bit_depth > 8 { SurfaceFormat::P010 } else { SurfaceFormat::Nv12 }
	}
}

/// The codec-independent half of a slice-level backend: device checks,
/// decoder and surface creation, and handing decoded surfaces out.
///
/// Each codec's front end adds its `decode_*` call on top
/// ([`super::hevc::HevcAccel`], [`super::vp9::Vp9Accel`],
/// [`super::av1::Av1Accel`]).
pub trait AccelSession: Send {
	fn backend(&self) -> HwBackend;

	/// `Ok(())` if the device can decode `seq` (profile, depth, chroma,
	/// size), or [`crate::Message::Unsupported`] with the reason. The
	/// surface count is not checked.
	fn probe(&self, seq: &AccelSequence) -> Result<()>;

	/// (Re)creates the decoder and its surfaces. Frames from a previous
	/// configuration may still be alive and must keep their own surfaces.
	fn configure(&mut self, seq: &AccelSequence) -> Result<()>;

	/// Wraps a decoded surface for the application. The texture must hold
	/// `slot` (a clone) for as long as it lives. `crop` is the picture's
	/// visible area in the surface (x, y, width, height), which readback
	/// copies: VP9 and AV1 frames may be smaller than the surfaces.
	fn export(&mut self, slot: &Slot, crop: [u32; 4]) -> Result<Arc<dyn GpuTexture>>;

	/// The backend wants AV1 film grain applied into a surface of its own
	/// (VA's `current_display_picture`), separate from the reference
	/// surface. The front end then gives it a second surface per frame.
	fn separate_film_grain_output(&self) -> bool {
		false
	}

	/// Layout of the surfaces made by the last [`AccelSession::configure`].
	fn surface_format(&self) -> SurfaceFormat;
}
