//! VAAPI (Linux, BSD): H.264 through [`rmp::hw::h264`]; HEVC, VP9 and AV1
//! through [`rmp::hw::hevc`], [`rmp::hw::vp9`] and [`rmp::hw::av1`]
//! (see `codecs.rs`).
//!
//! FFmpeg: `hwcontext_vaapi.c`, `vaapi_decode.c`, `vaapi_h264.c`,
//! `vaapi_hevc.c`, `vaapi_vp9.c`, `vaapi_av1.c`.
//! Surfaces are NV12 (P010 for High 10). [`GpuFrame::native`] is the VA
//! surface; [`GpuFrame::dma_buf`] exports it as DMA-BUF for Vulkan, EGL or
//! wgpu, and [`GpuFrame::download`] reads it back.

mod codecs;
mod ffi;

use std::ffi::{CStr, c_int, c_void};
use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use codecs::{VaAccel, av1_profiles, vp9_profiles};
use ffi::*;
use rmp::codecs::h264::params::Sps;
use rmp::core::{FrameBuffer, Keyframe, Pixel, PixelFormat, PlaneRef, VideoFrame};
use rmp::hw::h264::{H264Accel, H264AccelDecoder, H264Picture, config_sps, probe_sps};
use rmp::hw::{
	DmaBuf, DmaBufPlane, GpuTexture, HwBackend, HwCodec, HwDecoder, HwDevice, HwStreamConfig,
	NativeSurface, RawHandle, Slot, SurfaceFormat,
};
use rmp::{Message, Result};

fn unsupported(msg: impl Into<String>) -> Message {
	Message::Unsupported(msg.into())
}

/// An initialized `VADisplay` on a DRM render node.
struct Display {
	api: VaApi,
	dpy: VADisplay,
	/// Serializes calls: libva displays may be used from several threads,
	/// but contexts and buffers are not thread-safe.
	lock: Mutex<()>,
	version: (c_int, c_int),
	vendor: String,
	path: PathBuf,
	_drm: File,
}

// SAFETY: `dpy` is only used through `api` while `lock` is held (see
// `Display::call`), which makes the display usable from any thread, as
// FFmpeg's `AVVAAPIDeviceContext` is.
unsafe impl Send for Display {}
unsafe impl Sync for Display {}

impl Drop for Display {
	fn drop(&mut self) {
		// SAFETY: the display was initialized in `open` and nothing else
		// references it (every user holds an `Arc<Display>`).
		unsafe { (self.api.vaTerminate)(self.dpy) };
	}
}

impl Display {
	fn open(path: &Path) -> std::result::Result<Self, String> {
		let api = VaApi::load()?;
		let drm = OpenOptions::new()
			.read(true)
			.write(true)
			.open(path)
			.map_err(|e| format!("{}: {e}", path.display()))?;
		// SAFETY: a valid open DRM fd; the returned display borrows it and
		// `drm` outlives the display (field order of `Display` + Drop).
		let dpy = unsafe { (api.vaGetDisplayDRM)(drm.as_raw_fd()) };
		if dpy.is_null() {
			return Err(format!("{}: vaGetDisplayDRM failed", path.display()));
		}
		let (mut major, mut minor) = (0, 0);
		// SAFETY: `dpy` is a fresh display; out-pointers are valid.
		let status = unsafe { (api.vaInitialize)(dpy, &mut major, &mut minor) };
		if status != VA_STATUS_SUCCESS {
			let msg = error_str(&api, status);
			// SAFETY: as above; terminating a display whose init failed is
			// what libva's own tools do.
			unsafe { (api.vaTerminate)(dpy) };
			return Err(format!("{}: vaInitialize: {msg}", path.display()));
		}
		// SAFETY: initialized display; libva returns a static string.
		let vendor = unsafe {
			let s = (api.vaQueryVendorString)(dpy);
			if s.is_null() { String::new() } else { CStr::from_ptr(s).to_string_lossy().into_owned() }
		};
		Ok(Self {
			api,
			dpy,
			lock: Mutex::new(()),
			version: (major, minor),
			vendor,
			path: path.to_owned(),
			_drm: drm,
		})
	}

	/// Runs `f` with the display lock held and turns its status into a
	/// `Result`.
	fn call(&self, what: &'static str, f: impl FnOnce(&VaApi, VADisplay) -> VAStatus) -> Result<()> {
		let _guard = self.lock.lock().map_err(|_| Message::Codec("vaapi display lock poisoned"))?;
		let status = f(&self.api, self.dpy);
		if status == VA_STATUS_SUCCESS {
			Ok(())
		} else {
			Err(Message::Unsupported(format!("vaapi {what}: {}", error_str(&self.api, status))))
		}
	}

	fn profiles(&self) -> Vec<VAProfile> {
		let mut out = Vec::new();
		let _ = self.call("vaQueryConfigProfiles", |api, dpy| {
			// SAFETY: the buffer holds vaMaxNumProfiles entries, as libva
			// requires; `n` receives how many were written.
			unsafe {
				let max = (api.vaMaxNumProfiles)(dpy).max(0) as usize;
				out = vec![0; max];
				let mut n = 0;
				let s = (api.vaQueryConfigProfiles)(dpy, out.as_mut_ptr(), &mut n);
				out.truncate((n.max(0) as usize).min(max));
				s
			}
		});
		out
	}

	fn has_vld(&self, profile: VAProfile) -> bool {
		let mut eps = Vec::new();
		let ok = self.call("vaQueryConfigEntrypoints", |api, dpy| {
			// SAFETY: as in `profiles`.
			unsafe {
				let max = (api.vaMaxNumEntrypoints)(dpy).max(0) as usize;
				eps = vec![0; max];
				let mut n = 0;
				let s = (api.vaQueryConfigEntrypoints)(dpy, profile, eps.as_mut_ptr(), &mut n);
				eps.truncate((n.max(0) as usize).min(max));
				s
			}
		});
		ok.is_ok() && eps.contains(&VAEntrypointVLD)
	}

	fn attributes(&self, profile: VAProfile, types: &[c_int]) -> Vec<u32> {
		let mut attribs: Vec<VAConfigAttrib> =
			types.iter().map(|&t| VAConfigAttrib { type_: t, value: 0 }).collect();
		let ok = self.call("vaGetConfigAttributes", |api, dpy| {
			// SAFETY: `attribs` has `len` initialized entries.
			unsafe {
				(api.vaGetConfigAttributes)(
					dpy,
					profile,
					VAEntrypointVLD,
					attribs.as_mut_ptr(),
					attribs.len() as c_int,
				)
			}
		});
		if ok.is_err() {
			return vec![VA_ATTRIB_NOT_SUPPORTED; types.len()];
		}
		attribs.iter().map(|a| a.value).collect()
	}
}

fn error_str(api: &VaApi, status: VAStatus) -> String {
	// SAFETY: vaErrorStr returns a static string for any status.
	unsafe {
		let s = (api.vaErrorStr)(status);
		if s.is_null() {
			format!("status {status}")
		} else {
			CStr::from_ptr(s).to_string_lossy().into_owned()
		}
	}
}

/// The VA profiles that can decode an H.264 SPS, best first (FFmpeg's
/// `vaapi_profile_map`, with its Constrained Baseline → Main fallback).
fn h264_profiles(
	profile_idc: u8,
	constraint_flags: u8,
	bit_depth: u32,
	chroma_format_idc: u32,
) -> &'static [VAProfile] {
	if chroma_format_idc != 1 {
		return &[];
	}
	match (profile_idc, bit_depth) {
		(66, 8) if constraint_flags & 0x40 != 0 => {
			&[VAProfileH264ConstrainedBaseline, VAProfileH264Main, VAProfileH264High]
		}
		// Plain Baseline: FMO/ASO streams are already refused by the parser.
		(66, 8) => &[VAProfileH264ConstrainedBaseline, VAProfileH264Main, VAProfileH264High],
		(77, 8) => &[VAProfileH264Main, VAProfileH264High],
		(100, 8) => &[VAProfileH264High],
		(110, 8) => &[VAProfileH264High],
		(110, 10) => &[VAProfileH264High10],
		_ => &[],
	}
}

/// A VAAPI device: one DRM render node.
#[derive(Clone)]
pub struct VaapiDevice {
	display: Arc<Display>,
}

impl VaapiDevice {
	/// The first render node (`/dev/dri/renderD128` ...) with a working
	/// VA driver.
	pub fn open() -> Result<Self> {
		let mut errors = Vec::new();
		for n in 128..136 {
			let path = PathBuf::from(format!("/dev/dri/renderD{n}"));
			if !path.exists() {
				continue;
			}
			match Display::open(&path) {
				Ok(display) => return Ok(Self { display: Arc::new(display) }),
				Err(e) => errors.push(e),
			}
		}
		if errors.is_empty() {
			errors.push("no /dev/dri/renderD* node".into());
		}
		Err(unsupported(format!("vaapi: {}", errors.join("; "))))
	}

	/// A specific render node.
	pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
		Display::open(path.as_ref()).map(|d| Self { display: Arc::new(d) }).map_err(unsupported)
	}

	fn pick_profile(&self, sps: &Sps) -> Result<VAProfile> {
		let wanted =
			h264_profiles(sps.profile_idc, sps.constraint_flags, sps.bit_depth, sps.chroma_format_idc);
		if wanted.is_empty() {
			return Err(unsupported(format!(
				"h264 profile_idc {} at {} bits, chroma_format_idc {} has no VA profile",
				sps.profile_idc, sps.bit_depth, sps.chroma_format_idc
			)));
		}
		self.check_profile(
			wanted,
			&format!("h264 profile_idc {}", sps.profile_idc),
			sps.bit_depth,
			sps.mb_width * 16,
			sps.mb_height * 16,
		)
	}

	/// The first of `wanted` that the driver decodes (VLD) with
	/// `bit_depth` 4:2:0 surfaces of `w` x `h`.
	fn check_profile(
		&self,
		wanted: &[VAProfile],
		what: &str,
		bit_depth: u32,
		w: u32,
		h: u32,
	) -> Result<VAProfile> {
		let available = self.display.profiles();
		let profile = wanted
			.iter()
			.copied()
			.find(|p| available.contains(p) && self.display.has_vld(*p))
			.ok_or_else(|| unsupported(format!("the VA driver cannot decode {what}")))?;
		let [rt, max_w, max_h] = self.display.attributes(
			profile,
			&[VAConfigAttribRTFormat, VAConfigAttribMaxPictureWidth, VAConfigAttribMaxPictureHeight],
		)[..] else {
			unreachable!()
		};
		let need_rt = rt_format(bit_depth);
		if rt != VA_ATTRIB_NOT_SUPPORTED && rt & need_rt == 0 {
			return Err(unsupported(format!("the VA driver has no {bit_depth}-bit 4:2:0 surfaces")));
		}
		if (max_w != VA_ATTRIB_NOT_SUPPORTED && w > max_w)
			|| (max_h != VA_ATTRIB_NOT_SUPPORTED && h > max_h)
		{
			return Err(unsupported(format!("{w}x{h} is larger than the VA driver's {max_w}x{max_h}")));
		}
		Ok(profile)
	}
}

fn rt_format(bit_depth: u32) -> u32 {
	if bit_depth > 8 { VA_RT_FORMAT_YUV420_10 } else { VA_RT_FORMAT_YUV420 }
}

impl HwDevice for VaapiDevice {
	fn backend(&self) -> HwBackend {
		HwBackend::Vaapi
	}

	fn description(&self) -> String {
		let d = &self.display;
		format!("VAAPI {}.{} / {} ({})", d.version.0, d.version.1, d.vendor, d.path.display())
	}

	fn probe(&self, config: &HwStreamConfig) -> Result<()> {
		// Without out-of-band parameter sets (MPEG-TS) the sequence is
		// checked when it arrives.
		match config.codec {
			HwCodec::H264 => match config_sps(config) {
				Some(sps) => {
					probe_sps(&sps)?;
					self.pick_profile(&sps).map(|_| ())
				}
				None => Ok(()),
			},
			HwCodec::Hevc => {
				rmp::hw::hevc::probe_config(config, |seq| self.sequence_profile(seq).map(|_| ()))
			}
			HwCodec::Vp9 => {
				rmp::hw::vp9::probe_config(config)?;
				let profile = if config.bit_depth > 8 { 2 } else { 0 };
				self
					.check_profile(vp9_profiles(profile), "vp9", u32::from(config.bit_depth.max(8)), 0, 0)
					.map(|_| ())
			}
			HwCodec::Av1 => {
				rmp::hw::av1::probe_config(config)?;
				self
					.check_profile(av1_profiles(0), "av1", u32::from(config.bit_depth.max(8)), 0, 0)
					.map(|_| ())
			}
			HwCodec::Vp8 => Err(unsupported("the vaapi backend does not decode vp8")),
		}
	}

	fn open(&self, config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
		Ok(match config.codec {
			HwCodec::H264 => {
				let accel = VaH264 { device: self.clone(), session: None };
				Box::new(H264AccelDecoder::new(accel, config)?)
			}
			HwCodec::Hevc => {
				Box::new(rmp::hw::hevc::HevcAccelDecoder::new(VaAccel::new(self.clone()), config)?)
			}
			HwCodec::Vp9 => {
				Box::new(rmp::hw::vp9::Vp9AccelDecoder::new(VaAccel::new(self.clone()), config)?)
			}
			HwCodec::Av1 => {
				Box::new(rmp::hw::av1::Av1AccelDecoder::new(VaAccel::new(self.clone()), config)?)
			}
			HwCodec::Vp8 => return Err(unsupported("the vaapi backend does not decode vp8")),
		})
	}
}

/// The surfaces of one configuration. Destroyed when the decoder has moved
/// on *and* the last frame using one of them is gone.
struct Surfaces {
	display: Arc<Display>,
	ids: Vec<VASurfaceID>,
	format: SurfaceFormat,
	/// Visible area inside the coded surfaces: x, y, width, height.
	crop: [u32; 4],
}

impl Drop for Surfaces {
	fn drop(&mut self) {
		let ids = &mut self.ids;
		let _ = self.display.call("vaDestroySurfaces", |api, dpy| {
			// SAFETY: these surfaces were created on this display and no
			// context or frame uses them any more (this is the last owner).
			unsafe { (api.vaDestroySurfaces)(dpy, ids.as_mut_ptr(), ids.len() as c_int) }
		});
	}
}

/// A decoding context with its config and surfaces.
struct Session {
	display: Arc<Display>,
	surfaces: Arc<Surfaces>,
	config: VAConfigID,
	context: VAContextID,
}

impl Session {
	/// Creates `count` 4:2:0 surfaces of `w` x `h` and a VLD context for
	/// `profile` on them.
	fn create(
		display: &Arc<Display>,
		profile: VAProfile,
		bit_depth: u32,
		(w, h): (u32, u32),
		count: usize,
		crop: [u32; 4],
	) -> Result<Self> {
		let d = display;
		let rt = rt_format(bit_depth);
		let mut config = VA_INVALID_ID;
		let mut attrib = [VAConfigAttrib { type_: VAConfigAttribRTFormat, value: rt }];
		d.call("vaCreateConfig", |api, dpy| {
			// SAFETY: one initialized attribute; `config` receives the id.
			unsafe {
				(api.vaCreateConfig)(dpy, profile, VAEntrypointVLD, attrib.as_mut_ptr(), 1, &mut config)
			}
		})?;
		let destroy_config = || {
			// SAFETY: the config was just created and nothing uses it.
			let _ = d.call("vaDestroyConfig", |api, dpy| unsafe { (api.vaDestroyConfig)(dpy, config) });
		};
		let mut ids = vec![VA_INVALID_SURFACE; count];
		if let Err(e) = d.call("vaCreateSurfaces", |api, dpy| {
			// SAFETY: `ids` has room for `count` ids; no attributes.
			unsafe {
				(api.vaCreateSurfaces)(
					dpy,
					rt,
					w,
					h,
					ids.as_mut_ptr(),
					ids.len() as u32,
					std::ptr::null_mut(),
					0,
				)
			}
		}) {
			destroy_config();
			return Err(e);
		}
		let format = if bit_depth > 8 { SurfaceFormat::P010 } else { SurfaceFormat::Nv12 };
		let surfaces = Arc::new(Surfaces { display: d.clone(), ids, format, crop });
		let mut context = VA_INVALID_ID;
		let mut targets = surfaces.ids.clone();
		if let Err(e) = d.call("vaCreateContext", |api, dpy| {
			// SAFETY: render targets are the surfaces just created, which
			// outlive the context (`Session` holds them).
			unsafe {
				(api.vaCreateContext)(
					dpy,
					config,
					w as c_int,
					h as c_int,
					VA_PROGRESSIVE,
					targets.as_mut_ptr(),
					targets.len() as c_int,
					&mut context,
				)
			}
		}) {
			destroy_config();
			return Err(e);
		}
		Ok(Self { display: d.clone(), surfaces, config, context })
	}

	fn surface(&self, slot: &Slot) -> VASurfaceID {
		self.surfaces.ids[slot.index() as usize]
	}

	/// Starts collecting the buffers of one picture.
	fn picture(&self) -> Render<'_> {
		Render { display: &self.display, context: self.context, buffers: Vec::with_capacity(8) }
	}

	/// Waits for `slot` and wraps it for the application.
	fn export(&self, slot: &Slot, crop: [u32; 4]) -> Result<Arc<dyn GpuTexture>> {
		let surface = self.surface(slot);
		// Output happens after reordering, so this rarely waits.
		self.display.call("vaSyncSurface", |api, dpy| {
			// SAFETY: a surface of this display.
			unsafe { (api.vaSyncSurface)(dpy, surface) }
		})?;
		Ok(Arc::new(VaTexture { surfaces: self.surfaces.clone(), surface, crop, _slot: slot.clone() }))
	}
}

impl Drop for Session {
	fn drop(&mut self) {
		let (context, config) = (self.context, self.config);
		let _ = self.display.call("vaDestroyContext", |api, dpy| {
			// SAFETY: context and config were created by `create`; buffers
			// made on the context are destroyed by each `Render`.
			unsafe {
				(api.vaDestroyContext)(dpy, context);
				(api.vaDestroyConfig)(dpy, config)
			}
		});
		// `self.surfaces` drops with the last frame still holding it.
	}
}

/// The parameter and data buffers of one picture. They are destroyed when
/// this drops, after [`Render::submit`] or on an error before it.
struct Render<'a> {
	display: &'a Display,
	context: VAContextID,
	buffers: Vec<VABufferID>,
}

impl Render<'_> {
	/// One buffer of `kind` holding `data`: an array of parameter
	/// structures, or (for [`VASliceDataBufferType`]) a blob of bytes.
	fn add<T: Copy>(&mut self, kind: VABufferType, data: &[T]) -> Result<()> {
		let mut id = VA_INVALID_ID;
		let (elem, count) = if kind == VASliceDataBufferType {
			(std::mem::size_of_val(data) as u32, 1)
		} else {
			(std::mem::size_of::<T>() as u32, data.len() as u32)
		};
		let context = self.context;
		self.display.call("vaCreateBuffer", |api, dpy| {
			// SAFETY: libva copies `elem * count` bytes from `data`, which
			// is exactly the slice; it does not keep the pointer.
			unsafe {
				(api.vaCreateBuffer)(dpy, context, kind, elem, count, data.as_ptr() as *mut c_void, &mut id)
			}
		})?;
		self.buffers.push(id);
		Ok(())
	}

	fn add_one<T: Copy>(&mut self, kind: VABufferType, value: &T) -> Result<()> {
		self.add(kind, std::slice::from_ref(value))
	}

	/// Decodes the picture into `target`.
	fn submit(mut self, target: VASurfaceID) -> Result<()> {
		let (d, context) = (self.display, self.context);
		d.call("vaBeginPicture", |api, dpy| {
			// SAFETY: context and target surface belong to this session.
			unsafe { (api.vaBeginPicture)(dpy, context, target) }
		})?;
		let buffers = &mut self.buffers;
		let rendered = d.call("vaRenderPicture", |api, dpy| {
			// SAFETY: every id in `buffers` was created on `context`.
			unsafe { (api.vaRenderPicture)(dpy, context, buffers.as_mut_ptr(), buffers.len() as c_int) }
		});
		// SAFETY: closes the picture opened above, even on error.
		let ended = d.call("vaEndPicture", |api, dpy| unsafe { (api.vaEndPicture)(dpy, context) });
		rendered.and(ended)
	}
}

impl Drop for Render<'_> {
	fn drop(&mut self) {
		for &id in &self.buffers {
			// SAFETY: created by `add`; the driver is done with them after
			// vaEndPicture (FFmpeg destroys them at the same point), and
			// unused ones were never submitted.
			let _ =
				self.display.call("vaDestroyBuffer", |api, dpy| unsafe { (api.vaDestroyBuffer)(dpy, id) });
		}
	}
}

/// The [`H264Accel`] for VAAPI.
struct VaH264 {
	device: VaapiDevice,
	session: Option<Session>,
}

fn va_pic(
	slot: Option<&Slot>,
	surfaces: &Surfaces,
	frame_idx: u32,
	long_term: bool,
	poc: [i32; 2],
) -> VAPictureH264 {
	let Some(slot) = slot else { return VAPictureH264::INVALID };
	VAPictureH264 {
		picture_id: surfaces.ids[slot.index() as usize],
		frame_idx,
		flags: if long_term {
			VA_PICTURE_H264_LONG_TERM_REFERENCE
		} else {
			VA_PICTURE_H264_SHORT_TERM_REFERENCE
		},
		TopFieldOrderCnt: poc[0],
		BottomFieldOrderCnt: poc[1],
		va_reserved: [0; 4],
	}
}

impl H264Accel for VaH264 {
	fn backend(&self) -> HwBackend {
		HwBackend::Vaapi
	}

	fn probe(&self, sps: &Sps) -> Result<()> {
		self.device.pick_profile(sps).map(|_| ())
	}

	fn configure(&mut self, sps: &Sps, surfaces: usize) -> Result<()> {
		self.session = None;
		let profile = self.device.pick_profile(sps)?;
		let crop = [sps.crop[0], sps.crop[2], sps.width(), sps.height()];
		let size = (sps.mb_width * 16, sps.mb_height * 16);
		self.session =
			Some(Session::create(&self.device.display, profile, sps.bit_depth, size, surfaces, crop)?);
		Ok(())
	}

	fn decode(&mut self, pic: &H264Picture<'_>) -> Result<()> {
		let session = self.session.as_ref().ok_or(Message::Codec("vaapi decode before configure"))?;
		let surfaces = &session.surfaces;
		let (sps, pps) = (pic.sps, pic.pps);
		let mut params = VAPictureParameterBufferH264 {
			CurrPic: va_pic(Some(pic.target), surfaces, pic.frame_num, pic.long_term, pic.field_poc),
			ReferenceFrames: [VAPictureH264::INVALID; 16],
			picture_width_in_mbs_minus1: (sps.mb_width - 1) as u16,
			picture_height_in_mbs_minus1: (sps.mb_height - 1) as u16,
			bit_depth_luma_minus8: (sps.bit_depth - 8) as u8,
			bit_depth_chroma_minus8: (sps.bit_depth - 8) as u8,
			num_ref_frames: sps.max_num_ref_frames as u8,
			seq_fields: seq_fields(
				sps.chroma_format_idc,
				false,
				sps.gaps_in_frame_num_allowed,
				sps.frame_mbs_only,
				sps.mbaff,
				sps.direct_8x8_inference,
				sps.level_idc >= 31,
				sps.log2_max_frame_num - 4,
				sps.poc_type,
				sps.log2_max_poc_lsb.saturating_sub(4),
				sps.delta_pic_order_always_zero,
			),
			num_slice_groups_minus1: 0,
			slice_group_map_type: 0,
			slice_group_change_rate_minus1: 0,
			pic_init_qp_minus26: (pps.init_qp - 26) as i8,
			pic_init_qs_minus26: (pps.init_qs - 26) as i8,
			chroma_qp_index_offset: pps.chroma_qp_offset[0] as i8,
			second_chroma_qp_index_offset: pps.chroma_qp_offset[1] as i8,
			pic_fields: pic_fields(
				pps.cabac,
				pps.weighted_pred,
				pps.weighted_bipred_idc,
				pps.transform_8x8_mode,
				false,
				pps.constrained_intra_pred,
				pps.bottom_field_pic_order_present,
				pps.deblocking_control_present,
				pps.redundant_pic_cnt_present,
				pic.reference,
			),
			frame_num: pic.frame_num as u16,
			va_reserved: [0; 8],
		};
		for (dst, r) in
			params.ReferenceFrames.iter_mut().zip(pic.refs.iter().filter(|r| r.slot.is_some()))
		{
			*dst = va_pic(r.slot.as_ref(), surfaces, r.frame_idx, r.long_term, r.field_poc);
		}
		let (l4, l8) = pic.scaling_lists_zigzag();
		let iq = VAIQMatrixBufferH264 { ScalingList4x4: l4, ScalingList8x8: l8, va_reserved: [0; 4] };

		let mut render = session.picture();
		render.add_one(VAPictureParameterBufferType, &params)?;
		render.add_one(VAIQMatrixBufferType, &iq)?;
		{
			for s in pic.slices {
				let h = s.header;
				let mut sp = VASliceParameterBufferH264::zeroed();
				sp.slice_data_size = s.nal.len() as u32;
				sp.slice_data_offset = 0;
				sp.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
				sp.slice_data_bit_offset = s.data_bit_offset as u16;
				sp.first_mb_in_slice = h.first_mb as u16;
				sp.slice_type = match h.slice_type {
					rmp::codecs::h264::slice::SliceType::P => 0,
					rmp::codecs::h264::slice::SliceType::B => 1,
					rmp::codecs::h264::slice::SliceType::I => 2,
				};
				sp.direct_spatial_mv_pred_flag = u8::from(h.direct_spatial);
				sp.num_ref_idx_l0_active_minus1 = h.num_ref_idx[0].saturating_sub(1) as u8;
				sp.num_ref_idx_l1_active_minus1 = h.num_ref_idx[1].saturating_sub(1) as u8;
				sp.cabac_init_idc = h.cabac_init_idc as u8;
				sp.slice_qp_delta = (h.qp - pps.init_qp) as i8;
				sp.disable_deblocking_filter_idc = h.disable_deblocking as u8;
				sp.slice_alpha_c0_offset_div2 = (h.alpha_offset / 2) as i8;
				sp.slice_beta_offset_div2 = (h.beta_offset / 2) as i8;
				for (list, dst) in [&mut sp.RefPicList0, &mut sp.RefPicList1].into_iter().enumerate() {
					*dst = [VAPictureH264::INVALID; 32];
					for (d, r) in dst.iter_mut().zip(&s.ref_lists[list]) {
						if let Some(r) = r.map(|i| &pic.refs[i]) {
							*d = va_pic(r.slot.as_ref(), surfaces, r.frame_idx, r.long_term, r.field_poc);
						}
					}
				}
				if let Some(w) = &h.weights {
					sp.luma_log2_weight_denom = w.luma_log2_denom as u8;
					sp.chroma_log2_weight_denom = w.chroma_log2_denom as u8;
					for (list, ws) in w.weights.iter().enumerate() {
						let any = u8::from(ws.iter().any(|w| w.explicit));
						for (i, wt) in ws.iter().take(32).enumerate() {
							let (luma_w, luma_o, chroma_w, chroma_o) = if list == 0 {
								(
									&mut sp.luma_weight_l0,
									&mut sp.luma_offset_l0,
									&mut sp.chroma_weight_l0,
									&mut sp.chroma_offset_l0,
								)
							} else {
								(
									&mut sp.luma_weight_l1,
									&mut sp.luma_offset_l1,
									&mut sp.chroma_weight_l1,
									&mut sp.chroma_offset_l1,
								)
							};
							luma_w[i] = wt.luma.0 as i16;
							luma_o[i] = wt.luma.1 as i16;
							for c in 0..2 {
								chroma_w[i][c] = wt.chroma[c].0 as i16;
								chroma_o[i][c] = wt.chroma[c].1 as i16;
							}
						}
						if list == 0 {
							sp.luma_weight_l0_flag = any;
							sp.chroma_weight_l0_flag = any;
						} else {
							sp.luma_weight_l1_flag = any;
							sp.chroma_weight_l1_flag = any;
						}
					}
				}
				render.add_one(VASliceParameterBufferType, &sp)?;
				render.add(VASliceDataBufferType, s.nal)?;
			}
		}
		render.submit(session.surface(pic.target))
	}

	fn export(&mut self, slot: &Slot) -> Result<Arc<dyn GpuTexture>> {
		let session = self.session.as_ref().ok_or(Message::Codec("vaapi export before configure"))?;
		session.export(slot, session.surfaces.crop)
	}

	fn surface_format(&self) -> SurfaceFormat {
		self.session.as_ref().map_or(SurfaceFormat::Nv12, |s| s.surfaces.format)
	}
}

/// A decoded VA surface. Holds its slot (so the decoder doesn't reuse it)
/// and its surface set (so it isn't destroyed).
struct VaTexture {
	surfaces: Arc<Surfaces>,
	surface: VASurfaceID,
	/// The picture's visible area (VP9 and AV1 frames can be smaller
	/// than the surfaces).
	crop: [u32; 4],
	_slot: Slot,
}

impl std::fmt::Debug for VaTexture {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("VaTexture").field("surface", &self.surface).finish()
	}
}

impl GpuTexture for VaTexture {
	fn native(&self) -> NativeSurface {
		let display = RawHandle::new(self.surfaces.display.dpy as usize).expect("non-null VADisplay");
		NativeSurface::VaSurface { display, surface: self.surface }
	}

	fn dma_buf(&self) -> Option<Result<DmaBuf>> {
		let d = &self.surfaces.display;
		let mut desc = VADRMPRIMESurfaceDescriptor::default();
		let surface = self.surface;
		let r = d.call("vaExportSurfaceHandle", |api, dpy| {
			// SAFETY: `desc` is the DRM_PRIME_2 descriptor libva fills.
			unsafe {
				(api.vaExportSurfaceHandle)(
					dpy,
					surface,
					VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
					VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS,
					&mut desc as *mut _ as *mut c_void,
				)
			}
		});
		Some(r.and_then(|()| {
			let n = (desc.num_objects as usize).min(4);
			// SAFETY: libva transferred ownership of these fds to us.
			let fds: Vec<OwnedFd> =
				desc.objects[..n].iter().map(|o| unsafe { OwnedFd::from_raw_fd(o.fd) }).collect();
			let modifiers = desc.objects[..n].iter().map(|o| o.drm_format_modifier).collect();
			let layer = &desc.layers[0];
			let planes: Vec<DmaBufPlane> = (0..(layer.num_planes as usize).min(4))
				.map(|p| DmaBufPlane {
					object: layer.object_index[p] as usize,
					offset: layer.offset[p],
					pitch: layer.pitch[p],
				})
				.collect();
			if desc.num_layers != 1 || planes_out_of_range(&planes, n) {
				return Err(Message::Codec("vaapi exported an unexpected DMA-BUF layout"));
			}
			Ok(DmaBuf {
				fourcc: layer.drm_format,
				width: desc.width,
				height: desc.height,
				fds,
				modifiers,
				planes,
			})
		}))
	}

	fn download(&self) -> Result<VideoFrame> {
		let d = &self.surfaces.display;
		let mut image = VAImage::default();
		let surface = self.surface;
		d.call("vaDeriveImage", |api, dpy| {
			// SAFETY: `image` receives the derived image description.
			unsafe { (api.vaDeriveImage)(dpy, surface, &mut image) }
		})?;
		let mut ptr: *mut c_void = std::ptr::null_mut();
		let mapped = d.call("vaMapBuffer", |api, dpy| {
			// SAFETY: maps the image's buffer; `ptr` receives the address.
			unsafe { (api.vaMapBuffer)(dpy, image.buf, &mut ptr) }
		});
		let result = mapped.and_then(|()| {
			if ptr.is_null() {
				return Err(Message::Codec("vaMapBuffer returned null"));
			}
			// SAFETY: the mapping is `data_size` bytes and stays valid until
			// vaUnmapBuffer below; we only read it.
			let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, image.data_size as usize) };
			copy_image(bytes, &image, self.crop)
		});
		let buf = image.buf;
		let id = image.image_id;
		// SAFETY: unmapping/destroying what was mapped/derived above.
		let _ = d.call("vaUnmapBuffer", |api, dpy| unsafe { (api.vaUnmapBuffer)(dpy, buf) });
		let _ = d.call("vaDestroyImage", |api, dpy| unsafe { (api.vaDestroyImage)(dpy, id) });
		result
	}
}

fn planes_out_of_range(planes: &[DmaBufPlane], objects: usize) -> bool {
	planes.is_empty() || planes.iter().any(|p| p.object >= objects)
}

/// Copies the visible part of a mapped NV12 / P010 image into a frame
/// (NV12, or 10-bit planar 4:2:0 for P010, since RMP has no P010 layout).
fn copy_image(bytes: &[u8], image: &VAImage, crop: [u32; 4]) -> Result<VideoFrame> {
	let [x, y, w, h] = crop.map(|v| v as usize);
	let plane = |i: usize| -> Result<(&[u8], usize)> {
		let off = image.offsets[i] as usize;
		let pitch = image.pitches[i] as usize;
		bytes.get(off..).map(|b| (b, pitch)).ok_or(Message::Codec("vaapi image plane out of range"))
	};
	let rows = |src: &[u8],
	            pitch: usize,
	            x_bytes: usize,
	            row_bytes: usize,
	            y0: usize,
	            n: usize,
	            out: &mut Vec<u8>|
	 -> Result<()> {
		for r in y0..y0 + n {
			let at = r * pitch + x_bytes;
			out.extend_from_slice(
				src.get(at..at + row_bytes).ok_or(Message::Codec("vaapi image too small"))?,
			);
		}
		Ok(())
	};
	let (luma, lp) = plane(0)?;
	let (chroma, cp) = plane(1)?;
	let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
	match image.format.fourcc {
		VA_FOURCC_NV12 => {
			let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
			rows(luma, lp, x, w, y, h, &mut out)?;
			rows(chroma, cp, x & !1, 2 * cw, y / 2, ch, &mut out)?;
			let pixel = Pixel::new(PixelFormat::NV12, 8).expect("nv12");
			Ok(VideoFrame::from_packed(out, w as u32, h as u32, pixel, Keyframe::Key, None))
		}
		VA_FOURCC_P010 => {
			let mut y_plane = Vec::with_capacity(2 * w * h);
			let mut uv = Vec::with_capacity(4 * cw * ch);
			rows(luma, lp, 2 * x, 2 * w, y, h, &mut y_plane)?;
			rows(chroma, cp, 2 * (x & !1), 4 * cw, y / 2, ch, &mut uv)?;
			let shift = |b: &[u8]| (u16::from_le_bytes([b[0], b[1]]) >> 6).to_le_bytes();
			let y_plane: Vec<u8> = y_plane.chunks_exact(2).flat_map(shift).collect();
			let (mut u, mut v) = (Vec::with_capacity(2 * cw * ch), Vec::with_capacity(2 * cw * ch));
			for pair in uv.chunks_exact(4) {
				u.extend(shift(&pair[..2]));
				v.extend(shift(&pair[2..]));
			}
			let pixel = Pixel::new(PixelFormat::YUV420, 10).expect("yuv420p10");
			let planes = [
				PlaneRef::new(FrameBuffer::from_vec(y_plane), 0, 2 * w, 2 * w, h),
				PlaneRef::new(FrameBuffer::from_vec(u), 0, 2 * cw, 2 * cw, ch),
				PlaneRef::new(FrameBuffer::from_vec(v), 0, 2 * cw, 2 * cw, ch),
			];
			let planes: Option<Vec<PlaneRef>> = planes.into_iter().collect();
			let planes = planes.ok_or(Message::Codec("vaapi plane sizes"))?;
			Ok(VideoFrame::from_planes(planes, w as u32, h as u32, pixel, Keyframe::Key, None))
		}
		_ => Err(unsupported("vaapi readback: unexpected image fourcc")),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn bitfields_pack_like_va_h() {
		// chroma 1, frame_mbs_only, direct_8x8, MinLumaBiPred, log2_max_frame_num_minus4 = 5,
		// poc type 2.
		let v = seq_fields(1, false, false, true, false, true, true, 5, 2, 0, false);
		assert_eq!(v, 1 | 1 << 4 | 1 << 6 | 1 << 7 | 5 << 8 | 2 << 12);
		let p = pic_fields(true, false, 2, true, false, false, true, true, false, true);
		assert_eq!(p, 1 | 2 << 2 | 1 << 4 | 1 << 7 | 1 << 8 | 1 << 10);
	}

	#[test]
	fn profile_map_follows_ffmpeg() {
		assert_eq!(h264_profiles(66, 0x40, 8, 1)[0], VAProfileH264ConstrainedBaseline);
		assert_eq!(h264_profiles(100, 0, 8, 1), &[VAProfileH264High]);
		assert_eq!(h264_profiles(110, 0, 10, 1), &[VAProfileH264High10]);
		assert!(h264_profiles(122, 0, 8, 2).is_empty());
	}

	#[test]
	fn nv12_readback_crops() {
		// 4x4 coded, 2x2 visible at (2, 2).
		let mut image = VAImage::default();
		image.format.fourcc = VA_FOURCC_NV12;
		image.pitches = [4, 4, 0];
		image.offsets = [0, 16, 0];
		let mut bytes: Vec<u8> = (0..16).collect();
		bytes.extend([100, 101, 102, 103, 104, 105, 106, 107]);
		let f = copy_image(&bytes, &image, [2, 2, 2, 2]).unwrap();
		assert_eq!(&f.data()[..], &[10, 11, 14, 15, 106, 107]);
	}

	/// Opens the real device when there is one (skipped otherwise: CI
	/// machines have no GPU).
	#[test]
	fn open_reports_why_it_cannot() {
		match VaapiDevice::open() {
			Ok(dev) => eprintln!("{}", dev.description()),
			Err(Message::Unsupported(why)) => eprintln!("no vaapi: {why}"),
			Err(e) => panic!("{e}"),
		}
	}
}
