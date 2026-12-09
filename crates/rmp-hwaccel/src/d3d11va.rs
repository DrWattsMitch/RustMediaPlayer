//! Direct3D 11 Video (Windows): H.264 through [`rmp::hw::h264`].
//!
//! FFmpeg: `hwcontext_d3d11va.c`, `dxva2.c`, `dxva2_h264.c`. Pictures are
//! decoded into one `D3D11_BIND_DECODER` NV12 texture array; a frame is a
//! slice of it ([`NativeSurface::D3d11Texture`]). The array is also
//! created with `D3D11_BIND_SHADER_RESOURCE` when the driver allows it, so
//! a renderer on the same device can sample planes directly.
//!
//! Uses the DXVA "short" slice format (`ConfigBitstreamRaw == 2`): the
//! driver parses slice headers itself, the host only sends picture
//! parameters, the scaling matrices and Annex B slice data.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use rmp::codecs::h264::params::Sps;
use rmp::core::{Keyframe, Pixel, PixelFormat, VideoFrame};
use rmp::hw::h264::{H264Accel, H264AccelDecoder, H264Picture, config_sps, probe_sps};
use rmp::hw::{
	GpuTexture, HwBackend, HwCodec, HwDecoder, HwDevice, HwStreamConfig, NativeSurface, RawHandle,
	Slot, SurfaceFormat,
};
use rmp::{Message, Result};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_HARDWARE;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};
use windows::core::{GUID, Interface};

fn unsupported(msg: impl Into<String>) -> Message {
	Message::Unsupported(msg.into())
}

fn win(what: &str) -> impl Fn(windows::core::Error) -> Message + '_ {
	move |e| Message::Unsupported(format!("d3d11va {what}: {e}"))
}

/// `E_PENDING`: the decoder is still busy with an earlier frame.
const E_PENDING: windows::core::HRESULT = windows::core::HRESULT(0x8000_000Au32 as i32);

/// `DXVA_NoEncrypt`.
const DXVA_NO_ENCRYPT: GUID = GUID::from_u128(0x1b81bed0_a0c7_11d3_b984_00c04f2e73c5);

/// `dxva.h` structures (packed to 1 byte, as in the header).
#[allow(non_snake_case)]
mod dxva {
	#[repr(C, packed)]
	#[derive(Clone, Copy)]
	pub struct PicParamsH264 {
		pub wFrameWidthInMbsMinus1: u16,
		pub wFrameHeightInMbsMinus1: u16,
		/// `DXVA_PicEntry_H264`: Index7Bits | AssociatedFlag << 7.
		pub CurrPic: u8,
		pub num_ref_frames: u8,
		pub wBitFields: u16,
		pub bit_depth_luma_minus8: u8,
		pub bit_depth_chroma_minus8: u8,
		pub Reserved16Bits: u16,
		pub StatusReportFeedbackNumber: u32,
		pub RefFrameList: [u8; 16],
		pub CurrFieldOrderCnt: [i32; 2],
		pub FieldOrderCntList: [[i32; 2]; 16],
		pub pic_init_qs_minus26: i8,
		pub chroma_qp_index_offset: i8,
		pub second_chroma_qp_index_offset: i8,
		pub ContinuationFlag: u8,
		pub pic_init_qp_minus26: i8,
		pub num_ref_idx_l0_active_minus1: u8,
		pub num_ref_idx_l1_active_minus1: u8,
		pub Reserved8BitsA: u8,
		pub FrameNumList: [u16; 16],
		pub UsedForReferenceFlags: u32,
		pub NonExistingFrameFlags: u16,
		pub frame_num: u16,
		pub log2_max_frame_num_minus4: u8,
		pub pic_order_cnt_type: u8,
		pub log2_max_pic_order_cnt_lsb_minus4: u8,
		pub delta_pic_order_always_zero_flag: u8,
		pub direct_8x8_inference_flag: u8,
		pub entropy_coding_mode_flag: u8,
		pub pic_order_present_flag: u8,
		pub num_slice_groups_minus1: u8,
		pub slice_group_map_type: u8,
		pub deblocking_filter_control_present_flag: u8,
		pub redundant_pic_cnt_present_flag: u8,
		pub Reserved8BitsB: u8,
		pub slice_group_change_rate_minus1: u16,
		pub SliceGroupMap: [u8; 810],
	}

	#[repr(C, packed)]
	#[derive(Clone, Copy)]
	pub struct QmatrixH264 {
		pub bScalingLists4x4: [[u8; 16]; 6],
		pub bScalingLists8x8: [[u8; 64]; 2],
	}

	#[repr(C, packed)]
	#[derive(Clone, Copy)]
	pub struct SliceH264Short {
		pub BSNALunitDataLocation: u32,
		pub SliceBytesInBuffer: u32,
		pub wBadSliceChopping: u16,
	}

	// Sizes and offsets from mingw-w64's dxva.h (checked with
	// `tools/check_dxva_layout.sh`).
	const _: () = {
		use std::mem::offset_of;
		assert!(offset_of!(PicParamsH264, wBitFields) == 6);
		assert!(offset_of!(PicParamsH264, StatusReportFeedbackNumber) == 12);
		assert!(offset_of!(PicParamsH264, RefFrameList) == 16);
		assert!(offset_of!(PicParamsH264, CurrFieldOrderCnt) == 32);
		assert!(offset_of!(PicParamsH264, FieldOrderCntList) == 40);
		assert!(offset_of!(PicParamsH264, pic_init_qs_minus26) == 168);
		assert!(offset_of!(PicParamsH264, ContinuationFlag) == 171);
		assert!(offset_of!(PicParamsH264, num_ref_idx_l1_active_minus1) == 174);
		assert!(offset_of!(PicParamsH264, FrameNumList) == 176);
		assert!(offset_of!(PicParamsH264, UsedForReferenceFlags) == 208);
		assert!(offset_of!(PicParamsH264, NonExistingFrameFlags) == 212);
		assert!(offset_of!(PicParamsH264, frame_num) == 214);
		assert!(offset_of!(PicParamsH264, log2_max_frame_num_minus4) == 216);
		assert!(offset_of!(PicParamsH264, redundant_pic_cnt_present_flag) == 226);
		assert!(offset_of!(PicParamsH264, slice_group_change_rate_minus1) == 228);
		assert!(offset_of!(PicParamsH264, SliceGroupMap) == 230);
		assert!(offset_of!(SliceH264Short, SliceBytesInBuffer) == 4);
		assert!(offset_of!(SliceH264Short, wBadSliceChopping) == 8);
	};
	const _: () = assert!(std::mem::size_of::<PicParamsH264>() == 1040);
	const _: () = assert!(std::mem::size_of::<QmatrixH264>() == 224);
	const _: () = assert!(std::mem::size_of::<SliceH264Short>() == 10);
}

/// The D3D11 device and its video interfaces.
struct Device {
	device: ID3D11Device,
	context: ID3D11DeviceContext,
	video: ID3D11VideoDevice,
	video_context: ID3D11VideoContext,
	/// Serializes use of the immediate context between the decoder and
	/// readbacks (D3D11 multithread protection is also on).
	lock: Mutex<()>,
}

// SAFETY: the device is free-threaded; the immediate context is protected
// by `ID3D11Multithread::SetMultithreadProtected(true)` and by `lock`.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

/// A D3D11VA device (the default hardware adapter, or one the
/// application already renders with).
#[derive(Clone)]
pub struct D3d11vaDevice {
	device: Arc<Device>,
}

impl D3d11vaDevice {
	/// A new device on the default adapter.
	pub fn open() -> Result<Self> {
		let mut device = None;
		let mut context = None;
		// SAFETY: standard device creation; out-pointers are valid.
		unsafe {
			D3D11CreateDevice(
				None,
				D3D_DRIVER_TYPE_HARDWARE,
				HMODULE::default(),
				D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
				None,
				D3D11_SDK_VERSION,
				Some(&mut device),
				None,
				Some(&mut context),
			)
		}
		.map_err(win("D3D11CreateDevice"))?;
		let (device, context) = (
			device.ok_or_else(|| unsupported("no device"))?,
			context.ok_or_else(|| unsupported("no context"))?,
		);
		Self::from_device(device, context)
	}

	/// Decodes on an existing device (the renderer's), so frames can be
	/// sampled without crossing devices. The device must have been created
	/// with `D3D11_CREATE_DEVICE_VIDEO_SUPPORT`.
	pub fn from_device(device: ID3D11Device, context: ID3D11DeviceContext) -> Result<Self> {
		let video: ID3D11VideoDevice = device.cast().map_err(win("ID3D11VideoDevice"))?;
		let video_context: ID3D11VideoContext = context.cast().map_err(win("ID3D11VideoContext"))?;
		if let Ok(mt) = context.cast::<ID3D11Multithread>() {
			// SAFETY: a plain flag on the context.
			let _ = unsafe { mt.SetMultithreadProtected(true) };
		}
		Ok(Self {
			device: Arc::new(Device { device, context, video, video_context, lock: Mutex::new(()) }),
		})
	}

	fn has_h264(&self) -> bool {
		let video = &self.device.video;
		// SAFETY: plain queries.
		unsafe {
			let n = video.GetVideoDecoderProfileCount();
			(0..n).any(|i| {
				video.GetVideoDecoderProfile(i).is_ok_and(|g| g == D3D11_DECODER_PROFILE_H264_VLD_NOFGT)
			}) && video
				.CheckVideoDecoderFormat(&D3D11_DECODER_PROFILE_H264_VLD_NOFGT, DXGI_FORMAT_NV12)
				.is_ok_and(|b| b.as_bool())
		}
	}

	fn check_sps(&self, sps: &Sps) -> Result<()> {
		probe_sps(sps)?;
		if sps.bit_depth != 8 || sps.chroma_format_idc != 1 || !matches!(sps.profile_idc, 66 | 77 | 100)
		{
			return Err(unsupported(format!(
				"d3d11va decodes 8-bit 4:2:0 Baseline/Main/High (not profile_idc {} at {} bits)",
				sps.profile_idc, sps.bit_depth
			)));
		}
		if !self.has_h264() {
			return Err(unsupported("the GPU has no H.264 (VLD, no FGT) decoder"));
		}
		self.short_config(sps.mb_width * 16, sps.mb_height * 16).map(|_| ())
	}

	fn desc(width: u32, height: u32) -> D3D11_VIDEO_DECODER_DESC {
		D3D11_VIDEO_DECODER_DESC {
			Guid: D3D11_DECODER_PROFILE_H264_VLD_NOFGT,
			SampleWidth: width,
			SampleHeight: height,
			OutputFormat: DXGI_FORMAT_NV12,
		}
	}

	/// A configuration with the short slice format and no encryption.
	fn short_config(&self, width: u32, height: u32) -> Result<D3D11_VIDEO_DECODER_CONFIG> {
		let video = &self.device.video;
		let desc = Self::desc(width, height);
		// SAFETY: `desc` is valid for the calls; `cfg` is an out-parameter.
		unsafe {
			let n = video.GetVideoDecoderConfigCount(&desc).map_err(win("GetVideoDecoderConfigCount"))?;
			for i in 0..n {
				let mut cfg = D3D11_VIDEO_DECODER_CONFIG::default();
				if video.GetVideoDecoderConfig(&desc, i, &mut cfg).is_ok()
					&& cfg.ConfigBitstreamRaw == 2
					&& cfg.guidConfigBitstreamEncryption == DXVA_NO_ENCRYPT
				{
					return Ok(cfg);
				}
			}
		}
		Err(unsupported(format!("no short-slice H.264 decoder configuration for {width}x{height}")))
	}
}

impl HwDevice for D3d11vaDevice {
	fn backend(&self) -> HwBackend {
		HwBackend::D3d11va
	}

	fn description(&self) -> String {
		"D3D11VA".into()
	}

	fn probe(&self, config: &HwStreamConfig) -> Result<()> {
		if config.codec != HwCodec::H264 {
			return Err(unsupported(format!(
				"the d3d11va backend decodes h264 only (not {})",
				config.codec.id()
			)));
		}
		match config_sps(config) {
			Some(sps) => self.check_sps(&sps),
			None if self.has_h264() => Ok(()),
			None => Err(unsupported("the GPU has no H.264 decoder")),
		}
	}

	fn open(&self, config: &HwStreamConfig) -> Result<Box<dyn HwDecoder>> {
		let accel = D3dH264 { device: self.clone(), session: None, feedback: 0 };
		Ok(Box::new(H264AccelDecoder::new(accel, config)?))
	}
}

/// The texture array and its decoder output views.
struct Surfaces {
	device: Arc<Device>,
	texture: ID3D11Texture2D,
	views: Vec<ID3D11VideoDecoderOutputView>,
	/// Visible area: x, y, width, height.
	crop: [u32; 4],
}

// SAFETY: D3D11 resources and views are free-threaded objects.
unsafe impl Send for Surfaces {}
unsafe impl Sync for Surfaces {}

struct Session {
	decoder: ID3D11VideoDecoder,
	surfaces: Arc<Surfaces>,
}

// SAFETY: as for `Device`.
unsafe impl Send for Session {}

struct D3dH264 {
	device: D3d11vaDevice,
	session: Option<Session>,
	feedback: u32,
}

impl D3dH264 {
	fn dev(&self) -> &Arc<Device> {
		&self.device.device
	}
}

/// Copies `data` into a decoder buffer of `kind` and returns its size.
///
/// # Safety
/// Must be called between `DecoderBeginFrame` and `DecoderEndFrame` on
/// `decoder`.
unsafe fn fill_buffer(
	ctx: &ID3D11VideoContext,
	decoder: &ID3D11VideoDecoder,
	kind: D3D11_VIDEO_DECODER_BUFFER_TYPE,
	data: &[u8],
) -> Result<u32> {
	let mut size = 0u32;
	let mut ptr: *mut c_void = std::ptr::null_mut();
	// SAFETY: (caller) inside a frame; out-parameters are valid.
	unsafe { ctx.GetDecoderBuffer(decoder, kind, &mut size, &mut ptr) }
		.map_err(win("GetDecoderBuffer"))?;
	let fits = !ptr.is_null() && data.len() <= size as usize;
	if fits {
		// SAFETY: the driver's buffer holds `size` >= `data.len()` bytes.
		unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len()) };
	}
	// SAFETY: releases the buffer obtained above.
	unsafe { ctx.ReleaseDecoderBuffer(decoder, kind) }.map_err(win("ReleaseDecoderBuffer"))?;
	if !fits {
		return Err(Message::Codec("d3d11va: decoder buffer too small"));
	}
	Ok(data.len() as u32)
}

fn bytes_of<T: Copy>(v: &T) -> &[u8] {
	// SAFETY: `T` is a packed plain-old-data DXVA structure; every byte is
	// initialized (built from zeroed memory).
	unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

impl H264Accel for D3dH264 {
	fn backend(&self) -> HwBackend {
		HwBackend::D3d11va
	}

	fn probe(&self, sps: &Sps) -> Result<()> {
		self.device.check_sps(sps)
	}

	fn configure(&mut self, sps: &Sps, surfaces: usize) -> Result<()> {
		self.session = None;
		let (w, h) = (sps.mb_width * 16, sps.mb_height * 16);
		let cfg = self.device.short_config(w, h)?;
		let dev = self.dev().clone();
		let mut desc = D3D11_TEXTURE2D_DESC {
			Width: w,
			Height: h,
			MipLevels: 1,
			ArraySize: surfaces as u32,
			Format: DXGI_FORMAT_NV12,
			SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			Usage: D3D11_USAGE_DEFAULT,
			BindFlags: (D3D11_BIND_DECODER.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
			CPUAccessFlags: 0,
			MiscFlags: 0,
		};
		let mut texture = None;
		// SAFETY: valid descriptor; some drivers refuse shader-resource
		// decoder arrays, so retry with decoder binding only.
		let made = unsafe { dev.device.CreateTexture2D(&desc, None, Some(&mut texture)) };
		if made.is_err() {
			desc.BindFlags = D3D11_BIND_DECODER.0 as u32;
			// SAFETY: as above.
			unsafe { dev.device.CreateTexture2D(&desc, None, Some(&mut texture)) }
				.map_err(win("CreateTexture2D"))?;
		}
		let texture = texture.ok_or_else(|| unsupported("no texture"))?;
		let mut views = Vec::with_capacity(surfaces);
		for i in 0..surfaces as u32 {
			let view_desc = D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC {
				DecodeProfile: D3D11_DECODER_PROFILE_H264_VLD_NOFGT,
				ViewDimension: D3D11_VDOV_DIMENSION_TEXTURE2D,
				Anonymous: D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC_0 {
					Texture2D: D3D11_TEX2D_VDOV { ArraySlice: i },
				},
			};
			let mut view = None;
			// SAFETY: slice `i` of the texture just created.
			unsafe { dev.video.CreateVideoDecoderOutputView(&texture, &view_desc, Some(&mut view)) }
				.map_err(win("CreateVideoDecoderOutputView"))?;
			views.push(view.ok_or_else(|| unsupported("no output view"))?);
		}
		let decoder_desc = D3d11vaDevice::desc(w, h);
		// SAFETY: descriptor and config come from the device's own lists.
		let decoder = unsafe { dev.video.CreateVideoDecoder(&decoder_desc, &cfg) }
			.map_err(win("CreateVideoDecoder"))?;
		let crop = [sps.crop[0], sps.crop[2], sps.width(), sps.height()];
		self.session =
			Some(Session { decoder, surfaces: Arc::new(Surfaces { device: dev, texture, views, crop }) });
		Ok(())
	}

	fn decode(&mut self, pic: &H264Picture<'_>) -> Result<()> {
		self.feedback = self.feedback.wrapping_add(1).max(1);
		let session = self.session.as_ref().ok_or(Message::Codec("d3d11va decode before configure"))?;
		let (sps, pps) = (pic.sps, pic.pps);
		// SAFETY: plain-old-data; all-zero is valid.
		let mut pp: dxva::PicParamsH264 = unsafe { std::mem::zeroed() };
		pp.wFrameWidthInMbsMinus1 = (sps.mb_width - 1) as u16;
		pp.wFrameHeightInMbsMinus1 = (sps.mb_height - 1) as u16;
		pp.CurrPic = pic.target.index() as u8 & 0x7F;
		pp.num_ref_frames = sps.max_num_ref_frames as u8;
		let intra =
			pic.slices.iter().all(|s| s.header.slice_type == rmp::codecs::h264::slice::SliceType::I);
		// dxva2_h264.c: field_pic, MBAFF, residual colour transform,
		// sp_for_switch, chroma_format_idc, RefPic, constrained intra,
		// weighted pred, weighted bipred, MbsConsecutive, frame_mbs_only,
		// 8x8 transform, MinLumaBipredSize8x8, IntraPic.
		pp.wBitFields = ((sps.chroma_format_idc as u16 & 3) << 4)
			| (u16::from(pic.reference) << 6)
			| (u16::from(pps.constrained_intra_pred) << 7)
			| (u16::from(pps.weighted_pred) << 8)
			| ((pps.weighted_bipred_idc as u16 & 3) << 9)
			| (1 << 11)
			| (u16::from(sps.frame_mbs_only) << 12)
			| (u16::from(pps.transform_8x8_mode) << 13)
			| (u16::from(sps.level_idc >= 31) << 14)
			| (u16::from(intra) << 15);
		pp.bit_depth_luma_minus8 = (sps.bit_depth - 8) as u8;
		pp.bit_depth_chroma_minus8 = (sps.bit_depth - 8) as u8;
		pp.Reserved16Bits = 3; // as FFmpeg: the "short format" decoders want 3
		pp.StatusReportFeedbackNumber = self.feedback;
		let mut ref_frames = [0xFFu8; 16];
		let mut pocs = [[0i32; 2]; 16];
		let mut frame_nums = [0u16; 16];
		let mut used = 0u32;
		for (i, r) in pic.refs.iter().filter(|r| r.slot.is_some()).take(16).enumerate() {
			let slot = r.slot.as_ref().expect("filtered");
			ref_frames[i] = (slot.index() as u8 & 0x7F) | (u8::from(r.long_term) << 7);
			pocs[i] = r.field_poc;
			frame_nums[i] = r.frame_idx as u16;
			used |= 3 << (2 * i);
		}
		pp.RefFrameList = ref_frames;
		pp.FieldOrderCntList = pocs;
		pp.FrameNumList = frame_nums;
		pp.UsedForReferenceFlags = used;
		pp.CurrFieldOrderCnt = pic.field_poc;
		pp.pic_init_qs_minus26 = (pps.init_qs - 26) as i8;
		pp.chroma_qp_index_offset = pps.chroma_qp_offset[0] as i8;
		pp.second_chroma_qp_index_offset = pps.chroma_qp_offset[1] as i8;
		pp.ContinuationFlag = 1;
		pp.pic_init_qp_minus26 = (pps.init_qp - 26) as i8;
		pp.num_ref_idx_l0_active_minus1 = pps.num_ref_idx_default[0].saturating_sub(1) as u8;
		pp.num_ref_idx_l1_active_minus1 = pps.num_ref_idx_default[1].saturating_sub(1) as u8;
		pp.frame_num = pic.frame_num as u16;
		pp.log2_max_frame_num_minus4 = (sps.log2_max_frame_num - 4) as u8;
		pp.pic_order_cnt_type = sps.poc_type as u8;
		if sps.poc_type == 0 {
			pp.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
		}
		pp.delta_pic_order_always_zero_flag = u8::from(sps.delta_pic_order_always_zero);
		pp.direct_8x8_inference_flag = u8::from(sps.direct_8x8_inference);
		pp.entropy_coding_mode_flag = u8::from(pps.cabac);
		pp.pic_order_present_flag = u8::from(pps.bottom_field_pic_order_present);
		pp.deblocking_filter_control_present_flag = u8::from(pps.deblocking_control_present);
		pp.redundant_pic_cnt_present_flag = u8::from(pps.redundant_pic_cnt_present);

		let (l4, l8) = pic.scaling_lists_zigzag();
		let qm = dxva::QmatrixH264 { bScalingLists4x4: l4, bScalingLists8x8: l8 };

		// Annex B slices, padded to 128 bytes as FFmpeg does.
		let mut bitstream = Vec::new();
		let mut slices = Vec::with_capacity(pic.slices.len());
		for s in pic.slices {
			let at = bitstream.len() as u32;
			bitstream.extend_from_slice(&[0, 0, 1]);
			bitstream.extend_from_slice(s.nal);
			slices.push(dxva::SliceH264Short {
				BSNALunitDataLocation: at,
				SliceBytesInBuffer: bitstream.len() as u32 - at,
				wBadSliceChopping: 0,
			});
		}
		let padding = bitstream.len().next_multiple_of(128) - bitstream.len();
		bitstream.resize(bitstream.len() + padding, 0);
		if let Some(last) = slices.last_mut() {
			last.SliceBytesInBuffer += padding as u32;
		}
		let slice_bytes: Vec<u8> = slices.iter().flat_map(|s| bytes_of(s).to_vec()).collect();

		let dev = self.dev().clone();
		let _guard = dev.lock.lock().map_err(|_| Message::Codec("d3d11va lock poisoned"))?;
		let ctx = &dev.video_context;
		let decoder = &session.decoder;
		let view = &session.surfaces.views[pic.target.index() as usize];
		// The decoder may still be busy with a previous frame (E_PENDING).
		let mut tries = 0;
		loop {
			// SAFETY: decoder and view belong to this session.
			match unsafe { ctx.DecoderBeginFrame(decoder, view, 0, None) } {
				Ok(()) => break,
				Err(e) if e.code() == E_PENDING && tries < 50 => {
					tries += 1;
					std::thread::sleep(std::time::Duration::from_millis(2));
				}
				Err(e) => return Err(win("DecoderBeginFrame")(e)),
			}
		}
		let result = (|| {
			// SAFETY: inside the frame begun above.
			let sizes = unsafe {
				[
					fill_buffer(ctx, decoder, D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS, bytes_of(&pp))?,
					fill_buffer(
						ctx,
						decoder,
						D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX,
						bytes_of(&qm),
					)?,
					fill_buffer(ctx, decoder, D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL, &slice_bytes)?,
					fill_buffer(ctx, decoder, D3D11_VIDEO_DECODER_BUFFER_BITSTREAM, &bitstream)?,
				]
			};
			let kinds = [
				D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS,
				D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX,
				D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL,
				D3D11_VIDEO_DECODER_BUFFER_BITSTREAM,
			];
			let descs: Vec<D3D11_VIDEO_DECODER_BUFFER_DESC> = kinds
				.iter()
				.zip(sizes)
				.map(|(&kind, size)| {
					let mut d = D3D11_VIDEO_DECODER_BUFFER_DESC {
						BufferType: kind,
						DataSize: size,
						..Default::default()
					};
					if kind == D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL {
						d.NumMBsInBuffer = sps.mb_width * sps.mb_height;
					}
					if kind == D3D11_VIDEO_DECODER_BUFFER_BITSTREAM {
						d.NumMBsInBuffer = sps.mb_width * sps.mb_height;
					}
					d
				})
				.collect();
			// SAFETY: the four buffers filled above.
			unsafe { ctx.SubmitDecoderBuffers(decoder, &descs) }.map_err(win("SubmitDecoderBuffers"))
		})();
		// SAFETY: closes the frame begun above.
		let ended = unsafe { ctx.DecoderEndFrame(decoder) }.map_err(win("DecoderEndFrame"));
		result.and(ended)
	}

	fn export(&mut self, slot: &Slot) -> Result<Arc<dyn GpuTexture>> {
		let session = self.session.as_ref().ok_or(Message::Codec("d3d11va export before configure"))?;
		Ok(Arc::new(D3dTexture {
			surfaces: session.surfaces.clone(),
			index: slot.index(),
			_slot: slot.clone(),
		}))
	}

	fn surface_format(&self) -> SurfaceFormat {
		SurfaceFormat::Nv12
	}
}

/// One slice of the decoder's texture array.
struct D3dTexture {
	surfaces: Arc<Surfaces>,
	index: u32,
	_slot: Slot,
}

impl std::fmt::Debug for D3dTexture {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("D3dTexture").field("array_index", &self.index).finish()
	}
}

impl GpuTexture for D3dTexture {
	fn native(&self) -> NativeSurface {
		let texture =
			RawHandle::new(self.surfaces.texture.as_raw() as usize).expect("non-null texture");
		let device =
			RawHandle::new(self.surfaces.device.device.as_raw() as usize).expect("non-null device");
		NativeSurface::D3d11Texture { texture, array_index: self.index, device }
	}

	fn download(&self) -> Result<VideoFrame> {
		let dev = &self.surfaces.device;
		let mut desc = D3D11_TEXTURE2D_DESC::default();
		// SAFETY: fills `desc`.
		unsafe { self.surfaces.texture.GetDesc(&mut desc) };
		desc.ArraySize = 1;
		desc.Usage = D3D11_USAGE_STAGING;
		desc.BindFlags = 0;
		desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
		desc.MiscFlags = 0;
		let mut staging = None;
		// SAFETY: a CPU-readable copy target of the same format.
		unsafe { dev.device.CreateTexture2D(&desc, None, Some(&mut staging)) }
			.map_err(win("CreateTexture2D"))?;
		let staging = staging.ok_or_else(|| unsupported("no staging texture"))?;
		let _guard = dev.lock.lock().map_err(|_| Message::Codec("d3d11va lock poisoned"))?;
		let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
		// SAFETY: copies array slice `index` (one mip level: subresource =
		// slice) and maps the copy for reading; unmapped below.
		unsafe {
			dev.context.CopySubresourceRegion(
				&staging,
				0,
				0,
				0,
				0,
				&self.surfaces.texture,
				self.index,
				None,
			);
			dev.context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).map_err(win("Map"))?;
		}
		let [x, y, w, h] = self.surfaces.crop.map(|v| v as usize);
		let pitch = mapped.RowPitch as usize;
		let rows = desc.Height as usize;
		// SAFETY: a mapped NV12 staging texture is `pitch * rows * 3 / 2`
		// bytes (luma rows, then the interleaved chroma rows).
		let bytes =
			unsafe { std::slice::from_raw_parts(mapped.pData as *const u8, pitch * rows * 3 / 2) };
		let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
		let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
		for r in y..y + h {
			out.extend_from_slice(&bytes[r * pitch + x..r * pitch + x + w]);
		}
		let uv = &bytes[pitch * rows..];
		for r in y / 2..y / 2 + ch {
			let at = r * pitch + (x & !1);
			out.extend_from_slice(&uv[at..at + 2 * cw]);
		}
		// SAFETY: matches the Map above.
		unsafe { dev.context.Unmap(&staging, 0) };
		let pixel = Pixel::new(PixelFormat::NV12, 8).expect("nv12");
		Ok(VideoFrame::from_packed(out, w as u32, h as u32, pixel, Keyframe::Key, None))
	}
}
