//! Hand-written VA-API 1.x bindings (`va.h`, `va_drm.h`, `va_drmcommon.h`),
//! loaded with `dlopen` so a binary built with VAAPI support still starts
//! on machines without libva. Only what the H.264 decoder uses.
//!
//! The layouts are checked against the system headers by
//! `tests/va_layout.rs` when they are installed.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]

use std::ffi::{c_char, c_int, c_void};

use libloading::Library;

pub type VADisplay = *mut c_void;
pub type VAStatus = c_int;
pub type VAGenericID = u32;
pub type VAConfigID = VAGenericID;
pub type VAContextID = VAGenericID;
pub type VASurfaceID = VAGenericID;
pub type VABufferID = VAGenericID;
pub type VAImageID = VAGenericID;
pub type VAProfile = c_int;
pub type VAEntrypoint = c_int;
pub type VABufferType = c_int;

pub const VA_STATUS_SUCCESS: VAStatus = 0;
pub const VA_INVALID_ID: u32 = 0xffff_ffff;
pub const VA_INVALID_SURFACE: VASurfaceID = VA_INVALID_ID;

pub const VAProfileH264Main: VAProfile = 6;
pub const VAProfileH264High: VAProfile = 7;
pub const VAProfileH264ConstrainedBaseline: VAProfile = 13;
pub const VAProfileH264High10: VAProfile = 36;

pub const VAEntrypointVLD: VAEntrypoint = 1;

pub const VAConfigAttribRTFormat: c_int = 0;
pub const VAConfigAttribMaxPictureWidth: c_int = 18;
pub const VAConfigAttribMaxPictureHeight: c_int = 19;
pub const VA_ATTRIB_NOT_SUPPORTED: u32 = 0x8000_0000;

pub const VA_RT_FORMAT_YUV420: u32 = 0x0000_0001;
pub const VA_RT_FORMAT_YUV420_10: u32 = 0x0000_0100;

pub const VA_PROGRESSIVE: c_int = 0x1;

pub const VAPictureParameterBufferType: VABufferType = 0;
pub const VAIQMatrixBufferType: VABufferType = 1;
pub const VASliceParameterBufferType: VABufferType = 4;
pub const VASliceDataBufferType: VABufferType = 5;

pub const VA_SLICE_DATA_FLAG_ALL: u32 = 0;

pub const VA_PICTURE_H264_INVALID: u32 = 0x01;
pub const VA_PICTURE_H264_SHORT_TERM_REFERENCE: u32 = 0x08;
pub const VA_PICTURE_H264_LONG_TERM_REFERENCE: u32 = 0x10;

pub const VA_FOURCC_NV12: u32 = 0x3231_564E;
pub const VA_FOURCC_P010: u32 = 0x3031_3050;

pub const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2: u32 = 0x4000_0000;
pub const VA_EXPORT_SURFACE_READ_ONLY: u32 = 0x0001;
pub const VA_EXPORT_SURFACE_SEPARATE_LAYERS: u32 = 0x0004;
pub const VA_EXPORT_SURFACE_COMPOSED_LAYERS: u32 = 0x0008;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VAConfigAttrib {
	pub type_: c_int,
	pub value: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAPictureH264 {
	pub picture_id: VASurfaceID,
	pub frame_idx: u32,
	pub flags: u32,
	pub TopFieldOrderCnt: i32,
	pub BottomFieldOrderCnt: i32,
	pub va_reserved: [u32; 4],
}

impl VAPictureH264 {
	pub const INVALID: Self = Self {
		picture_id: VA_INVALID_SURFACE,
		frame_idx: 0,
		flags: VA_PICTURE_H264_INVALID,
		TopFieldOrderCnt: 0,
		BottomFieldOrderCnt: 0,
		va_reserved: [0; 4],
	};
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAPictureParameterBufferH264 {
	pub CurrPic: VAPictureH264,
	pub ReferenceFrames: [VAPictureH264; 16],
	pub picture_width_in_mbs_minus1: u16,
	pub picture_height_in_mbs_minus1: u16,
	pub bit_depth_luma_minus8: u8,
	pub bit_depth_chroma_minus8: u8,
	pub num_ref_frames: u8,
	/// `seq_fields` bitfield, packed by [`seq_fields`].
	pub seq_fields: u32,
	pub num_slice_groups_minus1: u8,
	pub slice_group_map_type: u8,
	pub slice_group_change_rate_minus1: u16,
	pub pic_init_qp_minus26: i8,
	pub pic_init_qs_minus26: i8,
	pub chroma_qp_index_offset: i8,
	pub second_chroma_qp_index_offset: i8,
	/// `pic_fields` bitfield, packed by [`pic_fields`].
	pub pic_fields: u32,
	pub frame_num: u16,
	pub va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAIQMatrixBufferH264 {
	pub ScalingList4x4: [[u8; 16]; 6],
	pub ScalingList8x8: [[u8; 64]; 2],
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VASliceParameterBufferH264 {
	pub slice_data_size: u32,
	pub slice_data_offset: u32,
	pub slice_data_flag: u32,
	pub slice_data_bit_offset: u16,
	pub first_mb_in_slice: u16,
	pub slice_type: u8,
	pub direct_spatial_mv_pred_flag: u8,
	pub num_ref_idx_l0_active_minus1: u8,
	pub num_ref_idx_l1_active_minus1: u8,
	pub cabac_init_idc: u8,
	pub slice_qp_delta: i8,
	pub disable_deblocking_filter_idc: u8,
	pub slice_alpha_c0_offset_div2: i8,
	pub slice_beta_offset_div2: i8,
	pub RefPicList0: [VAPictureH264; 32],
	pub RefPicList1: [VAPictureH264; 32],
	pub luma_log2_weight_denom: u8,
	pub chroma_log2_weight_denom: u8,
	pub luma_weight_l0_flag: u8,
	pub luma_weight_l0: [i16; 32],
	pub luma_offset_l0: [i16; 32],
	pub chroma_weight_l0_flag: u8,
	pub chroma_weight_l0: [[i16; 2]; 32],
	pub chroma_offset_l0: [[i16; 2]; 32],
	pub luma_weight_l1_flag: u8,
	pub luma_weight_l1: [i16; 32],
	pub luma_offset_l1: [i16; 32],
	pub chroma_weight_l1_flag: u8,
	pub chroma_weight_l1: [[i16; 2]; 32],
	pub chroma_offset_l1: [[i16; 2]; 32],
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VAImageFormat {
	pub fourcc: u32,
	pub byte_order: u32,
	pub bits_per_pixel: u32,
	pub depth: u32,
	pub red_mask: u32,
	pub green_mask: u32,
	pub blue_mask: u32,
	pub alpha_mask: u32,
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VAImage {
	pub image_id: VAImageID,
	pub format: VAImageFormat,
	pub buf: VABufferID,
	pub width: u16,
	pub height: u16,
	pub data_size: u32,
	pub num_planes: u32,
	pub pitches: [u32; 3],
	pub offsets: [u32; 3],
	pub num_palette_entries: i32,
	pub entry_bytes: i32,
	pub component_order: [i8; 4],
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VADRMPRIMEObject {
	pub fd: c_int,
	pub size: u32,
	pub drm_format_modifier: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VADRMPRIMELayer {
	pub drm_format: u32,
	pub num_planes: u32,
	pub object_index: [u32; 4],
	pub offset: [u32; 4],
	pub pitch: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VADRMPRIMESurfaceDescriptor {
	pub fourcc: u32,
	pub width: u32,
	pub height: u32,
	pub num_objects: u32,
	pub objects: [VADRMPRIMEObject; 4],
	pub num_layers: u32,
	pub layers: [VADRMPRIMELayer; 4],
}

/// Packs `VAPictureParameterBufferH264.seq_fields`.
#[allow(clippy::too_many_arguments)]
pub fn seq_fields(
	chroma_format_idc: u32,
	separate_colour_plane: bool,
	gaps_in_frame_num_allowed: bool,
	frame_mbs_only: bool,
	mb_adaptive_frame_field: bool,
	direct_8x8_inference: bool,
	min_luma_bipred_8x8: bool,
	log2_max_frame_num_minus4: u32,
	pic_order_cnt_type: u32,
	log2_max_poc_lsb_minus4: u32,
	delta_pic_order_always_zero: bool,
) -> u32 {
	(chroma_format_idc & 3)
		| u32::from(separate_colour_plane) << 2
		| u32::from(gaps_in_frame_num_allowed) << 3
		| u32::from(frame_mbs_only) << 4
		| u32::from(mb_adaptive_frame_field) << 5
		| u32::from(direct_8x8_inference) << 6
		| u32::from(min_luma_bipred_8x8) << 7
		| (log2_max_frame_num_minus4 & 0xF) << 8
		| (pic_order_cnt_type & 3) << 12
		| (log2_max_poc_lsb_minus4 & 0xF) << 14
		| u32::from(delta_pic_order_always_zero) << 18
}

/// Packs `VAPictureParameterBufferH264.pic_fields`.
#[allow(clippy::too_many_arguments)]
pub fn pic_fields(
	entropy_coding_mode: bool,
	weighted_pred: bool,
	weighted_bipred_idc: u32,
	transform_8x8_mode: bool,
	field_pic: bool,
	constrained_intra_pred: bool,
	pic_order_present: bool,
	deblocking_filter_control_present: bool,
	redundant_pic_cnt_present: bool,
	reference_pic: bool,
) -> u32 {
	u32::from(entropy_coding_mode)
		| u32::from(weighted_pred) << 1
		| (weighted_bipred_idc & 3) << 2
		| u32::from(transform_8x8_mode) << 4
		| u32::from(field_pic) << 5
		| u32::from(constrained_intra_pred) << 6
		| u32::from(pic_order_present) << 7
		| u32::from(deblocking_filter_control_present) << 8
		| u32::from(redundant_pic_cnt_present) << 9
		| u32::from(reference_pic) << 10
}

macro_rules! va_functions {
	($($name:ident: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
		/// libva entry points, resolved once.
		pub struct VaApi {
			$(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
			pub vaGetDisplayDRM: unsafe extern "C" fn(c_int) -> VADisplay,
			_va: Library,
			_va_drm: Library,
		}

		impl VaApi {
			/// Loads `libva.so.2` and `libva-drm.so.2`.
			pub fn load() -> Result<Self, String> {
				// SAFETY: these are the system's libva libraries; loading
				// them runs their (trusted) initializers. Each symbol is
				// given the signature `va.h` declares for it.
				unsafe {
					let va = Library::new("libva.so.2").map_err(|e| format!("libva.so.2: {e}"))?;
					let va_drm =
						Library::new("libva-drm.so.2").map_err(|e| format!("libva-drm.so.2: {e}"))?;
					Ok(Self {
						$($name: *va
							.get(concat!(stringify!($name), "\0").as_bytes())
							.map_err(|e| format!("libva: {}: {e}", stringify!($name)))?,)*
						vaGetDisplayDRM: *va_drm
							.get(b"vaGetDisplayDRM\0")
							.map_err(|e| format!("libva-drm: {e}"))?,
						_va: va,
						_va_drm: va_drm,
					})
				}
			}
		}
	};
}

va_functions! {
	vaInitialize: fn(VADisplay, *mut c_int, *mut c_int) -> VAStatus;
	vaTerminate: fn(VADisplay) -> VAStatus;
	vaErrorStr: fn(VAStatus) -> *const c_char;
	vaQueryVendorString: fn(VADisplay) -> *const c_char;
	vaMaxNumProfiles: fn(VADisplay) -> c_int;
	vaMaxNumEntrypoints: fn(VADisplay) -> c_int;
	vaQueryConfigProfiles: fn(VADisplay, *mut VAProfile, *mut c_int) -> VAStatus;
	vaQueryConfigEntrypoints: fn(VADisplay, VAProfile, *mut VAEntrypoint, *mut c_int) -> VAStatus;
	vaGetConfigAttributes: fn(VADisplay, VAProfile, VAEntrypoint, *mut VAConfigAttrib, c_int) -> VAStatus;
	vaCreateConfig: fn(VADisplay, VAProfile, VAEntrypoint, *mut VAConfigAttrib, c_int, *mut VAConfigID) -> VAStatus;
	vaDestroyConfig: fn(VADisplay, VAConfigID) -> VAStatus;
	vaCreateSurfaces: fn(VADisplay, u32, u32, u32, *mut VASurfaceID, u32, *mut c_void, u32) -> VAStatus;
	vaDestroySurfaces: fn(VADisplay, *mut VASurfaceID, c_int) -> VAStatus;
	vaCreateContext: fn(VADisplay, VAConfigID, c_int, c_int, c_int, *mut VASurfaceID, c_int, *mut VAContextID) -> VAStatus;
	vaDestroyContext: fn(VADisplay, VAContextID) -> VAStatus;
	vaCreateBuffer: fn(VADisplay, VAContextID, VABufferType, u32, u32, *mut c_void, *mut VABufferID) -> VAStatus;
	vaDestroyBuffer: fn(VADisplay, VABufferID) -> VAStatus;
	vaBeginPicture: fn(VADisplay, VAContextID, VASurfaceID) -> VAStatus;
	vaRenderPicture: fn(VADisplay, VAContextID, *mut VABufferID, c_int) -> VAStatus;
	vaEndPicture: fn(VADisplay, VAContextID) -> VAStatus;
	vaSyncSurface: fn(VADisplay, VASurfaceID) -> VAStatus;
	vaDeriveImage: fn(VADisplay, VASurfaceID, *mut VAImage) -> VAStatus;
	vaDestroyImage: fn(VADisplay, VAImageID) -> VAStatus;
	vaMapBuffer: fn(VADisplay, VABufferID, *mut *mut c_void) -> VAStatus;
	vaUnmapBuffer: fn(VADisplay, VABufferID) -> VAStatus;
	vaExportSurfaceHandle: fn(VADisplay, VASurfaceID, u32, u32, *mut c_void) -> VAStatus;
}

/// Compares these layouts with the installed `va.h` (skipped without the
/// headers or a C compiler).
#[cfg(test)]
mod layout {
	use std::mem::{offset_of, size_of};
	use std::process::Command;

	use super::*;

	macro_rules! checks {
		($($ty:ident { $($field:ident),* })*) => {{
			let mut c = String::from("#include <stdio.h>\n#include <stddef.h>\n#include <va/va.h>\n#include <va/va_drmcommon.h>\nint main(void){\n");
			let mut rust = Vec::new();
			$(
				c += &format!("printf(\"{0} %zu\\n\", sizeof({0}));\n", stringify!($ty));
				rust.push(format!("{} {}", stringify!($ty), size_of::<$ty>()));
				$(
					c += &format!("printf(\"{0}.{1} %zu\\n\", offsetof({0}, {1}));\n", stringify!($ty), stringify!($field));
					rust.push(format!("{}.{} {}", stringify!($ty), stringify!($field), offset_of!($ty, $field)));
				)*
			)*
			c += "return 0;}\n";
			(c, rust)
		}};
	}

	#[test]
	fn matches_va_h() {
		if !std::path::Path::new("/usr/include/va/va.h").exists() {
			eprintln!("va.h not installed; layout not checked");
			return;
		}
		let (c, rust) = checks! {
			VAPictureH264 { picture_id, frame_idx, flags, TopFieldOrderCnt, BottomFieldOrderCnt }
			VAPictureParameterBufferH264 {
				CurrPic, ReferenceFrames, picture_width_in_mbs_minus1, picture_height_in_mbs_minus1,
				bit_depth_luma_minus8, num_ref_frames, seq_fields, num_slice_groups_minus1,
				slice_group_change_rate_minus1, pic_init_qp_minus26, second_chroma_qp_index_offset,
				pic_fields, frame_num, va_reserved
			}
			VAIQMatrixBufferH264 { ScalingList4x4, ScalingList8x8, va_reserved }
			VASliceParameterBufferH264 {
				slice_data_size, slice_data_offset, slice_data_flag, slice_data_bit_offset, first_mb_in_slice,
				slice_type, num_ref_idx_l1_active_minus1, slice_beta_offset_div2, RefPicList0, RefPicList1,
				luma_log2_weight_denom, luma_weight_l0_flag, luma_weight_l0, luma_offset_l0,
				chroma_weight_l0_flag, chroma_weight_l0, chroma_offset_l0, luma_weight_l1_flag,
				luma_weight_l1, chroma_weight_l1_flag, chroma_offset_l1, va_reserved
			}
			VAConfigAttrib { value }
			VAImageFormat { fourcc, alpha_mask, va_reserved }
			VAImage { image_id, format, buf, width, height, data_size, num_planes, pitches, offsets, num_palette_entries, entry_bytes, component_order, va_reserved }
			VADRMPRIMESurfaceDescriptor { fourcc, num_objects, objects, num_layers, layers }
		};
		let dir = std::env::temp_dir().join(format!("rmp-va-layout-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		let src = dir.join("layout.c");
		let exe = dir.join("layout");
		std::fs::write(&src, c).unwrap();
		let Ok(status) = Command::new("cc").arg(&src).arg("-o").arg(&exe).status() else {
			eprintln!("no C compiler; layout not checked");
			return;
		};
		assert!(status.success(), "layout.c did not compile");
		let out = Command::new(&exe).output().unwrap();
		let c_lines: Vec<String> =
			String::from_utf8(out.stdout).unwrap().lines().map(str::to_owned).collect();
		assert_eq!(c_lines, rust);
		let _ = std::fs::remove_dir_all(dir);
		// Constants that are not in a struct.
		let defines = [
			("VAProfileH264Main", VAProfileH264Main as u32),
			("VAProfileH264High", VAProfileH264High as u32),
			("VAProfileH264ConstrainedBaseline", VAProfileH264ConstrainedBaseline as u32),
			("VAProfileH264High10", VAProfileH264High10 as u32),
			("VAEntrypointVLD", VAEntrypointVLD as u32),
			("VAConfigAttribMaxPictureWidth", VAConfigAttribMaxPictureWidth as u32),
			("VAConfigAttribMaxPictureHeight", VAConfigAttribMaxPictureHeight as u32),
			("VASliceParameterBufferType", VASliceParameterBufferType as u32),
			("VASliceDataBufferType", VASliceDataBufferType as u32),
			("VAIQMatrixBufferType", VAIQMatrixBufferType as u32),
			("VA_PICTURE_H264_LONG_TERM_REFERENCE", VA_PICTURE_H264_LONG_TERM_REFERENCE),
			("VA_PICTURE_H264_SHORT_TERM_REFERENCE", VA_PICTURE_H264_SHORT_TERM_REFERENCE),
			("VA_FOURCC_P010", VA_FOURCC_P010),
			("VA_ATTRIB_NOT_SUPPORTED", VA_ATTRIB_NOT_SUPPORTED),
		];
		let dir = std::env::temp_dir().join(format!("rmp-va-consts-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		let mut c = String::from("#include <stdio.h>\n#include <va/va.h>\nint main(void){\n");
		for (name, _) in defines {
			c += &format!("printf(\"%u\\n\", (unsigned){name});\n");
		}
		c += "return 0;}\n";
		std::fs::write(dir.join("c.c"), c).unwrap();
		assert!(
			Command::new("cc")
				.arg(dir.join("c.c"))
				.arg("-o")
				.arg(dir.join("c"))
				.status()
				.unwrap()
				.success()
		);
		let out = String::from_utf8(Command::new(dir.join("c")).output().unwrap().stdout).unwrap();
		for ((name, value), line) in defines.iter().zip(out.lines()) {
			assert_eq!(line.parse::<u32>().unwrap(), *value, "{name}");
		}
		let _ = std::fs::remove_dir_all(dir);
	}
}
