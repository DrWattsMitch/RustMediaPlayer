//! Hand-written VA-API 1.x bindings (`va.h`, `va_drm.h`, `va_drmcommon.h`),
//! loaded with `dlopen` so a binary built with VAAPI support still starts
//! on machines without libva. Only what the H.264, HEVC, VP9 and AV1
//! decoders use. C bitfield unions are plain integers here, packed with
//! [`pack`].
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
pub const VAProfileHEVCMain: VAProfile = 17;
pub const VAProfileHEVCMain10: VAProfile = 18;
pub const VAProfileVP9Profile0: VAProfile = 19;
pub const VAProfileVP9Profile2: VAProfile = 21;
pub const VAProfileAV1Profile0: VAProfile = 32;
pub const VAProfileAV1Profile1: VAProfile = 33;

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

pub const VA_PICTURE_HEVC_INVALID: u32 = 0x01;
pub const VA_PICTURE_HEVC_LONG_TERM_REFERENCE: u32 = 0x08;
pub const VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE: u32 = 0x10;
pub const VA_PICTURE_HEVC_RPS_ST_CURR_AFTER: u32 = 0x20;
pub const VA_PICTURE_HEVC_RPS_LT_CURR: u32 = 0x40;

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

/// C structures that are valid when all-zero (integers, arrays of
/// integers, null pointers).
///
/// # Safety
/// Implement only for `repr(C)` types whose every field is an integer, an
/// array of those, a raw pointer, or another `VaPod`.
pub unsafe trait VaPod: Sized {
	fn zeroed() -> Self {
		// SAFETY: guaranteed by the trait's contract.
		unsafe { std::mem::zeroed() }
	}
}

/// Packs C bitfields (`(value, width)` from the lowest bits up) into the
/// integer of their union, as GCC and Clang lay them out on every target
/// libva supports. Values wider than their field are truncated.
pub fn pack(fields: &[(u32, u32)]) -> u32 {
	let mut out = 0u32;
	let mut at = 0;
	for &(value, width) in fields {
		let mask = if width >= 32 { u32::MAX } else { (1 << width) - 1 };
		out |= (value & mask) << at;
		at += width;
	}
	debug_assert!(at <= 32, "bitfields wider than their union");
	out
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAPictureHEVC {
	pub picture_id: VASurfaceID,
	pub pic_order_cnt: i32,
	pub flags: u32,
	pub va_reserved: [u32; 4],
}

impl VAPictureHEVC {
	pub const INVALID: Self = Self {
		picture_id: VA_INVALID_SURFACE,
		pic_order_cnt: 0,
		flags: VA_PICTURE_HEVC_INVALID,
		va_reserved: [0; 4],
	};
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAPictureParameterBufferHEVC {
	pub CurrPic: VAPictureHEVC,
	pub ReferenceFrames: [VAPictureHEVC; 15],
	pub pic_width_in_luma_samples: u16,
	pub pic_height_in_luma_samples: u16,
	pub pic_fields: u32,
	pub sps_max_dec_pic_buffering_minus1: u8,
	pub bit_depth_luma_minus8: u8,
	pub bit_depth_chroma_minus8: u8,
	pub pcm_sample_bit_depth_luma_minus1: u8,
	pub pcm_sample_bit_depth_chroma_minus1: u8,
	pub log2_min_luma_coding_block_size_minus3: u8,
	pub log2_diff_max_min_luma_coding_block_size: u8,
	pub log2_min_transform_block_size_minus2: u8,
	pub log2_diff_max_min_transform_block_size: u8,
	pub log2_min_pcm_luma_coding_block_size_minus3: u8,
	pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
	pub max_transform_hierarchy_depth_intra: u8,
	pub max_transform_hierarchy_depth_inter: u8,
	pub init_qp_minus26: i8,
	pub diff_cu_qp_delta_depth: u8,
	pub pps_cb_qp_offset: i8,
	pub pps_cr_qp_offset: i8,
	pub log2_parallel_merge_level_minus2: u8,
	pub num_tile_columns_minus1: u8,
	pub num_tile_rows_minus1: u8,
	pub column_width_minus1: [u16; 19],
	pub row_height_minus1: [u16; 21],
	pub slice_parsing_fields: u32,
	pub log2_max_pic_order_cnt_lsb_minus4: u8,
	pub num_short_term_ref_pic_sets: u8,
	pub num_long_term_ref_pic_sps: u8,
	pub num_ref_idx_l0_default_active_minus1: u8,
	pub num_ref_idx_l1_default_active_minus1: u8,
	pub pps_beta_offset_div2: i8,
	pub pps_tc_offset_div2: i8,
	pub num_extra_slice_header_bits: u8,
	pub st_rps_bits: u32,
	pub va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VASliceParameterBufferHEVC {
	pub slice_data_size: u32,
	pub slice_data_offset: u32,
	pub slice_data_flag: u32,
	pub slice_data_byte_offset: u32,
	pub slice_segment_address: u32,
	pub RefPicList: [[u8; 15]; 2],
	pub LongSliceFlags: u32,
	pub collocated_ref_idx: u8,
	pub num_ref_idx_l0_active_minus1: u8,
	pub num_ref_idx_l1_active_minus1: u8,
	pub slice_qp_delta: i8,
	pub slice_cb_qp_offset: i8,
	pub slice_cr_qp_offset: i8,
	pub slice_beta_offset_div2: i8,
	pub slice_tc_offset_div2: i8,
	pub luma_log2_weight_denom: u8,
	pub delta_chroma_log2_weight_denom: i8,
	pub delta_luma_weight_l0: [i8; 15],
	pub luma_offset_l0: [i8; 15],
	pub delta_chroma_weight_l0: [[i8; 2]; 15],
	pub ChromaOffsetL0: [[i8; 2]; 15],
	pub delta_luma_weight_l1: [i8; 15],
	pub luma_offset_l1: [i8; 15],
	pub delta_chroma_weight_l1: [[i8; 2]; 15],
	pub ChromaOffsetL1: [[i8; 2]; 15],
	pub five_minus_max_num_merge_cand: u8,
	pub num_entry_point_offsets: u16,
	pub entry_offset_to_subset_array: u16,
	pub slice_data_num_emu_prevn_bytes: u16,
	pub va_reserved: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAIQMatrixBufferHEVC {
	pub ScalingList4x4: [[u8; 16]; 6],
	pub ScalingList8x8: [[u8; 64]; 6],
	pub ScalingList16x16: [[u8; 64]; 6],
	pub ScalingList32x32: [[u8; 64]; 2],
	pub ScalingListDC16x16: [u8; 6],
	pub ScalingListDC32x32: [u8; 2],
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VADecPictureParameterBufferVP9 {
	pub frame_width: u16,
	pub frame_height: u16,
	pub reference_frames: [VASurfaceID; 8],
	pub pic_fields: u32,
	pub filter_level: u8,
	pub sharpness_level: u8,
	pub log2_tile_rows: u8,
	pub log2_tile_columns: u8,
	pub frame_header_length_in_bytes: u8,
	pub first_partition_size: u16,
	pub mb_segment_tree_probs: [u8; 7],
	pub segment_pred_probs: [u8; 3],
	pub profile: u8,
	pub bit_depth: u8,
	pub va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VASegmentParameterVP9 {
	pub segment_flags: u16,
	pub filter_level: [[u8; 2]; 4],
	pub luma_ac_quant_scale: i16,
	pub luma_dc_quant_scale: i16,
	pub chroma_ac_quant_scale: i16,
	pub chroma_dc_quant_scale: i16,
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VASliceParameterBufferVP9 {
	pub slice_data_size: u32,
	pub slice_data_offset: u32,
	pub slice_data_flag: u32,
	pub seg_param: [VASegmentParameterVP9; 8],
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VASegmentationStructAV1 {
	pub segment_info_fields: u32,
	pub feature_data: [[i16; 8]; 8],
	pub feature_mask: [u8; 8],
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAFilmGrainStructAV1 {
	pub film_grain_info_fields: u32,
	pub grain_seed: u16,
	pub num_y_points: u8,
	pub point_y_value: [u8; 14],
	pub point_y_scaling: [u8; 14],
	pub num_cb_points: u8,
	pub point_cb_value: [u8; 10],
	pub point_cb_scaling: [u8; 10],
	pub num_cr_points: u8,
	pub point_cr_value: [u8; 10],
	pub point_cr_scaling: [u8; 10],
	pub ar_coeffs_y: [i8; 24],
	pub ar_coeffs_cb: [i8; 25],
	pub ar_coeffs_cr: [i8; 25],
	pub cb_mult: u8,
	pub cb_luma_mult: u8,
	pub cb_offset: u16,
	pub cr_mult: u8,
	pub cr_luma_mult: u8,
	pub cr_offset: u16,
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VAWarpedMotionParamsAV1 {
	/// `VAAV1TransformationType`: 0 identity, 1 translation, 2 rotzoom,
	/// 3 affine.
	pub wmtype: c_int,
	pub wmmat: [i32; 8],
	pub invalid: u8,
	pub va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VADecPictureParameterBufferAV1 {
	pub profile: u8,
	pub order_hint_bits_minus_1: u8,
	pub bit_depth_idx: u8,
	pub matrix_coefficients: u8,
	pub seq_info_fields: u32,
	pub current_frame: VASurfaceID,
	pub current_display_picture: VASurfaceID,
	pub anchor_frames_num: u8,
	pub anchor_frames_list: *mut VASurfaceID,
	pub frame_width_minus1: u16,
	pub frame_height_minus1: u16,
	pub output_frame_width_in_tiles_minus_1: u16,
	pub output_frame_height_in_tiles_minus_1: u16,
	pub ref_frame_map: [VASurfaceID; 8],
	pub ref_frame_idx: [u8; 7],
	pub primary_ref_frame: u8,
	pub order_hint: u8,
	pub seg_info: VASegmentationStructAV1,
	pub film_grain_info: VAFilmGrainStructAV1,
	pub tile_cols: u8,
	pub tile_rows: u8,
	pub width_in_sbs_minus_1: [u16; 63],
	pub height_in_sbs_minus_1: [u16; 63],
	pub tile_count_minus_1: u16,
	pub context_update_tile_id: u16,
	pub pic_info_fields: u32,
	pub superres_scale_denominator: u8,
	pub interp_filter: u8,
	pub filter_level: [u8; 2],
	pub filter_level_u: u8,
	pub filter_level_v: u8,
	pub loop_filter_info_fields: u8,
	pub ref_deltas: [i8; 8],
	pub mode_deltas: [i8; 2],
	pub base_qindex: u8,
	pub y_dc_delta_q: i8,
	pub u_dc_delta_q: i8,
	pub u_ac_delta_q: i8,
	pub v_dc_delta_q: i8,
	pub v_ac_delta_q: i8,
	pub qmatrix_fields: u16,
	pub mode_control_fields: u32,
	pub cdef_damping_minus_3: u8,
	pub cdef_bits: u8,
	pub cdef_y_strengths: [u8; 8],
	pub cdef_uv_strengths: [u8; 8],
	pub loop_restoration_fields: u16,
	pub wm: [VAWarpedMotionParamsAV1; 7],
	pub va_reserved: [u32; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VASliceParameterBufferAV1 {
	pub slice_data_size: u32,
	pub slice_data_offset: u32,
	pub slice_data_flag: u32,
	pub tile_row: u16,
	pub tile_column: u16,
	pub tg_start: u16,
	pub tg_end: u16,
	pub anchor_frame_idx: u8,
	pub tile_idx_in_tile_list: u16,
	pub va_reserved: [u32; 4],
}

// SAFETY: integers, arrays of integers, nested `VaPod`s and (AV1's anchor
// list) a raw pointer, for which null is the zero value libva expects.
unsafe impl VaPod for VASliceParameterBufferH264 {}
unsafe impl VaPod for VAPictureParameterBufferHEVC {}
unsafe impl VaPod for VASliceParameterBufferHEVC {}
unsafe impl VaPod for VAIQMatrixBufferHEVC {}
unsafe impl VaPod for VADecPictureParameterBufferVP9 {}
unsafe impl VaPod for VASegmentParameterVP9 {}
unsafe impl VaPod for VASliceParameterBufferVP9 {}
unsafe impl VaPod for VADecPictureParameterBufferAV1 {}
unsafe impl VaPod for VASliceParameterBufferAV1 {}
unsafe impl VaPod for VAFilmGrainStructAV1 {}
unsafe impl VaPod for VASegmentationStructAV1 {}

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
			let mut c = String::from("#include <stdio.h>\n#include <stddef.h>\n#include <va/va.h>\n#include <va/va_drmcommon.h>\n#include <va/va_dec_hevc.h>\n#include <va/va_dec_vp9.h>\n#include <va/va_dec_av1.h>\nint main(void){\n");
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
			VAPictureHEVC { picture_id, pic_order_cnt, flags, va_reserved }
			VAPictureParameterBufferHEVC {
				CurrPic, ReferenceFrames, pic_width_in_luma_samples, pic_height_in_luma_samples, pic_fields,
				sps_max_dec_pic_buffering_minus1, log2_parallel_merge_level_minus2, num_tile_columns_minus1,
				num_tile_rows_minus1, column_width_minus1, row_height_minus1, slice_parsing_fields,
				log2_max_pic_order_cnt_lsb_minus4, num_extra_slice_header_bits, st_rps_bits, va_reserved
			}
			VASliceParameterBufferHEVC {
				slice_data_size, slice_data_byte_offset, slice_segment_address, RefPicList, LongSliceFlags,
				collocated_ref_idx, slice_tc_offset_div2, luma_log2_weight_denom, delta_chroma_log2_weight_denom,
				delta_luma_weight_l0, luma_offset_l0, delta_chroma_weight_l0, ChromaOffsetL0, delta_luma_weight_l1,
				ChromaOffsetL1, five_minus_max_num_merge_cand, num_entry_point_offsets,
				entry_offset_to_subset_array, slice_data_num_emu_prevn_bytes, va_reserved
			}
			VAIQMatrixBufferHEVC {
				ScalingList4x4, ScalingList8x8, ScalingList16x16, ScalingList32x32, ScalingListDC16x16,
				ScalingListDC32x32, va_reserved
			}
			VADecPictureParameterBufferVP9 {
				frame_width, frame_height, reference_frames, pic_fields, filter_level, sharpness_level,
				log2_tile_rows, log2_tile_columns, frame_header_length_in_bytes, first_partition_size,
				mb_segment_tree_probs, segment_pred_probs, profile, bit_depth, va_reserved
			}
			VASegmentParameterVP9 {
				segment_flags, filter_level, luma_ac_quant_scale, luma_dc_quant_scale, chroma_ac_quant_scale,
				chroma_dc_quant_scale, va_reserved
			}
			VASliceParameterBufferVP9 { slice_data_size, slice_data_offset, slice_data_flag, seg_param, va_reserved }
			VASegmentationStructAV1 { segment_info_fields, feature_data, feature_mask, va_reserved }
			VAFilmGrainStructAV1 {
				film_grain_info_fields, grain_seed, num_y_points, point_y_value, point_y_scaling, num_cb_points,
				point_cb_value, num_cr_points, point_cr_scaling, ar_coeffs_y, ar_coeffs_cb, ar_coeffs_cr, cb_mult,
				cb_luma_mult, cb_offset, cr_mult, cr_luma_mult, cr_offset, va_reserved
			}
			VAWarpedMotionParamsAV1 { wmtype, wmmat, invalid, va_reserved }
			VADecPictureParameterBufferAV1 {
				profile, order_hint_bits_minus_1, bit_depth_idx, matrix_coefficients, seq_info_fields,
				current_frame, current_display_picture, anchor_frames_num, anchor_frames_list,
				frame_width_minus1, frame_height_minus1, output_frame_width_in_tiles_minus_1,
				output_frame_height_in_tiles_minus_1, ref_frame_map, ref_frame_idx, primary_ref_frame,
				order_hint, seg_info, film_grain_info, tile_cols, tile_rows, width_in_sbs_minus_1,
				height_in_sbs_minus_1, tile_count_minus_1, context_update_tile_id, pic_info_fields,
				superres_scale_denominator, interp_filter, filter_level, filter_level_u, filter_level_v,
				loop_filter_info_fields, ref_deltas, mode_deltas, base_qindex, y_dc_delta_q, u_dc_delta_q,
				u_ac_delta_q, v_dc_delta_q, v_ac_delta_q, qmatrix_fields, mode_control_fields,
				cdef_damping_minus_3, cdef_bits, cdef_y_strengths, cdef_uv_strengths, loop_restoration_fields,
				wm, va_reserved
			}
			VASliceParameterBufferAV1 {
				slice_data_size, slice_data_offset, slice_data_flag, tile_row, tile_column, tg_start, tg_end,
				anchor_frame_idx, tile_idx_in_tile_list, va_reserved
			}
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
			("VAProfileHEVCMain", VAProfileHEVCMain as u32),
			("VAProfileHEVCMain10", VAProfileHEVCMain10 as u32),
			("VAProfileVP9Profile0", VAProfileVP9Profile0 as u32),
			("VAProfileVP9Profile2", VAProfileVP9Profile2 as u32),
			("VAProfileAV1Profile0", VAProfileAV1Profile0 as u32),
			("VAProfileAV1Profile1", VAProfileAV1Profile1 as u32),
			("VA_PICTURE_HEVC_INVALID", VA_PICTURE_HEVC_INVALID),
			("VA_PICTURE_HEVC_LONG_TERM_REFERENCE", VA_PICTURE_HEVC_LONG_TERM_REFERENCE),
			("VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE", VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE),
			("VA_PICTURE_HEVC_RPS_ST_CURR_AFTER", VA_PICTURE_HEVC_RPS_ST_CURR_AFTER),
			("VA_PICTURE_HEVC_RPS_LT_CURR", VA_PICTURE_HEVC_RPS_LT_CURR),
			("VA_RT_FORMAT_YUV420_10", VA_RT_FORMAT_YUV420_10),
		];
		let dir = std::env::temp_dir().join(format!("rmp-va-consts-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		let mut c = String::from(
			"#include <stdio.h>\n#include <va/va.h>\n#include <va/va_dec_hevc.h>\nint main(void){\n",
		);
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
