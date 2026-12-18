//! DXVA picture parameters for HEVC, VP9 and AV1 (`dxva.h`), filled from
//! [`rmp::hw::hevc`], [`rmp::hw::vp9`] and [`rmp::hw::av1`].
//!
//! FFmpeg: `dxva2_hevc.c`, `dxva2_vp9.c`, `dxva2_av1.c`. Plain data with no
//! Windows types, so it builds (and its layout is checked against
//! mingw-w64's `dxva.h`) on any host; [`crate::d3d11va`] submits it.
//!
//! Every structure is `#pragma pack(1)` in `dxva.h`; C bitfield unions are
//! plain integers here. A surface is named by its index in the decoder's
//! texture array, which is the [`Slot`] index.

#![allow(non_snake_case, dead_code)]

use rmp::codecs::av1_headers::FrameType;
use rmp::hw::Slot;
use rmp::hw::av1::Av1Picture;
use rmp::hw::hevc::HevcPicture;
use rmp::hw::vp9::Vp9Picture;

/// Packs bitfields `(value, width)` from bit 0 up (MSVC and GCC agree for
/// fields of one integer type).
fn pack(fields: &[(u32, u32)]) -> u32 {
	let mut out = 0u32;
	let mut at = 0;
	for &(value, width) in fields {
		out |= (value & ((1u64 << width) - 1) as u32) << at;
		at += width;
	}
	debug_assert!(at <= 32);
	out
}

/// `DXVA_PicEntry_*`: Index7Bits | AssociatedFlag << 7.
fn entry(slot: &Slot, flag: bool) -> u8 {
	(slot.index() as u8 & 0x7F) | (u8::from(flag) << 7)
}

/// Structures that are valid when all-zero.
///
/// # Safety
/// Only for `repr(C, packed)` structures of integers and arrays of them.
pub unsafe trait Pod: Copy {
	fn zeroed() -> Self {
		// SAFETY: guaranteed by the trait's contract.
		unsafe { std::mem::zeroed() }
	}

	/// The structure's bytes, as the driver reads them.
	fn bytes(&self) -> &[u8] {
		// SAFETY: a packed structure of integers has no padding, so every
		// byte is initialized.
		unsafe {
			std::slice::from_raw_parts(self as *const Self as *const u8, std::mem::size_of::<Self>())
		}
	}
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct PicParamsHEVC {
	pub PicWidthInMinCbsY: u16,
	pub PicHeightInMinCbsY: u16,
	pub wFormatAndSequenceInfoFlags: u16,
	pub CurrPic: u8,
	pub sps_max_dec_pic_buffering_minus1: u8,
	pub log2_min_luma_coding_block_size_minus3: u8,
	pub log2_diff_max_min_luma_coding_block_size: u8,
	pub log2_min_transform_block_size_minus2: u8,
	pub log2_diff_max_min_transform_block_size: u8,
	pub max_transform_hierarchy_depth_inter: u8,
	pub max_transform_hierarchy_depth_intra: u8,
	pub num_short_term_ref_pic_sets: u8,
	pub num_long_term_ref_pics_sps: u8,
	pub num_ref_idx_l0_default_active_minus1: u8,
	pub num_ref_idx_l1_default_active_minus1: u8,
	pub init_qp_minus26: i8,
	pub ucNumDeltaPocsOfRefRpsIdx: u8,
	pub wNumBitsForShortTermRPSInSlice: u16,
	pub ReservedBits2: u16,
	pub dwCodingParamToolFlags: u32,
	pub dwCodingSettingPicturePropertyFlags: u32,
	pub pps_cb_qp_offset: i8,
	pub pps_cr_qp_offset: i8,
	pub num_tile_columns_minus1: u8,
	pub num_tile_rows_minus1: u8,
	pub column_width_minus1: [u16; 19],
	pub row_height_minus1: [u16; 21],
	pub diff_cu_qp_delta_depth: u8,
	pub pps_beta_offset_div2: i8,
	pub pps_tc_offset_div2: i8,
	pub log2_parallel_merge_level_minus2: u8,
	pub CurrPicOrderCntVal: i32,
	pub RefPicList: [u8; 15],
	pub ReservedBits5: u8,
	pub PicOrderCntValList: [i32; 15],
	pub RefPicSetStCurrBefore: [u8; 8],
	pub RefPicSetStCurrAfter: [u8; 8],
	pub RefPicSetLtCurr: [u8; 8],
	pub ReservedBits6: u16,
	pub ReservedBits7: u16,
	pub StatusReportFeedbackNumber: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct QmatrixHEVC {
	pub ucScalingLists0: [[u8; 16]; 6],
	pub ucScalingLists1: [[u8; 64]; 6],
	pub ucScalingLists2: [[u8; 64]; 6],
	pub ucScalingLists3: [[u8; 64]; 2],
	pub ucScalingListDCCoefSizeID2: [u8; 6],
	pub ucScalingListDCCoefSizeID3: [u8; 2],
}

/// `DXVA_Slice_HEVC_Short` and `DXVA_Slice_VPx_Short` (same layout).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SliceShort {
	pub BSNALunitDataLocation: u32,
	pub SliceBytesInBuffer: u32,
	pub wBadSliceChopping: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct SegmentationVP9 {
	pub wSegmentInfoFlags: u8,
	pub tree_probs: [u8; 7],
	pub pred_probs: [u8; 3],
	pub feature_data: [[i16; 4]; 8],
	pub feature_mask: [u8; 8],
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct PicParamsVP9 {
	pub CurrPic: u8,
	pub profile: u8,
	pub wFormatAndPictureInfoFlags: u16,
	pub width: u32,
	pub height: u32,
	pub BitDepthMinus8Luma: u8,
	pub BitDepthMinus8Chroma: u8,
	pub interp_filter: u8,
	pub Reserved8Bits: u8,
	pub ref_frame_map: [u8; 8],
	pub ref_frame_coded_width: [u32; 8],
	pub ref_frame_coded_height: [u32; 8],
	pub frame_refs: [u8; 3],
	pub ref_frame_sign_bias: [i8; 4],
	pub filter_level: i8,
	pub sharpness_level: i8,
	pub wControlInfoFlags: u8,
	pub ref_deltas: [i8; 4],
	pub mode_deltas: [i8; 2],
	pub base_qindex: i16,
	pub y_dc_delta_q: i8,
	pub uv_dc_delta_q: i8,
	pub uv_ac_delta_q: i8,
	pub stVP9Segments: SegmentationVP9,
	pub log2_tile_cols: u8,
	pub log2_tile_rows: u8,
	pub uncompressed_header_size_byte_aligned: u16,
	pub first_partition_size: u16,
	pub Reserved16Bits: u16,
	pub Reserved32Bits: u32,
	pub StatusReportFeedbackNumber: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct PicEntryAV1 {
	pub width: u32,
	pub height: u32,
	pub wmmat: [i32; 6],
	/// wminvalid : 1, wmtype : 2.
	pub GlobalMotionFlags: u8,
	pub Index: u8,
	pub Reserved16Bits: u16,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct PicParamsAV1 {
	pub width: u32,
	pub height: u32,
	pub max_width: u32,
	pub max_height: u32,
	pub CurrPicTextureIndex: u8,
	pub superres_denom: u8,
	pub bitdepth: u8,
	pub seq_profile: u8,
	// tiles
	pub tiles_cols: u8,
	pub tiles_rows: u8,
	pub tiles_context_update_id: u16,
	pub tiles_widths: [u16; 64],
	pub tiles_heights: [u16; 64],
	pub CodingParamToolFlags: u32,
	pub FormatAndPictureInfoFlags: u8,
	pub primary_ref_frame: u8,
	pub order_hint: u8,
	pub order_hint_bits: u8,
	pub frame_refs: [PicEntryAV1; 7],
	pub RefFrameMapTextureIndex: [u8; 8],
	// loop_filter
	pub lf_filter_level: [u8; 2],
	pub lf_filter_level_u: u8,
	pub lf_filter_level_v: u8,
	pub lf_sharpness_level: u8,
	pub lf_ControlFlags: u8,
	pub lf_ref_deltas: [i8; 8],
	pub lf_mode_deltas: [i8; 2],
	pub lf_delta_lf_res: u8,
	pub lf_frame_restoration_type: [u8; 3],
	pub lf_log2_restoration_unit_size: [u16; 3],
	pub lf_Reserved16Bits: u16,
	// quantization
	pub q_ControlFlags: u8,
	pub q_base_qindex: u8,
	pub q_y_dc_delta_q: i8,
	pub q_u_dc_delta_q: i8,
	pub q_v_dc_delta_q: i8,
	pub q_u_ac_delta_q: i8,
	pub q_v_ac_delta_q: i8,
	pub q_qm_y: u8,
	pub q_qm_u: u8,
	pub q_qm_v: u8,
	pub q_Reserved16Bits: u16,
	// cdef
	pub cdef_ControlFlags: u8,
	pub cdef_y_strengths: [u8; 8],
	pub cdef_uv_strengths: [u8; 8],
	pub interp_filter: u8,
	// segmentation
	pub seg_ControlFlags: u8,
	pub seg_Reserved24Bits: [u8; 3],
	pub seg_feature_mask: [u8; 8],
	pub seg_feature_data: [[i16; 8]; 8],
	// film_grain
	pub fg_ControlFlags: u16,
	pub fg_grain_seed: u16,
	pub fg_scaling_points_y: [[u8; 2]; 14],
	pub fg_num_y_points: u8,
	pub fg_scaling_points_cb: [[u8; 2]; 10],
	pub fg_num_cb_points: u8,
	pub fg_scaling_points_cr: [[u8; 2]; 10],
	pub fg_num_cr_points: u8,
	pub fg_ar_coeffs_y: [u8; 24],
	pub fg_ar_coeffs_cb: [u8; 25],
	pub fg_ar_coeffs_cr: [u8; 25],
	pub fg_cb_mult: u8,
	pub fg_cb_luma_mult: u8,
	pub fg_cr_mult: u8,
	pub fg_cr_luma_mult: u8,
	pub fg_Reserved8Bits: u8,
	pub fg_cb_offset: i16,
	pub fg_cr_offset: i16,
	pub Reserved32Bits: u32,
	pub StatusReportFeedbackNumber: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TileAV1 {
	pub DataOffset: u32,
	pub DataSize: u32,
	pub row: u16,
	pub column: u16,
	pub Reserved16Bits: u16,
	pub anchor_frame: u8,
	pub Reserved8Bits: u8,
}

// SAFETY: packed structures of integers and arrays of integers.
unsafe impl Pod for PicParamsHEVC {}
unsafe impl Pod for QmatrixHEVC {}
unsafe impl Pod for SliceShort {}
unsafe impl Pod for PicParamsVP9 {}
unsafe impl Pod for PicParamsAV1 {}
unsafe impl Pod for TileAV1 {}

// Sizes from mingw-w64's dxva.h (the `matches_dxva_h` test checks every
// field offset when x86_64-w64-mingw32-gcc is installed).
const _: () = assert!(std::mem::size_of::<PicParamsHEVC>() == 232);
const _: () = assert!(std::mem::size_of::<QmatrixHEVC>() == 1000);
const _: () = assert!(std::mem::size_of::<SliceShort>() == 10);
const _: () = assert!(std::mem::size_of::<PicParamsVP9>() == 208);
const _: () = assert!(std::mem::size_of::<PicEntryAV1>() == 36);
const _: () = assert!(std::mem::size_of::<TileAV1>() == 16);
const _: () = assert!(std::mem::size_of::<PicParamsAV1>() == 912);

// ---------------------------------------------------------------- HEVC

pub fn hevc_picture_params(pic: &HevcPicture<'_>, feedback: u32) -> PicParamsHEVC {
	let (sps, pps) = (pic.sps, pic.pps);
	let b = u32::from;
	let h = pic.first_header();
	let mut p = PicParamsHEVC::zeroed();
	p.PicWidthInMinCbsY = sps.min_cb_width as u16;
	p.PicHeightInMinCbsY = sps.min_cb_height as u16;
	p.wFormatAndSequenceInfoFlags = pack(&[
		(sps.chroma_format_idc, 2),
		(0, 1),
		(sps.bit_depth - 8, 3),
		(sps.bit_depth - 8, 3),
		(sps.log2_max_poc_lsb - 4, 4),
		(b(sps.max_num_reorder == 0), 1),
		(0, 1),
	]) as u16;
	p.CurrPic = entry(pic.target, false);
	p.sps_max_dec_pic_buffering_minus1 = sps.max_dec_pic_buffering.saturating_sub(1) as u8;
	p.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb_size - 3) as u8;
	p.log2_diff_max_min_luma_coding_block_size = (sps.log2_ctb_size - sps.log2_min_cb_size) as u8;
	p.log2_min_transform_block_size_minus2 = (sps.log2_min_tb_size - 2) as u8;
	p.log2_diff_max_min_transform_block_size = (sps.log2_max_tb_size - sps.log2_min_tb_size) as u8;
	p.max_transform_hierarchy_depth_inter = sps.max_transform_hierarchy_depth_inter as u8;
	p.max_transform_hierarchy_depth_intra = sps.max_transform_hierarchy_depth_intra as u8;
	p.num_short_term_ref_pic_sets = sps.short_term_rps.len() as u8;
	p.num_long_term_ref_pics_sps = sps.lt_ref_pic_poc_lsb.len() as u8;
	p.num_ref_idx_l0_default_active_minus1 = pps.num_ref_idx_l0_default.saturating_sub(1) as u8;
	p.num_ref_idx_l1_default_active_minus1 = pps.num_ref_idx_l1_default.saturating_sub(1) as u8;
	p.init_qp_minus26 = (pps.init_qp - 26) as i8;
	if !h.st_rps_from_sps && h.short_term_rps.is_some() {
		p.ucNumDeltaPocsOfRefRpsIdx = h.st_rps_ref_num_delta_pocs as u8;
		p.wNumBitsForShortTermRPSInSlice = h.st_rps_bits as u16;
	}
	let pcm = sps.pcm_enabled;
	let if_pcm = |v: u32| if pcm { v } else { 0 };
	p.dwCodingParamToolFlags = pack(&[
		(b(sps.scaling_list.is_some() || pic.scaling.is_some()), 1),
		(b(sps.amp_enabled), 1),
		(b(sps.sao_enabled), 1),
		(b(pcm), 1),
		(if_pcm(sps.pcm_bit_depth.saturating_sub(1)), 4),
		(if_pcm(sps.pcm_bit_depth_chroma.saturating_sub(1)), 4),
		(if_pcm(sps.log2_min_pcm_cb_size.saturating_sub(3)), 2),
		(if_pcm(sps.log2_max_pcm_cb_size.saturating_sub(sps.log2_min_pcm_cb_size)), 2),
		(b(sps.pcm_loop_filter_disabled), 1),
		(b(sps.long_term_refs_present), 1),
		(b(sps.temporal_mvp_enabled), 1),
		(b(sps.strong_intra_smoothing), 1),
		(b(pps.dependent_slice_segments_enabled), 1),
		(b(pps.output_flag_present), 1),
		(pps.num_extra_slice_header_bits, 3),
		(b(pps.sign_data_hiding), 1),
		(b(pps.cabac_init_present), 1),
	]);
	p.dwCodingSettingPicturePropertyFlags = pack(&[
		(b(pps.constrained_intra_pred), 1),
		(b(pps.transform_skip_enabled), 1),
		(b(pps.cu_qp_delta_enabled), 1),
		(b(pps.slice_chroma_qp_offsets_present), 1),
		(b(pps.weighted_pred), 1),
		(b(pps.weighted_bipred), 1),
		(b(pps.transquant_bypass_enabled), 1),
		(b(pps.tiles_enabled), 1),
		(b(pps.entropy_coding_sync), 1),
		(b(pps.uniform_spacing), 1),
		(b(pps.tiles_enabled && pps.loop_filter_across_tiles), 1),
		(b(pps.loop_filter_across_slices), 1),
		(b(pps.deblocking_override_enabled), 1),
		(b(pps.deblocking_disabled), 1),
		(b(pps.lists_modification_present), 1),
		(b(pps.slice_header_extension_present), 1),
		(b(pic.irap()), 1),
		(b(pic.idr()), 1),
		(b(pic.intra()), 1),
	]);
	p.pps_cb_qp_offset = pps.cb_qp_offset as i8;
	p.pps_cr_qp_offset = pps.cr_qp_offset as i8;
	if pps.tiles_enabled {
		p.num_tile_columns_minus1 = pic.tile_columns.len().saturating_sub(1) as u8;
		p.num_tile_rows_minus1 = pic.tile_rows.len().saturating_sub(1) as u8;
		if !pps.uniform_spacing {
			let (mut cw, mut rh) = ([0u16; 19], [0u16; 21]);
			for (d, &w) in cw.iter_mut().zip(pic.tile_columns) {
				*d = w.saturating_sub(1) as u16;
			}
			for (d, &h) in rh.iter_mut().zip(pic.tile_rows) {
				*d = h.saturating_sub(1) as u16;
			}
			p.column_width_minus1 = cw;
			p.row_height_minus1 = rh;
		}
	}
	p.diff_cu_qp_delta_depth = pps.diff_cu_qp_delta_depth as u8;
	p.pps_beta_offset_div2 = (pps.beta_offset / 2) as i8;
	p.pps_tc_offset_div2 = (pps.tc_offset / 2) as i8;
	p.log2_parallel_merge_level_minus2 = pps.log2_parallel_merge_level.saturating_sub(2) as u8;
	p.CurrPicOrderCntVal = pic.poc;
	// RefPicList holds the DPB pictures the RPS keeps; the RPS subsets
	// index into it. Pictures missing from the DPB are left out.
	let (mut list, mut pocs, mut at) = ([0xFFu8; 15], [0i32; 15], [0xFFu8; 15]);
	let mut n = 0;
	for (i, r) in pic.refs.iter().enumerate().take(15) {
		if let Some(slot) = &r.slot {
			list[n] = entry(slot, r.long_term);
			pocs[n] = r.poc;
			at[i] = n as u8;
			n += 1;
		}
	}
	p.RefPicList = list;
	p.PicOrderCntValList = pocs;
	let subset = |idx: &[usize]| {
		let mut out = [0xFFu8; 8];
		for (d, &i) in out.iter_mut().zip(idx) {
			*d = at.get(i).copied().unwrap_or(0xFF);
		}
		out
	};
	p.RefPicSetStCurrBefore = subset(pic.st_curr_before);
	p.RefPicSetStCurrAfter = subset(pic.st_curr_after);
	p.RefPicSetLtCurr = subset(pic.lt_curr);
	p.StatusReportFeedbackNumber = feedback;
	p
}

pub fn hevc_qmatrix(pic: &HevcPicture<'_>) -> QmatrixHEVC {
	let s = pic.scaling_lists_diagonal();
	QmatrixHEVC {
		ucScalingLists0: s.l4,
		ucScalingLists1: s.l8,
		ucScalingLists2: s.l16,
		ucScalingLists3: s.l32,
		ucScalingListDCCoefSizeID2: s.dc16,
		ucScalingListDCCoefSizeID3: s.dc32,
	}
}

/// Annex B slices (start code + NAL unit), padded to 128 bytes as FFmpeg
/// does, and their short slice controls.
pub fn annex_b<'a>(nals: impl Iterator<Item = &'a [u8]>) -> (Vec<u8>, Vec<SliceShort>) {
	let mut bitstream = Vec::new();
	let mut slices = Vec::new();
	for nal in nals {
		let at = bitstream.len() as u32;
		bitstream.extend_from_slice(&[0, 0, 1]);
		bitstream.extend_from_slice(nal);
		slices.push(SliceShort {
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
	(bitstream, slices)
}

// ----------------------------------------------------------------- VP9

pub fn vp9_picture_params(pic: &Vp9Picture<'_>, feedback: u32) -> PicParamsVP9 {
	use rmp::codecs::vp9::header::{SEG_ALT_LF, SEG_ALT_Q, SEG_REF_FRAME, SEG_SKIP};
	let h = pic.header;
	let b = u32::from;
	let mut p = PicParamsVP9::zeroed();
	p.CurrPic = entry(pic.target, false);
	p.profile = h.profile;
	p.wFormatAndPictureInfoFlags = pack(&[
		(b(!h.key_frame), 1),
		(b(h.show_frame), 1),
		(b(h.error_resilient), 1),
		(b(h.color.ss_x), 1),
		(b(h.color.ss_y), 1),
		(0, 1), // extra_plane
		(b(h.refresh_context), 1),
		(b(h.parallel_mode), 1),
		(b(h.intra_only), 1),
		(h.context_idx as u32, 2),
		(u32::from(h.reset_context), 2),
		(b(!h.key_frame && h.allow_hp), 1),
	]) as u16;
	p.width = h.width;
	p.height = h.height;
	p.BitDepthMinus8Luma = h.color.bit_depth - 8;
	p.BitDepthMinus8Chroma = h.color.bit_depth - 8;
	// DXVA takes FFmpeg's filter numbering (smooth 0, regular 1); RMP
	// keeps libvpx's (regular 0, smooth 1).
	p.interp_filter = match h.interp_filter {
		0 => 1,
		1 => 0,
		f => f,
	};
	let (mut map, mut ws, mut hs) = ([0xFFu8; 8], [0u32; 8], [0u32; 8]);
	for (i, r) in pic.ref_map.iter().enumerate() {
		if let Some(r) = r {
			map[i] = entry(&r.slot, false);
			ws[i] = r.width;
			hs[i] = r.height;
		}
	}
	p.ref_frame_map = map;
	p.ref_frame_coded_width = ws;
	p.ref_frame_coded_height = hs;
	let mut refs = [0xFFu8; 3];
	let mut bias = [0i8; 4];
	for i in 0..3 {
		if let Some(r) = &pic.ref_map[h.ref_slot[i]] {
			refs[i] = entry(&r.slot, false);
		}
		bias[i + 1] = i8::from(h.sign_bias[i + 1]);
	}
	p.frame_refs = refs;
	p.ref_frame_sign_bias = bias;
	p.filter_level = h.filter_level as i8;
	p.sharpness_level = h.sharpness as i8;
	p.wControlInfoFlags =
		pack(&[(b(h.lf_delta_enabled), 1), (b(h.lf_delta_update), 1), (b(pic.use_prev_frame_mvs), 1)])
			as u8;
	p.ref_deltas = pic.ref_deltas;
	p.mode_deltas = pic.mode_deltas;
	p.base_qindex = i16::from(h.base_q);
	p.y_dc_delta_q = h.y_dc_delta;
	p.uv_dc_delta_q = h.uv_dc_delta;
	p.uv_ac_delta_q = h.uv_ac_delta;
	let seg = pic.seg;
	let mut s = SegmentationVP9 {
		wSegmentInfoFlags: pack(&[
			(b(seg.enabled), 1),
			(b(seg.update_map), 1),
			(b(seg.temporal_update), 1),
			(b(seg.abs_delta), 1),
		]) as u8,
		tree_probs: seg.tree_probs,
		pred_probs: if seg.temporal_update { seg.pred_probs } else { [255; 3] },
		feature_data: [[0; 4]; 8],
		feature_mask: [0; 8],
	};
	for i in 0..8 {
		let e = &seg.feature_enabled[i];
		s.feature_mask[i] = pack(&[
			(b(e[SEG_ALT_Q]), 1),
			(b(e[SEG_ALT_LF]), 1),
			(b(e[SEG_REF_FRAME]), 1),
			(b(e[SEG_SKIP]), 1),
		]) as u8;
		s.feature_data[i] = [
			seg.feature_data[i][SEG_ALT_Q],
			seg.feature_data[i][SEG_ALT_LF],
			seg.feature_data[i][SEG_REF_FRAME],
			0,
		];
	}
	p.stVP9Segments = s;
	p.log2_tile_cols = h.log2_tile_cols as u8;
	p.log2_tile_rows = h.log2_tile_rows as u8;
	p.uncompressed_header_size_byte_aligned = pic.uncompressed_header_size() as u16;
	p.first_partition_size = pic.compressed_header_size() as u16;
	p.StatusReportFeedbackNumber = feedback;
	p
}

/// The frame, padded to 128 bytes, and its one slice control.
pub fn vp9_bitstream(pic: &Vp9Picture<'_>) -> (Vec<u8>, SliceShort) {
	let mut data = pic.data.to_vec();
	data.resize(data.len().next_multiple_of(128), 0);
	let slice = SliceShort {
		BSNALunitDataLocation: 0,
		SliceBytesInBuffer: data.len() as u32,
		wBadSliceChopping: 0,
	};
	(data, slice)
}

// ----------------------------------------------------------------- AV1

pub fn av1_picture_params(pic: &Av1Picture<'_>, feedback: u32) -> PicParamsAV1 {
	let (seq, h) = (pic.seq, pic.header);
	let c = &seq.color;
	let b = u32::from;
	let mut p = PicParamsAV1::zeroed();
	p.width = h.frame_width;
	p.height = h.frame_height;
	p.max_width = seq.max_frame_width;
	p.max_height = seq.max_frame_height;
	p.CurrPicTextureIndex = pic.target.index() as u8;
	p.superres_denom = h.superres_denom as u8;
	p.bitdepth = c.bit_depth;
	p.seq_profile = seq.profile;

	let t = &h.tile_info;
	let sb = pic.sb_shift();
	p.tiles_cols = t.cols as u8;
	p.tiles_rows = t.rows as u8;
	p.tiles_context_update_id = t.context_update_tile_id as u16;
	let sbs = |starts: &[u32], i: usize| (starts[i + 1] - starts[i]).div_ceil(1 << sb) as u16;
	let (mut widths, mut heights) = ([0u16; 64], [0u16; 64]);
	for (i, w) in widths.iter_mut().enumerate().take(t.cols as usize) {
		*w = sbs(&t.mi_col_starts, i);
	}
	for (i, hh) in heights.iter_mut().enumerate().take(t.rows as usize) {
		*hh = sbs(&t.mi_row_starts, i);
	}
	p.tiles_widths = widths;
	p.tiles_heights = heights;

	p.CodingParamToolFlags = pack(&[
		(b(seq.use_128x128_superblock), 1),
		(b(seq.enable_intra_edge_filter), 1),
		(b(seq.enable_interintra_compound), 1),
		(b(seq.enable_masked_compound), 1),
		(b(h.allow_warped_motion), 1),
		(b(seq.enable_dual_filter), 1),
		(b(seq.enable_jnt_comp), 1),
		(b(h.allow_screen_content_tools), 1),
		(b(h.force_integer_mv || matches!(h.frame_type, FrameType::Key | FrameType::IntraOnly)), 1),
		(b(seq.enable_cdef), 1),
		(b(seq.enable_restoration), 1),
		(b(seq.film_grain_params_present), 1),
		(b(h.allow_intrabc), 1),
		(b(h.allow_high_precision_mv), 1),
		(b(h.is_motion_mode_switchable), 1),
		(b(seq.enable_filter_intra), 1),
		(b(h.disable_frame_end_update_cdf), 1),
		(b(h.disable_cdf_update), 1),
		(b(h.reference_select), 1),
		(b(h.skip_mode_present), 1),
		(b(h.reduced_tx_set), 1),
		(b(h.use_superres), 1),
		(u32::from(h.tx_mode), 2),
		(b(h.use_ref_frame_mvs), 1),
		(b(seq.enable_ref_frame_mvs), 1),
		(1, 1), // reference_frame_update
	]);
	p.FormatAndPictureInfoFlags = pack(&[
		(h.frame_type as u32, 2),
		(b(h.show_frame), 1),
		(b(h.showable_frame), 1),
		(b(c.subsampling_x), 1),
		(b(c.subsampling_y), 1),
		(b(c.mono_chrome), 1),
	]) as u8;
	p.primary_ref_frame = h.primary_ref_frame;
	p.order_hint = h.order_hint as u8;
	p.order_hint_bits = if seq.enable_order_hint { seq.order_hint_bits as u8 } else { 0 };

	let mut frame_refs = [PicEntryAV1 {
		width: 0,
		height: 0,
		wmmat: [0; 6],
		GlobalMotionFlags: 0,
		Index: 0xFF,
		Reserved16Bits: 0,
	}; 7];
	for (i, e) in frame_refs.iter_mut().enumerate() {
		let idx = usize::from(h.ref_frame_idx[i]);
		let gm = &h.global_motion[1 + i];
		e.width = pic.ref_info[idx].upscaled_width;
		e.height = pic.ref_info[idx].frame_height;
		e.Index = if pic.refs[idx].is_some() { idx as u8 } else { 0xFF };
		e.wmmat = gm.params;
		e.GlobalMotionFlags = pack(&[(b(gm.invalid), 1), (u32::from(gm.kind), 2)]) as u8;
	}
	p.frame_refs = frame_refs;
	let mut map = [0xFFu8; 8];
	for (d, r) in map.iter_mut().zip(pic.refs) {
		if let Some(r) = r {
			*d = r.slot.index() as u8;
		}
	}
	p.RefFrameMapTextureIndex = map;

	p.lf_filter_level = [h.loop_filter_level[0], h.loop_filter_level[1]];
	p.lf_filter_level_u = h.loop_filter_level[2];
	p.lf_filter_level_v = h.loop_filter_level[3];
	p.lf_sharpness_level = h.loop_filter_sharpness;
	p.lf_ControlFlags = pack(&[
		(b(h.loop_filter_delta_enabled), 1),
		(b(h.loop_filter_delta_update), 1),
		(b(h.delta_lf_multi), 1),
		(b(h.delta_lf_present), 1),
	]) as u8;
	p.lf_ref_deltas = h.loop_filter_ref_deltas;
	p.lf_mode_deltas = h.loop_filter_mode_deltas;
	p.lf_delta_lf_res = h.delta_lf_res;
	p.lf_frame_restoration_type = h.lr_type;
	p.lf_log2_restoration_unit_size = if h.lr_type.iter().any(|&t| t != 0) {
		let luma = 6 + u16::from(h.lr_unit_shift);
		let chroma = luma - u16::from(h.lr_uv_shift);
		[luma, chroma, chroma]
	} else {
		[8; 3]
	};

	p.q_ControlFlags = pack(&[(b(h.delta_q_present), 1), (u32::from(h.delta_q_res), 2)]) as u8;
	p.q_base_qindex = h.base_q_idx;
	p.q_y_dc_delta_q = h.delta_q_y_dc;
	p.q_u_dc_delta_q = h.delta_q_u_dc;
	p.q_v_dc_delta_q = h.delta_q_v_dc;
	p.q_u_ac_delta_q = h.delta_q_u_ac;
	p.q_v_ac_delta_q = h.delta_q_v_ac;
	let qm = |v: u8| if h.using_qmatrix { v } else { 0xFF };
	p.q_qm_y = qm(h.qm_y);
	p.q_qm_u = qm(h.qm_u);
	p.q_qm_v = qm(h.qm_v);

	p.cdef_ControlFlags =
		pack(&[(u32::from(h.cdef_damping_minus_3), 2), (u32::from(h.cdef_bits), 2)]) as u8;
	let (mut ys, mut uvs) = ([0u8; 8], [0u8; 8]);
	for i in 0..8 {
		ys[i] = h.cdef_y_pri_strength[i] | (h.cdef_y_sec_strength[i] << 6);
		uvs[i] = h.cdef_uv_pri_strength[i] | (h.cdef_uv_sec_strength[i] << 6);
	}
	p.cdef_y_strengths = ys;
	p.cdef_uv_strengths = uvs;
	p.interp_filter = h.interpolation_filter;

	let seg = &h.segmentation;
	p.seg_ControlFlags = pack(&[
		(b(seg.enabled), 1),
		(b(seg.update_map), 1),
		(b(seg.update_data), 1),
		(b(seg.temporal_update), 1),
	]) as u8;
	let mut mask = [0u8; 8];
	for (m, e) in mask.iter_mut().zip(&seg.feature_enabled) {
		*m = e.iter().enumerate().fold(0, |acc, (j, &on)| acc | (u8::from(on) << j));
	}
	p.seg_feature_mask = mask;
	p.seg_feature_data = seg.feature_data;

	let fg = &h.film_grain;
	if fg.apply_grain && seq.film_grain_params_present {
		p.fg_ControlFlags = pack(&[
			(1, 1),
			(u32::from(fg.grain_scaling_minus_8), 2),
			(b(fg.chroma_scaling_from_luma), 1),
			(u32::from(fg.ar_coeff_lag), 2),
			(u32::from(fg.ar_coeff_shift_minus_6), 2),
			(u32::from(fg.grain_scale_shift), 2),
			(b(fg.overlap_flag), 1),
			(b(fg.clip_to_restricted_range), 1),
			(b(c.matrix_coefficients == 0), 1),
		]) as u16;
		p.fg_grain_seed = fg.grain_seed;
		let points = |v: &[u8], s: &[u8], out: &mut [[u8; 2]]| {
			for ((o, &v), &s) in out.iter_mut().zip(v).zip(s) {
				*o = [v, s];
			}
		};
		let (mut y, mut cb, mut cr) = ([[0u8; 2]; 14], [[0u8; 2]; 10], [[0u8; 2]; 10]);
		points(&fg.point_y_value, &fg.point_y_scaling, &mut y);
		points(&fg.point_cb_value, &fg.point_cb_scaling, &mut cb);
		points(&fg.point_cr_value, &fg.point_cr_scaling, &mut cr);
		p.fg_scaling_points_y = y;
		p.fg_scaling_points_cb = cb;
		p.fg_scaling_points_cr = cr;
		p.fg_num_y_points = fg.num_y_points;
		p.fg_num_cb_points = fg.num_cb_points;
		p.fg_num_cr_points = fg.num_cr_points;
		// `ar_coeffs_*_plus_128`.
		let plus128 = |v: i8| (i16::from(v) + 128) as u8;
		p.fg_ar_coeffs_y = fg.ar_coeffs_y.map(plus128);
		p.fg_ar_coeffs_cb = fg.ar_coeffs_cb.map(plus128);
		p.fg_ar_coeffs_cr = fg.ar_coeffs_cr.map(plus128);
		p.fg_cb_mult = fg.cb_mult;
		p.fg_cb_luma_mult = fg.cb_luma_mult;
		p.fg_cr_mult = fg.cr_mult;
		p.fg_cr_luma_mult = fg.cr_luma_mult;
		p.fg_cb_offset = fg.cb_offset as i16;
		p.fg_cr_offset = fg.cr_offset as i16;
	}
	p.StatusReportFeedbackNumber = feedback;
	p
}

/// The temporal unit, padded to 128 bytes, and one tile control per tile.
pub fn av1_bitstream(pic: &Av1Picture<'_>) -> (Vec<u8>, Vec<TileAV1>) {
	let mut data = pic.data.to_vec();
	data.resize(data.len().next_multiple_of(128), 0);
	let tiles = pic
		.tiles
		.iter()
		.map(|t| TileAV1 {
			DataOffset: t.offset as u32,
			DataSize: t.size as u32,
			row: t.row as u16,
			column: t.col as u16,
			Reserved16Bits: 0,
			anchor_frame: 0xFF,
			Reserved8Bits: 0,
		})
		.collect();
	(data, tiles)
}

/// Bytes of an array of structures.
pub fn bytes_of_slice<T: Pod>(v: &[T]) -> Vec<u8> {
	v.iter().flat_map(|x| x.bytes().to_vec()).collect()
}

/// Checks every field offset against mingw-w64's `dxva.h` with
/// `_Static_assert` (skipped without x86_64-w64-mingw32-gcc).
#[cfg(test)]
mod layout {
	use std::mem::{offset_of, size_of};
	use std::process::Command;

	use super::*;

	macro_rules! checks {
		($c:ident; $($ty:ident as $cty:literal { $($field:ident $(as $cfield:literal)?),* })*) => {
			$(
				$c += &format!("_Static_assert(sizeof({}) == {}, \"{} size\");\n", $cty, size_of::<$ty>(), $cty);
				$(
					let cf = checks!(@name $field $($cfield)?);
					$c += &format!(
						"_Static_assert(offsetof({}, {}) == {}, \"{}.{}\");\n",
						$cty, cf, offset_of!($ty, $field), $cty, cf
					);
				)*
			)*
		};
		(@name $field:ident $cfield:literal) => { $cfield };
		(@name $field:ident) => { stringify!($field) };
	}

	#[test]
	fn matches_dxva_h() {
		let gcc = "x86_64-w64-mingw32-gcc";
		if Command::new(gcc).arg("--version").output().is_err() {
			eprintln!("{gcc} not installed; DXVA layout not checked");
			return;
		}
		let mut c = String::from("#include <windows.h>\n#include <stddef.h>\n#include <dxva.h>\n");
		checks! { c;
			PicParamsHEVC as "DXVA_PicParams_HEVC" {
				PicWidthInMinCbsY, wFormatAndSequenceInfoFlags, CurrPic, sps_max_dec_pic_buffering_minus1,
				init_qp_minus26, ucNumDeltaPocsOfRefRpsIdx, wNumBitsForShortTermRPSInSlice,
				dwCodingParamToolFlags, dwCodingSettingPicturePropertyFlags, pps_cb_qp_offset,
				num_tile_columns_minus1, column_width_minus1, row_height_minus1, diff_cu_qp_delta_depth,
				log2_parallel_merge_level_minus2, CurrPicOrderCntVal, RefPicList, PicOrderCntValList,
				RefPicSetStCurrBefore, RefPicSetStCurrAfter, RefPicSetLtCurr, StatusReportFeedbackNumber
			}
			QmatrixHEVC as "DXVA_Qmatrix_HEVC" {
				ucScalingLists0, ucScalingLists1, ucScalingLists2, ucScalingLists3,
				ucScalingListDCCoefSizeID2, ucScalingListDCCoefSizeID3
			}
			SliceShort as "DXVA_Slice_HEVC_Short" { BSNALunitDataLocation, SliceBytesInBuffer, wBadSliceChopping }
			SliceShort as "DXVA_Slice_VPx_Short" { BSNALunitDataLocation, SliceBytesInBuffer, wBadSliceChopping }
			SegmentationVP9 as "DXVA_segmentation_VP9" { wSegmentInfoFlags, tree_probs, pred_probs, feature_data, feature_mask }
			PicParamsVP9 as "DXVA_PicParams_VP9" {
				CurrPic, profile, wFormatAndPictureInfoFlags, width, height, BitDepthMinus8Luma, interp_filter,
				ref_frame_map, ref_frame_coded_width, ref_frame_coded_height, frame_refs, ref_frame_sign_bias,
				filter_level, sharpness_level, wControlInfoFlags, ref_deltas, mode_deltas, base_qindex,
				y_dc_delta_q, uv_ac_delta_q, stVP9Segments, log2_tile_cols, log2_tile_rows,
				uncompressed_header_size_byte_aligned, first_partition_size, Reserved32Bits,
				StatusReportFeedbackNumber
			}
			PicEntryAV1 as "DXVA_PicEntry_AV1" { width, height, wmmat, GlobalMotionFlags, Index }
			PicParamsAV1 as "DXVA_PicParams_AV1" {
				width, max_height, CurrPicTextureIndex, seq_profile, tiles_cols as "tiles.cols",
				tiles_context_update_id as "tiles.context_update_id", tiles_widths as "tiles.widths",
				tiles_heights as "tiles.heights", CodingParamToolFlags as "coding",
				FormatAndPictureInfoFlags as "format", primary_ref_frame, order_hint_bits, frame_refs,
				RefFrameMapTextureIndex, lf_filter_level as "loop_filter.filter_level",
				lf_sharpness_level as "loop_filter.sharpness_level", lf_ControlFlags as "loop_filter.ControlFlags",
				lf_ref_deltas as "loop_filter.ref_deltas", lf_delta_lf_res as "loop_filter.delta_lf_res",
				lf_frame_restoration_type as "loop_filter.frame_restoration_type",
				lf_log2_restoration_unit_size as "loop_filter.log2_restoration_unit_size",
				q_ControlFlags as "quantization.ControlFlags", q_base_qindex as "quantization.base_qindex",
				q_v_dc_delta_q as "quantization.v_dc_delta_q", q_qm_v as "quantization.qm_v",
				cdef_ControlFlags as "cdef.ControlFlags", cdef_y_strengths as "cdef.y_strengths",
				cdef_uv_strengths as "cdef.uv_strengths", interp_filter,
				seg_ControlFlags as "segmentation.ControlFlags", seg_feature_mask as "segmentation.feature_mask",
				seg_feature_data as "segmentation.feature_data", fg_ControlFlags as "film_grain.ControlFlags",
				fg_grain_seed as "film_grain.grain_seed", fg_scaling_points_y as "film_grain.scaling_points_y",
				fg_num_y_points as "film_grain.num_y_points", fg_num_cr_points as "film_grain.num_cr_points",
				fg_ar_coeffs_y as "film_grain.ar_coeffs_y", fg_ar_coeffs_cr as "film_grain.ar_coeffs_cr",
				fg_cb_mult as "film_grain.cb_mult", fg_cb_offset as "film_grain.cb_offset",
				fg_cr_offset as "film_grain.cr_offset", Reserved32Bits, StatusReportFeedbackNumber
			}
			TileAV1 as "DXVA_Tile_AV1" { DataOffset, DataSize, row, column, anchor_frame }
		}
		let dir = std::env::temp_dir().join(format!("rmp-dxva-layout-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		let src = dir.join("layout.c");
		std::fs::write(&src, &c).unwrap();
		let out = Command::new(gcc).arg("-fsyntax-only").arg(&src).output().unwrap();
		let _ = std::fs::remove_dir_all(&dir);
		assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
	}

	#[test]
	fn pack_and_entries() {
		assert_eq!(pack(&[(3, 2), (1, 1)]), 7);
		assert_eq!(pack(&[(5, 2)]), 1);
	}
}
