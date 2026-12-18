//! HEVC, VP9 and AV1 over VAAPI: the VA parameter buffers that
//! [`rmp::hw::hevc`], [`rmp::hw::vp9`] and [`rmp::hw::av1`] describe.
//!
//! FFmpeg: `vaapi_hevc.c`, `vaapi_vp9.c`, `vaapi_av1.c`. Field by field
//! the same values, from RMP's own parsers.

use std::sync::Arc;

use rmp::hw::accel::{AccelSequence, AccelSession};
use rmp::hw::av1::{Av1Accel, Av1Picture};
use rmp::hw::hevc::{HevcAccel, HevcPicture};
use rmp::hw::vp9::{Vp9Accel, Vp9Picture};
use rmp::hw::{GpuTexture, HwBackend, HwCodec, Slot, SurfaceFormat};
use rmp::{Message, Result};

use super::ffi::*;
use super::{Session, VaapiDevice, unsupported};

/// VA profiles for a VP9 `profile` (4:2:0 only: 0 and 2).
pub(super) fn vp9_profiles(profile: u32) -> &'static [VAProfile] {
	match profile {
		0 => &[VAProfileVP9Profile0],
		2 => &[VAProfileVP9Profile2],
		_ => &[],
	}
}

/// VA profiles for an AV1 `seq_profile`.
pub(super) fn av1_profiles(profile: u32) -> &'static [VAProfile] {
	match profile {
		0 => &[VAProfileAV1Profile0],
		1 => &[VAProfileAV1Profile1],
		_ => &[],
	}
}

/// VA profiles for an HEVC sequence (Main Still Picture decodes as Main).
fn hevc_profiles(profile: u32, bit_depth: u8) -> &'static [VAProfile] {
	match (profile, bit_depth) {
		(1 | 3, 8) => &[VAProfileHEVCMain, VAProfileHEVCMain10],
		(2, 8) => &[VAProfileHEVCMain10, VAProfileHEVCMain],
		(2, 10) => &[VAProfileHEVCMain10],
		_ => &[],
	}
}

impl VaapiDevice {
	/// The VA profile that decodes `seq` (HEVC, VP9, AV1).
	pub(super) fn sequence_profile(&self, seq: &AccelSequence) -> Result<VAProfile> {
		let wanted = match seq.codec {
			HwCodec::Hevc => hevc_profiles(seq.profile, seq.bit_depth),
			HwCodec::Vp9 => vp9_profiles(seq.profile),
			HwCodec::Av1 => av1_profiles(seq.profile),
			c => return Err(unsupported(format!("vaapi: {} has no sequence profile", c.id()))),
		};
		let what = format!("{} profile {} at {} bits", seq.codec.id(), seq.profile, seq.bit_depth);
		if wanted.is_empty() || seq.chroma != rmp::hw::ChromaFormat::Yuv420 {
			return Err(unsupported(format!("{what} has no VA profile")));
		}
		self.check_profile(wanted, &what, u32::from(seq.bit_depth), seq.coded_width, seq.coded_height)
	}
}

/// The VAAPI backend for the [`AccelSession`] front ends.
pub(super) struct VaAccel {
	device: VaapiDevice,
	session: Option<Session>,
}

impl VaAccel {
	pub(super) fn new(device: VaapiDevice) -> Self {
		Self { device, session: None }
	}

	fn session(&self) -> Result<&Session> {
		self.session.as_ref().ok_or(Message::Codec("vaapi decode before configure"))
	}
}

impl AccelSession for VaAccel {
	fn backend(&self) -> HwBackend {
		HwBackend::Vaapi
	}

	fn probe(&self, seq: &AccelSequence) -> Result<()> {
		self.device.sequence_profile(seq).map(|_| ())
	}

	fn configure(&mut self, seq: &AccelSequence) -> Result<()> {
		self.session = None;
		let profile = self.device.sequence_profile(seq)?;
		self.session = Some(Session::create(
			&self.device.display,
			profile,
			u32::from(seq.bit_depth),
			(seq.coded_width, seq.coded_height),
			seq.surfaces,
			seq.crop,
		)?);
		Ok(())
	}

	fn export(&mut self, slot: &Slot, crop: [u32; 4]) -> Result<Arc<dyn GpuTexture>> {
		self.session()?.export(slot, crop)
	}

	/// VA applies AV1 film grain into `current_display_picture`, keeping
	/// the reference surface grain-free.
	fn separate_film_grain_output(&self) -> bool {
		true
	}

	fn surface_format(&self) -> SurfaceFormat {
		self.session.as_ref().map_or(SurfaceFormat::Nv12, |s| s.surfaces.format)
	}
}

// ---------------------------------------------------------------- HEVC

impl HevcAccel for VaAccel {
	fn decode_hevc(&mut self, pic: &HevcPicture<'_>) -> Result<()> {
		let session = self.session()?;
		let params = hevc_picture_params(pic, |slot| session.surface(slot));
		let iq = hevc_iq_matrix(pic);
		let mut render = session.picture();
		render.add_one(VAPictureParameterBufferType, &params)?;
		if pic.scaling.is_some() {
			render.add_one(VAIQMatrixBufferType, &iq)?;
		}
		for (i, s) in pic.slices.iter().enumerate() {
			let sp = hevc_slice_params(pic, i);
			render.add_one(VASliceParameterBufferType, &sp)?;
			render.add(VASliceDataBufferType, s.nal)?;
		}
		render.submit(session.surface(pic.target))
	}
}

pub(super) fn hevc_picture_params(
	pic: &HevcPicture<'_>,
	surface: impl Fn(&Slot) -> VASurfaceID,
) -> VAPictureParameterBufferHEVC {
	let (sps, pps) = (pic.sps, pic.pps);
	let b = u32::from;
	let mut p = VAPictureParameterBufferHEVC::zeroed();
	p.CurrPic = VAPictureHEVC {
		picture_id: surface(pic.target),
		pic_order_cnt: pic.poc,
		flags: 0,
		va_reserved: [0; 4],
	};
	p.ReferenceFrames = [VAPictureHEVC::INVALID; 15];
	for (i, (dst, r)) in p.ReferenceFrames.iter_mut().zip(pic.refs).enumerate() {
		let Some(slot) = &r.slot else { continue };
		let mut flags = 0;
		if r.long_term {
			flags |= VA_PICTURE_HEVC_LONG_TERM_REFERENCE;
		}
		if pic.st_curr_before.contains(&i) {
			flags |= VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE;
		} else if pic.st_curr_after.contains(&i) {
			flags |= VA_PICTURE_HEVC_RPS_ST_CURR_AFTER;
		} else if pic.lt_curr.contains(&i) {
			flags |= VA_PICTURE_HEVC_RPS_LT_CURR;
		}
		*dst =
			VAPictureHEVC { picture_id: surface(slot), pic_order_cnt: r.poc, flags, va_reserved: [0; 4] };
	}
	p.pic_width_in_luma_samples = sps.width as u16;
	p.pic_height_in_luma_samples = sps.height as u16;
	p.pic_fields = pack(&[
		(sps.chroma_format_idc, 2),
		(0, 1), // separate_colour_plane_flag: refused by probe_sps
		(b(sps.pcm_enabled), 1),
		(b(sps.scaling_list.is_some() || pps.scaling_list.is_some() || pic.scaling.is_some()), 1),
		(b(pps.transform_skip_enabled), 1),
		(b(sps.amp_enabled), 1),
		(b(sps.strong_intra_smoothing), 1),
		(b(pps.sign_data_hiding), 1),
		(b(pps.constrained_intra_pred), 1),
		(b(pps.cu_qp_delta_enabled), 1),
		(b(pps.weighted_pred), 1),
		(b(pps.weighted_bipred), 1),
		(b(pps.transquant_bypass_enabled), 1),
		(b(pps.tiles_enabled), 1),
		(b(pps.entropy_coding_sync), 1),
		(b(pps.loop_filter_across_slices), 1),
		(b(pps.loop_filter_across_tiles), 1),
		(b(sps.pcm_loop_filter_disabled), 1),
		(b(sps.max_num_reorder == 0), 1), // NoPicReorderingFlag
		(0, 1),                           // NoBiPredFlag
	]);
	p.sps_max_dec_pic_buffering_minus1 = sps.max_dec_pic_buffering.saturating_sub(1) as u8;
	p.bit_depth_luma_minus8 = (sps.bit_depth - 8) as u8;
	p.bit_depth_chroma_minus8 = (sps.bit_depth - 8) as u8;
	if sps.pcm_enabled {
		p.pcm_sample_bit_depth_luma_minus1 = sps.pcm_bit_depth.saturating_sub(1) as u8;
		p.pcm_sample_bit_depth_chroma_minus1 = sps.pcm_bit_depth_chroma.saturating_sub(1) as u8;
		p.log2_min_pcm_luma_coding_block_size_minus3 = sps.log2_min_pcm_cb_size.saturating_sub(3) as u8;
		p.log2_diff_max_min_pcm_luma_coding_block_size =
			sps.log2_max_pcm_cb_size.saturating_sub(sps.log2_min_pcm_cb_size) as u8;
	}
	p.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb_size - 3) as u8;
	p.log2_diff_max_min_luma_coding_block_size = (sps.log2_ctb_size - sps.log2_min_cb_size) as u8;
	p.log2_min_transform_block_size_minus2 = (sps.log2_min_tb_size - 2) as u8;
	p.log2_diff_max_min_transform_block_size = (sps.log2_max_tb_size - sps.log2_min_tb_size) as u8;
	p.max_transform_hierarchy_depth_intra = sps.max_transform_hierarchy_depth_intra as u8;
	p.max_transform_hierarchy_depth_inter = sps.max_transform_hierarchy_depth_inter as u8;
	p.init_qp_minus26 = (pps.init_qp - 26) as i8;
	p.diff_cu_qp_delta_depth = pps.diff_cu_qp_delta_depth as u8;
	p.pps_cb_qp_offset = pps.cb_qp_offset as i8;
	p.pps_cr_qp_offset = pps.cr_qp_offset as i8;
	p.log2_parallel_merge_level_minus2 = pps.log2_parallel_merge_level.saturating_sub(2) as u8;
	if pps.tiles_enabled {
		p.num_tile_columns_minus1 = pic.tile_columns.len().saturating_sub(1) as u8;
		p.num_tile_rows_minus1 = pic.tile_rows.len().saturating_sub(1) as u8;
		for (d, &w) in p.column_width_minus1.iter_mut().zip(pic.tile_columns) {
			*d = w.saturating_sub(1) as u16;
		}
		for (d, &h) in p.row_height_minus1.iter_mut().zip(pic.tile_rows) {
			*d = h.saturating_sub(1) as u16;
		}
	}
	p.slice_parsing_fields = pack(&[
		(b(pps.lists_modification_present), 1),
		(b(sps.long_term_refs_present), 1),
		(b(sps.temporal_mvp_enabled), 1),
		(b(pps.cabac_init_present), 1),
		(b(pps.output_flag_present), 1),
		(b(pps.dependent_slice_segments_enabled), 1),
		(b(pps.slice_chroma_qp_offsets_present), 1),
		(b(sps.sao_enabled), 1),
		(b(pps.deblocking_override_enabled), 1),
		(b(pps.deblocking_disabled), 1),
		(b(pps.slice_header_extension_present), 1),
		(b(pic.irap()), 1),
		(b(pic.idr()), 1),
		(b(pic.intra()), 1),
	]);
	p.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
	p.num_short_term_ref_pic_sets = sps.short_term_rps.len() as u8;
	p.num_long_term_ref_pic_sps = sps.lt_ref_pic_poc_lsb.len() as u8;
	p.num_ref_idx_l0_default_active_minus1 = pps.num_ref_idx_l0_default.saturating_sub(1) as u8;
	p.num_ref_idx_l1_default_active_minus1 = pps.num_ref_idx_l1_default.saturating_sub(1) as u8;
	p.pps_beta_offset_div2 = (pps.beta_offset / 2) as i8;
	p.pps_tc_offset_div2 = (pps.tc_offset / 2) as i8;
	p.num_extra_slice_header_bits = pps.num_extra_slice_header_bits as u8;
	p.st_rps_bits = pic.first_header().st_rps_bits;
	p
}

pub(super) fn hevc_iq_matrix(pic: &HevcPicture<'_>) -> VAIQMatrixBufferHEVC {
	let s = pic.scaling_lists_diagonal();
	VAIQMatrixBufferHEVC {
		ScalingList4x4: s.l4,
		ScalingList8x8: s.l8,
		ScalingList16x16: s.l16,
		ScalingList32x32: s.l32,
		ScalingListDC16x16: s.dc16,
		ScalingListDC32x32: s.dc32,
		va_reserved: [0; 4],
	}
}

pub(super) fn hevc_slice_params(pic: &HevcPicture<'_>, index: usize) -> VASliceParameterBufferHEVC {
	use rmp::codecs::hevc::slice::SliceType;
	let s = &pic.slices[index];
	let h = s.header;
	let b = u32::from;
	let mut sp = VASliceParameterBufferHEVC::zeroed();
	sp.slice_data_size = s.nal.len() as u32;
	sp.slice_data_offset = 0;
	sp.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
	// Offset in the RBSP; drivers add `slice_data_num_emu_prevn_bytes`.
	sp.slice_data_byte_offset = h.data_offset as u32;
	sp.slice_data_num_emu_prevn_bytes = s.header_emulation_bytes as u16;
	sp.slice_segment_address = h.segment_address;
	sp.RefPicList = [[0xFF; 15]; 2];
	for (list, dst) in sp.RefPicList.iter_mut().enumerate() {
		for (d, &r) in dst.iter_mut().zip(&s.ref_lists[list]) {
			if pic.refs[r].slot.is_some() {
				*d = r as u8;
			}
		}
	}
	sp.LongSliceFlags = pack(&[
		(b(index + 1 == pic.slices.len()), 1),
		(b(h.dependent), 1),
		(h.slice_type as u32, 2),
		(0, 2), // colour_plane_id
		(b(h.sao_luma), 1),
		(b(h.sao_chroma), 1),
		(b(h.mvd_l1_zero), 1),
		(b(h.cabac_init), 1),
		(b(h.temporal_mvp_enabled), 1),
		(b(h.deblocking_disabled), 1),
		(b(h.collocated_from_l0), 1),
		(b(h.loop_filter_across_slices), 1),
	]);
	sp.collocated_ref_idx = if h.temporal_mvp_enabled { h.collocated_ref_idx as u8 } else { 0xFF };
	let nb = |l: usize| {
		if h.slice_type == SliceType::I || (l == 1 && h.slice_type == SliceType::P) {
			0
		} else {
			h.num_ref_idx[l]
		}
	};
	sp.num_ref_idx_l0_active_minus1 = nb(0).saturating_sub(1) as u8;
	sp.num_ref_idx_l1_active_minus1 = nb(1).saturating_sub(1) as u8;
	sp.slice_qp_delta = (h.slice_qp - pic.pps.init_qp) as i8;
	sp.slice_cb_qp_offset = h.cb_qp_offset as i8;
	sp.slice_cr_qp_offset = h.cr_qp_offset as i8;
	sp.slice_beta_offset_div2 = (h.beta_offset / 2) as i8;
	sp.slice_tc_offset_div2 = (h.tc_offset / 2) as i8;
	sp.five_minus_max_num_merge_cand = 5u32.saturating_sub(h.max_num_merge_cand) as u8;
	sp.num_entry_point_offsets = h.entry_points.len() as u16;
	if let Some(w) = &h.weights {
		// Offsets in 8-bit units, weights as deltas from 1 << denom
		// (FFmpeg's `fill_pred_weight_table`).
		let shift = pic.sps.bit_depth - 8;
		sp.luma_log2_weight_denom = w.luma_log2_denom as u8;
		sp.delta_chroma_log2_weight_denom =
			(w.chroma_log2_denom as i32 - w.luma_log2_denom as i32) as i8;
		for list in 0..2 {
			let (dlw, lo, dcw, co) = if list == 0 {
				(
					&mut sp.delta_luma_weight_l0,
					&mut sp.luma_offset_l0,
					&mut sp.delta_chroma_weight_l0,
					&mut sp.ChromaOffsetL0,
				)
			} else {
				(
					&mut sp.delta_luma_weight_l1,
					&mut sp.luma_offset_l1,
					&mut sp.delta_chroma_weight_l1,
					&mut sp.ChromaOffsetL1,
				)
			};
			for i in 0..(nb(list) as usize).min(15) {
				let wt = &w.l[list][i];
				dlw[i] = (wt.luma_weight - (1 << w.luma_log2_denom)) as i8;
				lo[i] = (wt.luma_offset >> shift) as i8;
				for c in 0..2 {
					dcw[i][c] = (wt.chroma_weight[c] - (1 << w.chroma_log2_denom)) as i8;
					co[i][c] = (wt.chroma_offset[c] >> shift) as i8;
				}
			}
		}
	}
	sp
}

// ----------------------------------------------------------------- VP9

impl Vp9Accel for VaAccel {
	fn decode_vp9(&mut self, pic: &Vp9Picture<'_>) -> Result<()> {
		let session = self.session()?;
		let params = vp9_picture_params(pic, |slot| session.surface(slot));
		let sp = vp9_slice_params(pic);
		let mut render = session.picture();
		render.add_one(VAPictureParameterBufferType, &params)?;
		render.add_one(VASliceParameterBufferType, &sp)?;
		render.add(VASliceDataBufferType, pic.data)?;
		render.submit(session.surface(pic.target))
	}
}

pub(super) fn vp9_picture_params(
	pic: &Vp9Picture<'_>,
	surface: impl Fn(&Slot) -> VASurfaceID,
) -> VADecPictureParameterBufferVP9 {
	let h = pic.header;
	let b = u32::from;
	let mut p = VADecPictureParameterBufferVP9::zeroed();
	p.frame_width = h.width as u16;
	p.frame_height = h.height as u16;
	for (d, r) in p.reference_frames.iter_mut().zip(pic.ref_map) {
		*d = r.as_ref().map_or(VA_INVALID_SURFACE, |r| surface(&r.slot));
	}
	let intra = h.key_frame || h.intra_only;
	let slot = |i: usize| if intra { 0 } else { h.ref_slot[i] as u32 };
	p.pic_fields = pack(&[
		(b(h.color.ss_x), 1),
		(b(h.color.ss_y), 1),
		(b(!h.key_frame), 1),
		(b(h.show_frame), 1),
		(b(h.error_resilient), 1),
		(b(h.intra_only), 1),
		(b(h.allow_hp), 1),
		(u32::from(h.interp_filter), 3),
		(b(h.parallel_mode), 1),
		(u32::from(h.reset_context), 2),
		(b(h.refresh_context), 1),
		(h.context_idx as u32, 2),
		(b(pic.seg.enabled), 1),
		(b(pic.seg.temporal_update), 1),
		(b(pic.seg.update_map), 1),
		(slot(0), 3),
		(b(h.sign_bias[1]), 1),
		(slot(1), 3),
		(b(h.sign_bias[2]), 1),
		(slot(2), 3),
		(b(h.sign_bias[3]), 1),
		(b(h.lossless), 1),
	]);
	p.filter_level = h.filter_level;
	p.sharpness_level = h.sharpness;
	p.log2_tile_rows = h.log2_tile_rows as u8;
	p.log2_tile_columns = h.log2_tile_cols as u8;
	p.frame_header_length_in_bytes = pic.uncompressed_header_size() as u8;
	p.first_partition_size = pic.compressed_header_size() as u16;
	p.mb_segment_tree_probs = pic.seg.tree_probs;
	p.segment_pred_probs = if pic.seg.temporal_update { pic.seg.pred_probs } else { [255; 3] };
	p.profile = h.profile;
	p.bit_depth = h.color.bit_depth;
	p
}

pub(super) fn vp9_slice_params(pic: &Vp9Picture<'_>) -> VASliceParameterBufferVP9 {
	let mut sp = VASliceParameterBufferVP9::zeroed();
	sp.slice_data_size = pic.data.len() as u32;
	sp.slice_data_offset = 0;
	sp.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
	for (d, s) in sp.seg_param.iter_mut().zip(&pic.segments) {
		d.segment_flags = pack(&[
			(u32::from(s.reference_enabled), 1),
			(u32::from(s.reference), 2),
			(u32::from(s.skip), 1),
		]) as u16;
		d.filter_level = s.filter_level;
		d.luma_ac_quant_scale = s.luma_ac_quant;
		d.luma_dc_quant_scale = s.luma_dc_quant;
		d.chroma_ac_quant_scale = s.chroma_ac_quant;
		d.chroma_dc_quant_scale = s.chroma_dc_quant;
	}
	sp
}

// ----------------------------------------------------------------- AV1

impl Av1Accel for VaAccel {
	fn decode_av1(&mut self, pic: &Av1Picture<'_>) -> Result<()> {
		let session = self.session()?;
		let params = av1_picture_params(pic, |slot| session.surface(slot));
		let tiles = av1_slice_params(pic);
		let mut render = session.picture();
		render.add_one(VAPictureParameterBufferType, &params)?;
		// One slice parameter per tile, offsets into one data buffer
		// holding the temporal unit.
		render.add(VASliceParameterBufferType, &tiles)?;
		render.add(VASliceDataBufferType, pic.data)?;
		render.submit(session.surface(pic.target))
	}
}

pub(super) fn av1_picture_params(
	pic: &Av1Picture<'_>,
	surface: impl Fn(&Slot) -> VASurfaceID,
) -> VADecPictureParameterBufferAV1 {
	use rmp::codecs::av1_headers::FrameType;
	let (seq, h) = (pic.seq, pic.header);
	let c = &seq.color;
	let b = u32::from;
	let mut p = VADecPictureParameterBufferAV1::zeroed();
	p.profile = seq.profile;
	p.order_hint_bits_minus_1 = seq.order_hint_bits.saturating_sub(1) as u8;
	p.bit_depth_idx = match c.bit_depth {
		10 => 1,
		12 => 2,
		_ => 0,
	};
	p.matrix_coefficients = c.matrix_coefficients;
	p.seq_info_fields = pack(&[
		(b(seq.still_picture), 1),
		(b(seq.use_128x128_superblock), 1),
		(b(seq.enable_filter_intra), 1),
		(b(seq.enable_intra_edge_filter), 1),
		(b(seq.enable_interintra_compound), 1),
		(b(seq.enable_masked_compound), 1),
		(b(seq.enable_dual_filter), 1),
		(b(seq.enable_order_hint), 1),
		(b(seq.enable_jnt_comp), 1),
		(b(seq.enable_cdef), 1),
		(b(c.mono_chrome), 1),
		(b(c.color_range), 1),
		(b(c.subsampling_x), 1),
		(b(c.subsampling_y), 1),
		(b(c.chroma_sample_position != 0), 1),
		(b(seq.film_grain_params_present), 1),
	]);
	p.current_frame = surface(pic.target);
	p.current_display_picture = match pic.film_grain_target {
		Some(g) if h.film_grain.apply_grain => surface(g),
		_ => p.current_frame,
	};
	p.anchor_frames_num = 0;
	p.anchor_frames_list = std::ptr::null_mut();
	p.frame_width_minus1 = (h.frame_width - 1) as u16;
	p.frame_height_minus1 = (h.frame_height - 1) as u16;
	let shown_key = h.frame_type == FrameType::Key && h.show_frame;
	for (d, r) in p.ref_frame_map.iter_mut().zip(pic.refs) {
		*d = match r {
			Some(r) if !shown_key => surface(&r.slot),
			_ => VA_INVALID_SURFACE,
		};
	}
	p.ref_frame_idx = h.ref_frame_idx;
	p.primary_ref_frame = h.primary_ref_frame;
	p.order_hint = h.order_hint as u8;

	let seg = &h.segmentation;
	p.seg_info.segment_info_fields = pack(&[
		(b(seg.enabled), 1),
		(b(seg.update_map), 1),
		(b(seg.temporal_update), 1),
		(b(seg.update_data), 1),
	]);
	if seg.enabled {
		p.seg_info.feature_data = seg.feature_data;
		for (mask, enabled) in p.seg_info.feature_mask.iter_mut().zip(&seg.feature_enabled) {
			*mask = enabled.iter().enumerate().fold(0, |m, (j, &e)| m | (u8::from(e) << j));
		}
	}

	let fg = &h.film_grain;
	if fg.apply_grain && seq.film_grain_params_present {
		let g = &mut p.film_grain_info;
		g.film_grain_info_fields = pack(&[
			(1, 1),
			(b(fg.chroma_scaling_from_luma), 1),
			(u32::from(fg.grain_scaling_minus_8), 2),
			(u32::from(fg.ar_coeff_lag), 2),
			(u32::from(fg.ar_coeff_shift_minus_6), 2),
			(u32::from(fg.grain_scale_shift), 2),
			(b(fg.overlap_flag), 1),
			(b(fg.clip_to_restricted_range), 1),
		]);
		g.grain_seed = fg.grain_seed;
		g.num_y_points = fg.num_y_points;
		g.point_y_value = fg.point_y_value;
		g.point_y_scaling = fg.point_y_scaling;
		g.num_cb_points = fg.num_cb_points;
		g.point_cb_value = fg.point_cb_value;
		g.point_cb_scaling = fg.point_cb_scaling;
		g.num_cr_points = fg.num_cr_points;
		g.point_cr_value = fg.point_cr_value;
		g.point_cr_scaling = fg.point_cr_scaling;
		g.ar_coeffs_y = fg.ar_coeffs_y;
		g.ar_coeffs_cb = fg.ar_coeffs_cb;
		g.ar_coeffs_cr = fg.ar_coeffs_cr;
		g.cb_mult = fg.cb_mult;
		g.cb_luma_mult = fg.cb_luma_mult;
		g.cb_offset = fg.cb_offset;
		g.cr_mult = fg.cr_mult;
		g.cr_luma_mult = fg.cr_luma_mult;
		g.cr_offset = fg.cr_offset;
	}

	let t = &h.tile_info;
	let sb = pic.sb_shift();
	p.tile_cols = t.cols as u8;
	p.tile_rows = t.rows as u8;
	let sbs = |starts: &[u32], i: usize| {
		let mi = starts[i + 1] - starts[i];
		(mi.div_ceil(1 << sb) - 1) as u16
	};
	for i in 0..(t.cols as usize).min(63) {
		p.width_in_sbs_minus_1[i] = sbs(&t.mi_col_starts, i);
	}
	for i in 0..(t.rows as usize).min(63) {
		p.height_in_sbs_minus_1[i] = sbs(&t.mi_row_starts, i);
	}
	p.tile_count_minus_1 = (t.cols * t.rows - 1) as u16;
	p.context_update_tile_id = t.context_update_tile_id as u16;
	p.pic_info_fields = pack(&[
		(h.frame_type as u32, 2),
		(b(h.show_frame), 1),
		(b(h.showable_frame), 1),
		(b(h.error_resilient_mode), 1),
		(b(h.disable_cdf_update), 1),
		(b(h.allow_screen_content_tools), 1),
		(b(h.force_integer_mv), 1),
		(b(h.allow_intrabc), 1),
		(b(h.use_superres), 1),
		(b(h.allow_high_precision_mv), 1),
		(b(h.is_motion_mode_switchable), 1),
		(b(h.use_ref_frame_mvs), 1),
		(b(h.disable_frame_end_update_cdf), 1),
		(b(t.uniform), 1),
		(b(h.allow_warped_motion), 1),
		(0, 1), // large_scale_tile
	]);
	p.superres_scale_denominator = h.superres_denom as u8;
	p.interp_filter = h.interpolation_filter;
	p.filter_level = [h.loop_filter_level[0], h.loop_filter_level[1]];
	p.filter_level_u = h.loop_filter_level[2];
	p.filter_level_v = h.loop_filter_level[3];
	p.loop_filter_info_fields = pack(&[
		(u32::from(h.loop_filter_sharpness), 3),
		(b(h.loop_filter_delta_enabled), 1),
		(b(h.loop_filter_delta_update), 1),
	]) as u8;
	p.ref_deltas = h.loop_filter_ref_deltas;
	p.mode_deltas = h.loop_filter_mode_deltas;
	p.base_qindex = h.base_q_idx;
	p.y_dc_delta_q = h.delta_q_y_dc;
	p.u_dc_delta_q = h.delta_q_u_dc;
	p.u_ac_delta_q = h.delta_q_u_ac;
	p.v_dc_delta_q = h.delta_q_v_dc;
	p.v_ac_delta_q = h.delta_q_v_ac;
	p.qmatrix_fields = pack(&[
		(b(h.using_qmatrix), 1),
		(u32::from(h.qm_y), 4),
		(u32::from(h.qm_u), 4),
		(u32::from(h.qm_v), 4),
	]) as u16;
	p.mode_control_fields = pack(&[
		(b(h.delta_q_present), 1),
		(u32::from(h.delta_q_res), 2),
		(b(h.delta_lf_present), 1),
		(u32::from(h.delta_lf_res), 2),
		(b(h.delta_lf_multi), 1),
		(u32::from(h.tx_mode), 2),
		(b(h.reference_select), 1),
		(b(h.reduced_tx_set), 1),
		(b(h.skip_mode_present), 1),
	]);
	p.cdef_damping_minus_3 = h.cdef_damping_minus_3;
	p.cdef_bits = h.cdef_bits;
	for i in 0..8 {
		p.cdef_y_strengths[i] = (h.cdef_y_pri_strength[i] << 2) | h.cdef_y_sec_strength[i];
		p.cdef_uv_strengths[i] = (h.cdef_uv_pri_strength[i] << 2) | h.cdef_uv_sec_strength[i];
	}
	p.loop_restoration_fields = pack(&[
		(u32::from(h.lr_type[0]), 2),
		(u32::from(h.lr_type[1]), 2),
		(u32::from(h.lr_type[2]), 2),
		(u32::from(h.lr_unit_shift), 2),
		(u32::from(h.lr_uv_shift), 1),
	]) as u16;
	for (d, gm) in p.wm.iter_mut().zip(&h.global_motion[1..]) {
		d.wmtype = i32::from(gm.kind);
		d.wmmat[..6].copy_from_slice(&gm.params);
		d.invalid = u8::from(gm.invalid);
	}
	p
}

pub(super) fn av1_slice_params(pic: &Av1Picture<'_>) -> Vec<VASliceParameterBufferAV1> {
	pic
		.tiles
		.iter()
		.map(|t| {
			let mut sp = VASliceParameterBufferAV1::zeroed();
			sp.slice_data_size = t.size as u32;
			sp.slice_data_offset = t.offset as u32;
			sp.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
			sp.tile_row = t.row as u16;
			sp.tile_column = t.col as u16;
			sp
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn profiles() {
		assert_eq!(hevc_profiles(2, 10), &[VAProfileHEVCMain10]);
		assert_eq!(hevc_profiles(1, 8)[0], VAProfileHEVCMain);
		assert!(hevc_profiles(4, 8).is_empty());
		assert_eq!(vp9_profiles(2), &[VAProfileVP9Profile2]);
		assert!(vp9_profiles(1).is_empty());
		assert_eq!(av1_profiles(0), &[VAProfileAV1Profile0]);
	}

	#[test]
	fn pack_lays_out_bitfields_from_bit_zero() {
		assert_eq!(pack(&[(1, 2), (1, 1), (5, 3)]), 1 | 1 << 2 | 5 << 3);
		// Values wider than their field are cut, not spilled.
		assert_eq!(pack(&[(7, 2), (0, 1)]), 3);
	}
}
