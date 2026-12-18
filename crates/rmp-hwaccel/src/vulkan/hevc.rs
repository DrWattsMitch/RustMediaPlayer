//! HEVC over Vulkan Video (FFmpeg's `vulkan_hevc.c`).
//!
//! RMP doesn't keep the VPS; the one Vulkan needs is rebuilt from what the
//! SPS repeats of it (id, sub-layers, temporal nesting, profile/tier/level).

use ash::vk;
use ash::vk::native::*;
use rmp::Result;
use rmp::codecs::hevc::ps::{Pps, Sps};
use rmp::hw::hevc::{HevcAccel, HevcPicture};

use super::{RefSlot, Std, VkAccel, annex_b, std_bytes};

// SAFETY: plain C data from `vk_video/vulkan_video_codec_h265std*.h`.
unsafe impl Std for StdVideoH265VideoParameterSet {}
unsafe impl Std for StdVideoH265SequenceParameterSet {}
unsafe impl Std for StdVideoH265PictureParameterSet {}
unsafe impl Std for StdVideoH265ScalingLists {}
unsafe impl Std for StdVideoH265ProfileTierLevel {}
unsafe impl Std for StdVideoH265DecPicBufMgr {}
unsafe impl Std for StdVideoH265ShortTermRefPicSet {}
unsafe impl Std for StdVideoH265LongTermRefPicsSps {}
unsafe impl Std for StdVideoDecodeH265PictureInfo {}
unsafe impl Std for StdVideoDecodeH265ReferenceInfo {}

/// `general_level_idc` (30 × level) → `StdVideoH265LevelIdc`.
fn level(level_idc: u8) -> StdVideoH265LevelIdc {
	const LEVELS: [u8; 13] = [30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186];
	LEVELS.iter().position(|&v| v >= level_idc).unwrap_or(LEVELS.len() - 1) as u32
}

/// The parameter sets in Vulkan's form (boxed: they point at each other).
struct Params {
	vps: StdVideoH265VideoParameterSet,
	sps: StdVideoH265SequenceParameterSet,
	pps: StdVideoH265PictureParameterSet,
	ptl: StdVideoH265ProfileTierLevel,
	dpb: StdVideoH265DecPicBufMgr,
	scaling: StdVideoH265ScalingLists,
	st_rps: Vec<StdVideoH265ShortTermRefPicSet>,
	lt: StdVideoH265LongTermRefPicsSps,
}

fn params(pic: &HevcPicture<'_>) -> Box<Params> {
	let (sps, pps): (&Sps, &Pps) = (pic.sps, pic.pps);
	let b = u32::from;
	let mut p = Box::new(Params {
		vps: StdVideoH265VideoParameterSet::zeroed(),
		sps: StdVideoH265SequenceParameterSet::zeroed(),
		pps: StdVideoH265PictureParameterSet::zeroed(),
		ptl: StdVideoH265ProfileTierLevel::zeroed(),
		dpb: StdVideoH265DecPicBufMgr::zeroed(),
		scaling: StdVideoH265ScalingLists::zeroed(),
		st_rps: Vec::with_capacity(sps.short_term_rps.len()),
		lt: StdVideoH265LongTermRefPicsSps::zeroed(),
	});
	p.ptl.flags.set_general_tier_flag(b(sps.tier));
	p.ptl.flags.set_general_progressive_source_flag(1);
	p.ptl.flags.set_general_frame_only_constraint_flag(1);
	p.ptl.general_profile_idc = rmp::hw::hevc::profile_of(sps).min(2);
	p.ptl.general_level_idc = level(sps.level_idc);
	let layers = (sps.max_sub_layers as usize).clamp(1, 7);
	for i in 0..layers {
		p.dpb.max_dec_pic_buffering_minus1[i] = sps.max_dec_pic_buffering.saturating_sub(1) as u8;
		p.dpb.max_num_reorder_pics[i] = sps.max_num_reorder as u8;
		p.dpb.max_latency_increase_plus1[i] = sps.max_latency_increase;
	}
	let s = pic.scaling_lists_diagonal();
	p.scaling.ScalingList4x4 = s.l4;
	p.scaling.ScalingList8x8 = s.l8;
	p.scaling.ScalingList16x16 = s.l16;
	p.scaling.ScalingList32x32 = s.l32;
	p.scaling.ScalingListDCCoef16x16 = s.dc16;
	p.scaling.ScalingListDCCoef32x32 = s.dc32;
	// Short-term RPSs in explicit form (inter RPS prediction resolved).
	for rps in &sps.short_term_rps {
		let mut r = StdVideoH265ShortTermRefPicSet::zeroed();
		let neg = rps.num_negative.min(16);
		let pos = (rps.num_delta_pocs - rps.num_negative).min(16);
		r.num_negative_pics = neg as u8;
		r.num_positive_pics = pos as u8;
		let mut prev = 0;
		for i in 0..neg {
			let d = rps.delta_poc[i];
			r.delta_poc_s0_minus1[i] = (prev - d - 1) as u16;
			r.used_by_curr_pic_s0_flag |= u16::from(rps.used[i]) << i;
			prev = d;
		}
		prev = 0;
		for i in 0..pos {
			let d = rps.delta_poc[neg + i];
			r.delta_poc_s1_minus1[i] = (d - prev - 1) as u16;
			r.used_by_curr_pic_s1_flag |= u16::from(rps.used[neg + i]) << i;
			prev = d;
		}
		p.st_rps.push(r);
	}
	for (i, (&lsb, &used)) in
		sps.lt_ref_pic_poc_lsb.iter().zip(&sps.used_by_curr_pic_lt).take(32).enumerate()
	{
		p.lt.lt_ref_pic_poc_lsb_sps[i] = lsb;
		p.lt.used_by_curr_pic_lt_sps_flag |= u32::from(used) << i;
	}

	let v = &mut p.vps;
	v.flags.set_vps_temporal_id_nesting_flag(b(sps.temporal_id_nesting));
	v.flags.set_vps_sub_layer_ordering_info_present_flag(1);
	v.vps_video_parameter_set_id = sps.vps_id;
	v.vps_max_sub_layers_minus1 = (layers - 1) as u8;

	let scaling = pic.scaling.is_some();
	let q = &mut p.sps;
	q.flags.set_sps_temporal_id_nesting_flag(b(sps.temporal_id_nesting));
	q.flags.set_conformance_window_flag(b(sps.crop.iter().any(|&c| c != 0)));
	q.flags.set_sps_sub_layer_ordering_info_present_flag(1);
	q.flags.set_scaling_list_enabled_flag(b(sps.scaling_list.is_some() || scaling));
	q.flags.set_sps_scaling_list_data_present_flag(b(scaling));
	q.flags.set_amp_enabled_flag(b(sps.amp_enabled));
	q.flags.set_sample_adaptive_offset_enabled_flag(b(sps.sao_enabled));
	q.flags.set_pcm_enabled_flag(b(sps.pcm_enabled));
	q.flags.set_pcm_loop_filter_disabled_flag(b(sps.pcm_loop_filter_disabled));
	q.flags.set_long_term_ref_pics_present_flag(b(sps.long_term_refs_present));
	q.flags.set_sps_temporal_mvp_enabled_flag(b(sps.temporal_mvp_enabled));
	q.flags.set_strong_intra_smoothing_enabled_flag(b(sps.strong_intra_smoothing));
	q.chroma_format_idc = sps.chroma_format_idc;
	q.pic_width_in_luma_samples = sps.width;
	q.pic_height_in_luma_samples = sps.height;
	q.sps_video_parameter_set_id = sps.vps_id;
	q.sps_max_sub_layers_minus1 = (layers - 1) as u8;
	q.sps_seq_parameter_set_id = sps.id as u8;
	q.bit_depth_luma_minus8 = (sps.bit_depth - 8) as u8;
	q.bit_depth_chroma_minus8 = (sps.bit_depth - 8) as u8;
	q.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
	q.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb_size - 3) as u8;
	q.log2_diff_max_min_luma_coding_block_size = (sps.log2_ctb_size - sps.log2_min_cb_size) as u8;
	q.log2_min_luma_transform_block_size_minus2 = (sps.log2_min_tb_size - 2) as u8;
	q.log2_diff_max_min_luma_transform_block_size =
		(sps.log2_max_tb_size - sps.log2_min_tb_size) as u8;
	q.max_transform_hierarchy_depth_inter = sps.max_transform_hierarchy_depth_inter as u8;
	q.max_transform_hierarchy_depth_intra = sps.max_transform_hierarchy_depth_intra as u8;
	q.num_short_term_ref_pic_sets = sps.short_term_rps.len() as u8;
	q.num_long_term_ref_pics_sps = sps.lt_ref_pic_poc_lsb.len() as u8;
	if sps.pcm_enabled {
		q.pcm_sample_bit_depth_luma_minus1 = sps.pcm_bit_depth.saturating_sub(1) as u8;
		q.pcm_sample_bit_depth_chroma_minus1 = sps.pcm_bit_depth_chroma.saturating_sub(1) as u8;
		q.log2_min_pcm_luma_coding_block_size_minus3 = sps.log2_min_pcm_cb_size.saturating_sub(3) as u8;
		q.log2_diff_max_min_pcm_luma_coding_block_size =
			sps.log2_max_pcm_cb_size.saturating_sub(sps.log2_min_pcm_cb_size) as u8;
	}
	// Conformance window in chroma units (4:2:0); RMP keeps luma samples.
	q.conf_win_left_offset = sps.crop[0] / 2;
	q.conf_win_right_offset = sps.crop[1] / 2;
	q.conf_win_top_offset = sps.crop[2] / 2;
	q.conf_win_bottom_offset = sps.crop[3] / 2;

	let r = &mut p.pps;
	r.flags.set_dependent_slice_segments_enabled_flag(b(pps.dependent_slice_segments_enabled));
	r.flags.set_output_flag_present_flag(b(pps.output_flag_present));
	r.flags.set_sign_data_hiding_enabled_flag(b(pps.sign_data_hiding));
	r.flags.set_cabac_init_present_flag(b(pps.cabac_init_present));
	r.flags.set_constrained_intra_pred_flag(b(pps.constrained_intra_pred));
	r.flags.set_transform_skip_enabled_flag(b(pps.transform_skip_enabled));
	r.flags.set_cu_qp_delta_enabled_flag(b(pps.cu_qp_delta_enabled));
	r.flags.set_pps_slice_chroma_qp_offsets_present_flag(b(pps.slice_chroma_qp_offsets_present));
	r.flags.set_weighted_pred_flag(b(pps.weighted_pred));
	r.flags.set_weighted_bipred_flag(b(pps.weighted_bipred));
	r.flags.set_transquant_bypass_enabled_flag(b(pps.transquant_bypass_enabled));
	r.flags.set_tiles_enabled_flag(b(pps.tiles_enabled));
	r.flags.set_entropy_coding_sync_enabled_flag(b(pps.entropy_coding_sync));
	r.flags.set_uniform_spacing_flag(b(pps.uniform_spacing));
	r.flags.set_loop_filter_across_tiles_enabled_flag(b(pps.loop_filter_across_tiles));
	r.flags.set_pps_loop_filter_across_slices_enabled_flag(b(pps.loop_filter_across_slices));
	r.flags.set_deblocking_filter_control_present_flag(1);
	r.flags.set_deblocking_filter_override_enabled_flag(b(pps.deblocking_override_enabled));
	r.flags.set_pps_deblocking_filter_disabled_flag(b(pps.deblocking_disabled));
	r.flags.set_pps_scaling_list_data_present_flag(b(scaling));
	r.flags.set_lists_modification_present_flag(b(pps.lists_modification_present));
	r.flags.set_slice_segment_header_extension_present_flag(b(pps.slice_header_extension_present));
	r.pps_pic_parameter_set_id = pps.id as u8;
	r.pps_seq_parameter_set_id = sps.id as u8;
	r.sps_video_parameter_set_id = sps.vps_id;
	r.num_extra_slice_header_bits = pps.num_extra_slice_header_bits as u8;
	r.num_ref_idx_l0_default_active_minus1 = pps.num_ref_idx_l0_default.saturating_sub(1) as u8;
	r.num_ref_idx_l1_default_active_minus1 = pps.num_ref_idx_l1_default.saturating_sub(1) as u8;
	r.init_qp_minus26 = (pps.init_qp - 26) as i8;
	r.diff_cu_qp_delta_depth = pps.diff_cu_qp_delta_depth as u8;
	r.pps_cb_qp_offset = pps.cb_qp_offset as i8;
	r.pps_cr_qp_offset = pps.cr_qp_offset as i8;
	r.pps_beta_offset_div2 = (pps.beta_offset / 2) as i8;
	r.pps_tc_offset_div2 = (pps.tc_offset / 2) as i8;
	r.log2_parallel_merge_level_minus2 = pps.log2_parallel_merge_level.saturating_sub(2) as u8;
	if pps.tiles_enabled {
		r.num_tile_columns_minus1 = pic.tile_columns.len().saturating_sub(1) as u8;
		r.num_tile_rows_minus1 = pic.tile_rows.len().saturating_sub(1) as u8;
		for (d, &w) in r.column_width_minus1.iter_mut().zip(pic.tile_columns) {
			*d = w.saturating_sub(1) as u16;
		}
		for (d, &h) in r.row_height_minus1.iter_mut().zip(pic.tile_rows) {
			*d = h.saturating_sub(1) as u16;
		}
	}
	p
}

impl Params {
	fn key(&self) -> Vec<u8> {
		let mut vps = self.vps;
		vps.pDecPicBufMgr = std::ptr::null();
		vps.pProfileTierLevel = std::ptr::null();
		let mut sps = self.sps;
		sps.pProfileTierLevel = std::ptr::null();
		sps.pDecPicBufMgr = std::ptr::null();
		sps.pScalingLists = std::ptr::null();
		sps.pShortTermRefPicSet = std::ptr::null();
		sps.pLongTermRefPicsSps = std::ptr::null();
		let mut pps = self.pps;
		pps.pScalingLists = std::ptr::null();
		let mut k = Vec::new();
		for part in [
			std_bytes(&vps),
			std_bytes(&sps),
			std_bytes(&pps),
			std_bytes(&self.ptl),
			std_bytes(&self.dpb),
		] {
			k.extend_from_slice(part);
		}
		k.extend_from_slice(std_bytes(&self.scaling));
		k.extend_from_slice(std_bytes(&self.lt));
		for r in &self.st_rps {
			k.extend_from_slice(std_bytes(r));
		}
		k
	}

	fn link(&mut self) {
		self.vps.pDecPicBufMgr = &self.dpb;
		self.vps.pProfileTierLevel = &self.ptl;
		self.sps.pProfileTierLevel = &self.ptl;
		self.sps.pDecPicBufMgr = &self.dpb;
		self.sps.pScalingLists = &self.scaling;
		self.sps.pShortTermRefPicSet =
			if self.st_rps.is_empty() { std::ptr::null() } else { self.st_rps.as_ptr() };
		self.sps.pLongTermRefPicsSps = &self.lt;
		self.pps.pScalingLists = &self.scaling;
	}
}

impl HevcAccel for VkAccel {
	fn decode_hevc(&mut self, pic: &HevcPicture<'_>) -> Result<()> {
		let session = self.session()?;
		let mut ps = params(pic);
		let key = ps.key();
		ps.link();
		let device = session.device.clone();
		let handle = device.device.handle();
		let params = session.params(key, |vs, out| {
			let add = vk::VideoDecodeH265SessionParametersAddInfoKHR::default()
				.std_vp_ss(std::slice::from_ref(&ps.vps))
				.std_sp_ss(std::slice::from_ref(&ps.sps))
				.std_pp_ss(std::slice::from_ref(&ps.pps));
			let mut h = vk::VideoDecodeH265SessionParametersCreateInfoKHR::default()
				.max_std_vps_count(1)
				.max_std_sps_count(1)
				.max_std_pps_count(1)
				.parameters_add_info(&add);
			let info =
				vk::VideoSessionParametersCreateInfoKHR::default().video_session(vs).push_next(&mut h);
			// SAFETY: valid create info; the Std structures outlive the call.
			unsafe {
				(device.vq.fp().create_video_session_parameters_khr)(handle, &info, std::ptr::null(), out)
			}
		})?;

		let h = pic.first_header();
		let b = u32::from;
		let mut std_pic = StdVideoDecodeH265PictureInfo::zeroed();
		std_pic.flags.set_IrapPicFlag(b(pic.irap()));
		std_pic.flags.set_IdrPicFlag(b(pic.idr()));
		std_pic.flags.set_IsReference(b(pic.reference));
		std_pic.flags.set_short_term_ref_pic_set_sps_flag(b(h.st_rps_from_sps));
		std_pic.sps_video_parameter_set_id = pic.sps.vps_id;
		std_pic.pps_seq_parameter_set_id = pic.sps.id as u8;
		std_pic.pps_pic_parameter_set_id = pic.pps.id as u8;
		if !h.st_rps_from_sps {
			std_pic.NumDeltaPocsOfRefRpsIdx = h.st_rps_ref_num_delta_pocs as u8;
			std_pic.NumBitsForSTRefPicSetInSlice = h.st_rps_bits as u16;
		}
		std_pic.PicOrderCntVal = pic.poc;
		// The RPS subsets name DPB slots.
		let slot_of = |i: &usize| pic.refs[*i].slot.as_ref().map_or(0xFF, |s| s.index() as u8);
		let subset = |idx: &[usize]| {
			let mut out = [0xFFu8; 8];
			for (d, i) in out.iter_mut().zip(idx) {
				*d = slot_of(i);
			}
			out
		};
		std_pic.RefPicSetStCurrBefore = subset(pic.st_curr_before);
		std_pic.RefPicSetStCurrAfter = subset(pic.st_curr_after);
		std_pic.RefPicSetLtCurr = subset(pic.lt_curr);

		let (bitstream, offsets) = annex_b(pic.slices.iter().map(|s| s.nal));
		let picture = vk::VideoDecodeH265PictureInfoKHR::default()
			.std_picture_info(&std_pic)
			.slice_segment_offsets(&offsets);
		let reference = |poc: i32, long_term: bool| {
			let mut r = StdVideoDecodeH265ReferenceInfo::zeroed();
			r.flags.set_used_for_long_term_reference(u32::from(long_term));
			r.PicOrderCntVal = poc;
			r
		};
		let setup_std = reference(pic.poc, false);
		let setup = vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(&setup_std);
		let refs: Vec<(u32, StdVideoDecodeH265ReferenceInfo)> = pic
			.refs
			.iter()
			.filter_map(|r| r.slot.as_ref().map(|s| (s.index(), reference(r.poc, r.long_term))))
			.collect();
		let infos: Vec<vk::VideoDecodeH265DpbSlotInfoKHR> = refs
			.iter()
			.map(|(_, r)| vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(r))
			.collect();
		let slots: Vec<RefSlot> = refs
			.iter()
			.zip(&infos)
			.map(|((slot, _), info)| RefSlot { slot: *slot, info: info as *const _ as *const _ })
			.collect();
		session.decode(
			params,
			pic.target,
			&setup as *const _ as *const _,
			&slots,
			&picture as *const _ as *const _,
			&bitstream,
		)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn levels_map_to_the_std_enum() {
		assert_eq!(level(93), StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_3_1);
		assert_eq!(level(153), StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_5_1);
		assert_eq!(level(186), StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2);
	}
}
