//! AV1 over Vulkan Video (FFmpeg's `vulkan_av1.c`).
//!
//! Film grain is not applied (it needs output images distinct from the
//! DPB, which this backend doesn't create): `apply_grain` is always off.

use ash::vk;
use ash::vk::native::*;
use rmp::Result;
use rmp::codecs::av1_headers::{FrameType, SequenceHeader};
use rmp::hw::av1::{Av1Accel, Av1Picture};

use super::{RefSlot, Std, VkAccel, std_bytes};

// SAFETY: plain C data from `vk_video/vulkan_video_codec_av1std*.h`.
unsafe impl Std for StdVideoAV1SequenceHeader {}
unsafe impl Std for StdVideoAV1ColorConfig {}
unsafe impl Std for StdVideoDecodeAV1PictureInfo {}
unsafe impl Std for StdVideoDecodeAV1ReferenceInfo {}
unsafe impl Std for StdVideoAV1TileInfo {}
unsafe impl Std for StdVideoAV1Quantization {}
unsafe impl Std for StdVideoAV1Segmentation {}
unsafe impl Std for StdVideoAV1LoopFilter {}
unsafe impl Std for StdVideoAV1CDEF {}
unsafe impl Std for StdVideoAV1LoopRestoration {}
unsafe impl Std for StdVideoAV1GlobalMotion {}
unsafe impl Std for StdVideoAV1FilmGrain {}

/// The sequence header in Vulkan's form (boxed: it points at its colour
/// config).
struct SeqParams {
	seq: StdVideoAV1SequenceHeader,
	color: StdVideoAV1ColorConfig,
}

fn seq_params(s: &SequenceHeader) -> Box<SeqParams> {
	let b = u32::from;
	let c = &s.color;
	let mut p = Box::new(SeqParams {
		seq: StdVideoAV1SequenceHeader::zeroed(),
		color: StdVideoAV1ColorConfig::zeroed(),
	});
	p.color.flags.set_mono_chrome(b(c.mono_chrome));
	p.color.flags.set_color_range(b(c.color_range));
	p.color.flags.set_separate_uv_delta_q(b(c.separate_uv_delta_q));
	p.color.flags.set_color_description_present_flag(1);
	p.color.BitDepth = c.bit_depth;
	p.color.subsampling_x = u8::from(c.subsampling_x);
	p.color.subsampling_y = u8::from(c.subsampling_y);
	p.color.color_primaries = u32::from(c.color_primaries);
	p.color.transfer_characteristics = u32::from(c.transfer_characteristics);
	p.color.matrix_coefficients = u32::from(c.matrix_coefficients);
	p.color.chroma_sample_position = u32::from(c.chroma_sample_position);
	let f = &mut p.seq.flags;
	f.set_still_picture(b(s.still_picture));
	f.set_reduced_still_picture_header(b(s.reduced_still_picture_header));
	f.set_use_128x128_superblock(b(s.use_128x128_superblock));
	f.set_enable_filter_intra(b(s.enable_filter_intra));
	f.set_enable_intra_edge_filter(b(s.enable_intra_edge_filter));
	f.set_enable_interintra_compound(b(s.enable_interintra_compound));
	f.set_enable_masked_compound(b(s.enable_masked_compound));
	f.set_enable_warped_motion(b(s.enable_warped_motion));
	f.set_enable_dual_filter(b(s.enable_dual_filter));
	f.set_enable_order_hint(b(s.enable_order_hint));
	f.set_enable_jnt_comp(b(s.enable_jnt_comp));
	f.set_enable_ref_frame_mvs(b(s.enable_ref_frame_mvs));
	f.set_frame_id_numbers_present_flag(b(s.frame_id_numbers_present));
	f.set_enable_superres(b(s.enable_superres));
	f.set_enable_cdef(b(s.enable_cdef));
	f.set_enable_restoration(b(s.enable_restoration));
	f.set_film_grain_params_present(b(s.film_grain_params_present));
	let q = &mut p.seq;
	q.seq_profile = u32::from(s.profile);
	q.frame_width_bits_minus_1 = s.frame_width_bits.saturating_sub(1) as u8;
	q.frame_height_bits_minus_1 = s.frame_height_bits.saturating_sub(1) as u8;
	q.max_frame_width_minus_1 = (s.max_frame_width - 1) as u16;
	q.max_frame_height_minus_1 = (s.max_frame_height - 1) as u16;
	q.delta_frame_id_length_minus_2 = s.delta_frame_id_length.saturating_sub(2) as u8;
	q.additional_frame_id_length_minus_1 =
		s.frame_id_length.saturating_sub(s.delta_frame_id_length + 1) as u8;
	q.order_hint_bits_minus_1 = s.order_hint_bits.saturating_sub(1) as u8;
	q.seq_force_integer_mv = s.seq_force_integer_mv;
	q.seq_force_screen_content_tools = s.seq_force_screen_content_tools;
	p
}

/// Everything `StdVideoDecodeAV1PictureInfo` points at.
struct PicParams {
	info: StdVideoDecodeAV1PictureInfo,
	tile: StdVideoAV1TileInfo,
	quant: StdVideoAV1Quantization,
	seg: StdVideoAV1Segmentation,
	lf: StdVideoAV1LoopFilter,
	cdef: StdVideoAV1CDEF,
	lr: StdVideoAV1LoopRestoration,
	gm: StdVideoAV1GlobalMotion,
	grain: StdVideoAV1FilmGrain,
	mi_col_starts: Vec<u16>,
	mi_row_starts: Vec<u16>,
	width_sbs: Vec<u16>,
	height_sbs: Vec<u16>,
}

fn pic_params(pic: &Av1Picture<'_>) -> Box<PicParams> {
	let (seq, h) = (pic.seq, pic.header);
	let b = u32::from;
	let t = &h.tile_info;
	let sb = pic.sb_shift();
	let sbs = |starts: &[u32]| -> Vec<u16> {
		starts.windows(2).map(|w| ((w[1] - w[0]).div_ceil(1 << sb) - 1) as u16).collect()
	};
	let mut p = Box::new(PicParams {
		info: StdVideoDecodeAV1PictureInfo::zeroed(),
		tile: StdVideoAV1TileInfo::zeroed(),
		quant: StdVideoAV1Quantization::zeroed(),
		seg: StdVideoAV1Segmentation::zeroed(),
		lf: StdVideoAV1LoopFilter::zeroed(),
		cdef: StdVideoAV1CDEF::zeroed(),
		lr: StdVideoAV1LoopRestoration::zeroed(),
		gm: StdVideoAV1GlobalMotion::zeroed(),
		grain: StdVideoAV1FilmGrain::zeroed(),
		mi_col_starts: t.mi_col_starts.iter().map(|&v| v as u16).collect(),
		mi_row_starts: t.mi_row_starts.iter().map(|&v| v as u16).collect(),
		width_sbs: sbs(&t.mi_col_starts),
		height_sbs: sbs(&t.mi_row_starts),
	});
	p.tile.flags.set_uniform_tile_spacing_flag(b(t.uniform));
	p.tile.TileCols = t.cols as u8;
	p.tile.TileRows = t.rows as u8;
	p.tile.context_update_tile_id = t.context_update_tile_id as u16;
	p.tile.tile_size_bytes_minus_1 = t.tile_size_bytes.saturating_sub(1) as u8;

	p.quant.flags.set_using_qmatrix(b(h.using_qmatrix));
	p.quant
		.flags
		.set_diff_uv_delta(b(h.delta_q_u_dc != h.delta_q_v_dc || h.delta_q_u_ac != h.delta_q_v_ac));
	p.quant.base_q_idx = h.base_q_idx;
	p.quant.DeltaQYDc = h.delta_q_y_dc;
	p.quant.DeltaQUDc = h.delta_q_u_dc;
	p.quant.DeltaQUAc = h.delta_q_u_ac;
	p.quant.DeltaQVDc = h.delta_q_v_dc;
	p.quant.DeltaQVAc = h.delta_q_v_ac;
	p.quant.qm_y = h.qm_y;
	p.quant.qm_u = h.qm_u;
	p.quant.qm_v = h.qm_v;

	let seg = &h.segmentation;
	for (i, e) in seg.feature_enabled.iter().enumerate() {
		p.seg.FeatureEnabled[i] = e.iter().enumerate().fold(0, |m, (j, &on)| m | (u8::from(on) << j));
	}
	p.seg.FeatureData = seg.feature_data;

	p.lf.flags.set_loop_filter_delta_enabled(b(h.loop_filter_delta_enabled));
	p.lf.flags.set_loop_filter_delta_update(b(h.loop_filter_delta_update));
	p.lf.loop_filter_level = h.loop_filter_level;
	p.lf.loop_filter_sharpness = h.loop_filter_sharpness;
	p.lf.update_ref_delta = if h.loop_filter_delta_update { 0xFF } else { 0 };
	p.lf.loop_filter_ref_deltas = h.loop_filter_ref_deltas;
	p.lf.update_mode_delta = if h.loop_filter_delta_update { 0x3 } else { 0 };
	p.lf.loop_filter_mode_deltas = h.loop_filter_mode_deltas;

	p.cdef.cdef_damping_minus_3 = h.cdef_damping_minus_3;
	p.cdef.cdef_bits = h.cdef_bits;
	p.cdef.cdef_y_pri_strength = h.cdef_y_pri_strength;
	p.cdef.cdef_y_sec_strength = h.cdef_y_sec_strength;
	p.cdef.cdef_uv_pri_strength = h.cdef_uv_pri_strength;
	p.cdef.cdef_uv_sec_strength = h.cdef_uv_sec_strength;

	let uses_lr = h.lr_type.iter().any(|&t| t != 0);
	let uses_chroma_lr = h.lr_type[1..].iter().any(|&t| t != 0);
	p.lr.FrameRestorationType = h.lr_type.map(u32::from);
	let luma = 64u16 << h.lr_unit_shift;
	p.lr.LoopRestorationSize = [luma, luma >> h.lr_uv_shift, luma >> h.lr_uv_shift];

	for (i, gm) in h.global_motion.iter().enumerate() {
		p.gm.GmType[i] = gm.kind;
		p.gm.gm_params[i] = gm.params;
	}

	let f = &mut p.info.flags;
	f.set_error_resilient_mode(b(h.error_resilient_mode));
	f.set_disable_cdf_update(b(h.disable_cdf_update));
	f.set_use_superres(b(h.use_superres));
	f.set_render_and_frame_size_different(b(
		h.render_width != h.upscaled_width || h.render_height != h.frame_height
	));
	f.set_allow_screen_content_tools(b(h.allow_screen_content_tools));
	f.set_is_filter_switchable(b(h.interpolation_filter == 4));
	f.set_force_integer_mv(b(h.force_integer_mv));
	f.set_frame_size_override_flag(b(h.frame_size_override_flag));
	f.set_allow_intrabc(b(h.allow_intrabc));
	f.set_frame_refs_short_signaling(b(h.frame_refs_short_signaling));
	f.set_allow_high_precision_mv(b(h.allow_high_precision_mv));
	f.set_is_motion_mode_switchable(b(h.is_motion_mode_switchable));
	f.set_use_ref_frame_mvs(b(h.use_ref_frame_mvs));
	f.set_disable_frame_end_update_cdf(b(h.disable_frame_end_update_cdf));
	f.set_allow_warped_motion(b(h.allow_warped_motion));
	f.set_reduced_tx_set(b(h.reduced_tx_set));
	f.set_reference_select(b(h.reference_select));
	f.set_skip_mode_present(b(h.skip_mode_present));
	f.set_delta_q_present(b(h.delta_q_present));
	f.set_delta_lf_present(b(h.delta_lf_present));
	f.set_delta_lf_multi(b(h.delta_lf_multi));
	f.set_segmentation_enabled(b(seg.enabled));
	f.set_segmentation_update_map(b(seg.update_map));
	f.set_segmentation_temporal_update(b(seg.temporal_update));
	f.set_segmentation_update_data(b(seg.update_data));
	f.set_UsesLr(b(uses_lr));
	f.set_usesChromaLr(b(uses_chroma_lr));
	f.set_apply_grain(0);
	let i = &mut p.info;
	i.frame_type = h.frame_type as u32;
	i.current_frame_id = h.current_frame_id;
	i.OrderHint = h.order_hint as u8;
	i.primary_ref_frame = h.primary_ref_frame;
	i.refresh_frame_flags = h.refresh_frame_flags;
	i.interpolation_filter = u32::from(h.interpolation_filter);
	i.TxMode = u32::from(h.tx_mode);
	i.delta_q_res = h.delta_q_res;
	i.delta_lf_res = h.delta_lf_res;
	i.SkipModeFrame = h.skip_mode_frame;
	i.coded_denom = if h.use_superres { (h.superres_denom - 9) as u8 } else { 0 };
	i.OrderHints = h.order_hints.map(|v| v as u8);
	for (k, &idx) in h.ref_frame_idx.iter().enumerate() {
		i.expectedFrameId[k + 1] = pic.ref_info[usize::from(idx)].frame_id;
	}
	let _ = seq;
	p
}

impl PicParams {
	fn link(&mut self) {
		self.tile.pMiColStarts = self.mi_col_starts.as_ptr();
		self.tile.pMiRowStarts = self.mi_row_starts.as_ptr();
		self.tile.pWidthInSbsMinus1 = self.width_sbs.as_ptr();
		self.tile.pHeightInSbsMinus1 = self.height_sbs.as_ptr();
		self.info.pTileInfo = &self.tile;
		self.info.pQuantization = &self.quant;
		self.info.pSegmentation = &self.seg;
		self.info.pLoopFilter = &self.lf;
		self.info.pCDEF = &self.cdef;
		self.info.pLoopRestoration = &self.lr;
		self.info.pGlobalMotion = &self.gm;
		self.info.pFilmGrain = &self.grain;
	}
}

/// `RefFrameSignBias` of a frame with order hint `hint` whose references
/// had `saved` order hints (§7.8 `get_relative_dist`).
fn sign_bias(seq: &SequenceHeader, hint: u32, saved: &[u32; 8]) -> u8 {
	if !seq.enable_order_hint {
		return 0;
	}
	let bits = seq.order_hint_bits;
	let dist = |a: u32, b: u32| {
		let diff = a as i32 - b as i32;
		let m = 1 << (bits - 1);
		(diff & (m - 1)) - (diff & m)
	};
	(1..8).fold(0, |mask, i| mask | (u8::from(dist(saved[i], hint) > 0) << i))
}

impl Av1Accel for VkAccel {
	fn decode_av1(&mut self, pic: &Av1Picture<'_>) -> Result<()> {
		let session = self.session()?;
		let mut sp = seq_params(pic.seq);
		let mut key = std_bytes(&sp.seq).to_vec();
		key.extend_from_slice(std_bytes(&sp.color));
		sp.seq.pColorConfig = &sp.color;
		let device = session.device.clone();
		let handle = device.device.handle();
		let params = session.params(key, |vs, out| {
			let mut a =
				vk::VideoDecodeAV1SessionParametersCreateInfoKHR::default().std_sequence_header(&sp.seq);
			let info =
				vk::VideoSessionParametersCreateInfoKHR::default().video_session(vs).push_next(&mut a);
			// SAFETY: valid create info; the Std structures outlive the call.
			unsafe {
				(device.vq.fp().create_video_session_parameters_khr)(handle, &info, std::ptr::null(), out)
			}
		})?;

		let h = pic.header;
		let mut pp = pic_params(pic);
		pp.link();
		let mut names = [-1i32; 7];
		let mut used: Vec<(u32, usize)> = Vec::new();
		let intra = matches!(h.frame_type, FrameType::Key | FrameType::IntraOnly);
		if !intra {
			for (k, &idx) in h.ref_frame_idx.iter().enumerate() {
				if let Some(r) = &pic.refs[usize::from(idx)] {
					let slot = r.slot.index();
					names[k] = slot as i32;
					if !used.iter().any(|(s, _)| *s == slot) {
						used.push((slot, usize::from(idx)));
					}
				}
			}
		}
		let offsets: Vec<u32> = pic.tiles.iter().map(|t| t.offset as u32).collect();
		let sizes: Vec<u32> = pic.tiles.iter().map(|t| t.size as u32).collect();
		let mut picture = vk::VideoDecodeAV1PictureInfoKHR::default()
			.std_picture_info(&pp.info)
			.frame_header_offset(0)
			.tile_offsets(&offsets)
			.tile_sizes(&sizes);
		picture.reference_name_slot_indices = names;

		let reference = |frame_type: FrameType, hint: u32, saved: &[u32; 8], cdf: bool, seg: bool| {
			let mut r = StdVideoDecodeAV1ReferenceInfo::zeroed();
			r.flags.set_disable_frame_end_update_cdf(u32::from(cdf));
			r.flags.set_segmentation_enabled(u32::from(seg));
			r.frame_type = frame_type as u8;
			r.RefFrameSignBias = sign_bias(pic.seq, hint, saved);
			r.OrderHint = hint as u8;
			r.SavedOrderHints = saved.map(|v| v as u8);
			r
		};
		let setup_std = reference(
			h.frame_type,
			h.order_hint,
			&h.order_hints,
			h.disable_frame_end_update_cdf,
			h.segmentation.enabled,
		);
		let setup = vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(&setup_std);
		let refs: Vec<(u32, StdVideoDecodeAV1ReferenceInfo)> = used
			.iter()
			.map(|&(slot, idx)| {
				let r = &pic.ref_info[idx];
				(
					slot,
					reference(
						r.frame_type,
						r.order_hint,
						&r.saved_order_hints,
						r.disable_frame_end_update_cdf,
						r.segmentation.enabled,
					),
				)
			})
			.collect();
		let infos: Vec<vk::VideoDecodeAV1DpbSlotInfoKHR> = refs
			.iter()
			.map(|(_, r)| vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(r))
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
			pic.data,
		)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn sign_bias_marks_backward_references() {
		let seq = SequenceHeader { enable_order_hint: true, order_hint_bits: 7, ..Default::default() };
		// Frame at hint 10: LAST at 8 (forward), BWDREF (5) at 12.
		let mut saved = [0u32; 8];
		saved[1] = 8;
		saved[5] = 12;
		assert_eq!(sign_bias(&seq, 10, &saved), 1 << 5);
	}
}
