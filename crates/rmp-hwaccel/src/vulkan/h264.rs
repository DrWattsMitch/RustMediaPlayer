//! H.264 over Vulkan Video (FFmpeg's `vulkan_h264.c`).

use std::sync::Arc;

use ash::vk;
use ash::vk::native::*;
use rmp::codecs::h264::params::{Pps, Sps};
use rmp::hw::h264::{H264Accel, H264Picture};
use rmp::hw::{GpuTexture, HwBackend, Slot, SurfaceFormat};
use rmp::{Message, Result};

use super::{Codec, Profile, RefSlot, Session, Std, VulkanDevice, annex_b, std_bytes, unsupported};

// SAFETY: plain C data from `vk_video/vulkan_video_codec_h264std*.h`.
unsafe impl Std for StdVideoH264SequenceParameterSet {}
unsafe impl Std for StdVideoH264PictureParameterSet {}
unsafe impl Std for StdVideoH264ScalingLists {}
unsafe impl Std for StdVideoDecodeH264PictureInfo {}
unsafe impl Std for StdVideoDecodeH264ReferenceInfo {}

/// The Vulkan profile for an SPS (Constrained Baseline decodes as
/// Baseline, which Vulkan defines as Constrained Baseline).
fn profile_of(sps: &Sps) -> Result<Profile> {
	let idc = match (sps.profile_idc, sps.bit_depth, sps.chroma_format_idc) {
		(66, 8, 1) => StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_BASELINE,
		(77, 8, 1) => StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN,
		(100, 8, 1) => StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
		(p, d, c) => {
			return Err(unsupported(format!(
				"vulkan h264 decodes 8-bit 4:2:0 Baseline/Main/High (not profile_idc {p}, {d} bits, chroma {c})"
			)));
		}
	};
	if !sps.frame_mbs_only {
		return Err(unsupported("vulkan h264: interlaced streams are not hardware accelerated"));
	}
	Ok(Profile { codec: Codec::H264, idc, bit_depth: 8 })
}

/// `level_idc` (10 × level, 9 for 1b) → `StdVideoH264LevelIdc`.
fn level(level_idc: u8) -> StdVideoH264LevelIdc {
	const LEVELS: [u8; 19] =
		[10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
	match level_idc {
		9 => 1,
		l => LEVELS.iter().position(|&v| v >= l).unwrap_or(LEVELS.len() - 1) as u32,
	}
}

pub(super) fn probe(dev: &VulkanDevice, sps: &Sps) -> Result<()> {
	dev.check(profile_of(sps)?, sps.mb_width * 16, sps.mb_height * 16, 1).map(|_| ())
}

/// The parameter sets in Vulkan's form. Boxed: the structures point at
/// each other.
struct Params {
	sps: StdVideoH264SequenceParameterSet,
	pps: StdVideoH264PictureParameterSet,
	scaling: StdVideoH264ScalingLists,
	offsets: Vec<i32>,
}

fn params(pic: &H264Picture<'_>) -> Box<Params> {
	let (sps, pps): (&Sps, &Pps) = (pic.sps, pic.pps);
	let mut p = Box::new(Params {
		sps: StdVideoH264SequenceParameterSet::zeroed(),
		pps: StdVideoH264PictureParameterSet::zeroed(),
		scaling: StdVideoH264ScalingLists::zeroed(),
		offsets: sps.offset_for_ref_frame.clone(),
	});
	// The scaling lists in effect for the picture (PPS over SPS), all
	// present, in zig-zag order.
	let (l4, l8) = pic.scaling_lists_zigzag();
	p.scaling.scaling_list_present_mask = 0xFF;
	p.scaling.ScalingList4x4 = l4;
	p.scaling.ScalingList8x8[..2].copy_from_slice(&l8);

	let s = &mut p.sps;
	let b = u32::from;
	s.flags.set_constraint_set0_flag(b(sps.constraint_flags & 0x80 != 0));
	s.flags.set_constraint_set1_flag(b(sps.constraint_flags & 0x40 != 0));
	s.flags.set_constraint_set2_flag(b(sps.constraint_flags & 0x20 != 0));
	s.flags.set_constraint_set3_flag(b(sps.constraint_flags & 0x10 != 0));
	s.flags.set_constraint_set4_flag(b(sps.constraint_flags & 0x08 != 0));
	s.flags.set_constraint_set5_flag(b(sps.constraint_flags & 0x04 != 0));
	s.flags.set_direct_8x8_inference_flag(b(sps.direct_8x8_inference));
	s.flags.set_mb_adaptive_frame_field_flag(b(sps.mbaff));
	s.flags.set_frame_mbs_only_flag(b(sps.frame_mbs_only));
	s.flags.set_delta_pic_order_always_zero_flag(b(sps.delta_pic_order_always_zero));
	s.flags.set_gaps_in_frame_num_value_allowed_flag(b(sps.gaps_in_frame_num_allowed));
	s.flags.set_frame_cropping_flag(b(sps.crop.iter().any(|&c| c != 0)));
	s.flags.set_seq_scaling_matrix_present_flag(1);
	s.profile_idc = profile_of(sps).map_or(0, |p| p.idc);
	s.level_idc = level(sps.level_idc);
	s.chroma_format_idc = sps.chroma_format_idc;
	s.seq_parameter_set_id = sps.id as u8;
	s.bit_depth_luma_minus8 = (sps.bit_depth - 8) as u8;
	s.bit_depth_chroma_minus8 = (sps.bit_depth - 8) as u8;
	s.log2_max_frame_num_minus4 = (sps.log2_max_frame_num - 4) as u8;
	s.pic_order_cnt_type = sps.poc_type;
	s.offset_for_non_ref_pic = sps.offset_for_non_ref_pic;
	s.offset_for_top_to_bottom_field = sps.offset_for_top_to_bottom_field;
	s.log2_max_pic_order_cnt_lsb_minus4 = sps.log2_max_poc_lsb.saturating_sub(4) as u8;
	s.num_ref_frames_in_pic_order_cnt_cycle = sps.offset_for_ref_frame.len() as u8;
	s.max_num_ref_frames = sps.max_num_ref_frames as u8;
	s.pic_width_in_mbs_minus1 = sps.mb_width - 1;
	s.pic_height_in_map_units_minus1 = sps.mb_height - 1;
	// Cropping in chroma units (4:2:0): RMP keeps luma samples.
	s.frame_crop_left_offset = sps.crop[0] / 2;
	s.frame_crop_right_offset = sps.crop[1] / 2;
	s.frame_crop_top_offset = sps.crop[2] / 2;
	s.frame_crop_bottom_offset = sps.crop[3] / 2;

	let q = &mut p.pps;
	q.flags.set_transform_8x8_mode_flag(b(pps.transform_8x8_mode));
	q.flags.set_redundant_pic_cnt_present_flag(b(pps.redundant_pic_cnt_present));
	q.flags.set_constrained_intra_pred_flag(b(pps.constrained_intra_pred));
	q.flags.set_deblocking_filter_control_present_flag(b(pps.deblocking_control_present));
	q.flags.set_weighted_pred_flag(b(pps.weighted_pred));
	q.flags.set_bottom_field_pic_order_in_frame_present_flag(b(pps.bottom_field_pic_order_present));
	q.flags.set_entropy_coding_mode_flag(b(pps.cabac));
	q.flags.set_pic_scaling_matrix_present_flag(1);
	q.seq_parameter_set_id = sps.id as u8;
	q.pic_parameter_set_id = pps.id as u8;
	q.num_ref_idx_l0_default_active_minus1 = pps.num_ref_idx_default[0].saturating_sub(1) as u8;
	q.num_ref_idx_l1_default_active_minus1 = pps.num_ref_idx_default[1].saturating_sub(1) as u8;
	q.weighted_bipred_idc = pps.weighted_bipred_idc;
	q.pic_init_qp_minus26 = (pps.init_qp - 26) as i8;
	q.pic_init_qs_minus26 = (pps.init_qs - 26) as i8;
	q.chroma_qp_index_offset = pps.chroma_qp_offset[0] as i8;
	q.second_chroma_qp_index_offset = pps.chroma_qp_offset[1] as i8;
	p
}

impl Params {
	/// What changes the session parameters (pointers excluded).
	fn key(&self) -> Vec<u8> {
		let mut sps = self.sps;
		sps.pOffsetForRefFrame = std::ptr::null();
		sps.pScalingLists = std::ptr::null();
		let mut pps = self.pps;
		pps.pScalingLists = std::ptr::null();
		let mut k = std_bytes(&sps).to_vec();
		k.extend_from_slice(std_bytes(&pps));
		k.extend_from_slice(std_bytes(&self.scaling));
		k.extend(self.offsets.iter().flat_map(|o| o.to_le_bytes()));
		k
	}

	fn link(&mut self) {
		self.sps.pOffsetForRefFrame =
			if self.offsets.is_empty() { std::ptr::null() } else { self.offsets.as_ptr() };
		self.sps.pScalingLists = &self.scaling;
		self.pps.pScalingLists = &self.scaling;
	}
}

fn reference(frame_num: u32, poc: [i32; 2], long_term: bool) -> StdVideoDecodeH264ReferenceInfo {
	let mut r = StdVideoDecodeH264ReferenceInfo::zeroed();
	r.flags.set_used_for_long_term_reference(u32::from(long_term));
	r.FrameNum = frame_num as u16;
	r.PicOrderCnt = poc;
	r
}

/// The [`H264Accel`] for Vulkan Video.
pub(crate) struct VkH264 {
	device: VulkanDevice,
	session: Option<Session>,
}

impl VkH264 {
	pub(super) fn new(device: VulkanDevice) -> Self {
		Self { device, session: None }
	}
}

impl H264Accel for VkH264 {
	fn backend(&self) -> HwBackend {
		HwBackend::VulkanVideo
	}

	fn probe(&self, sps: &Sps) -> Result<()> {
		probe(&self.device, sps)
	}

	fn configure(&mut self, sps: &Sps, surfaces: usize) -> Result<()> {
		self.session = None;
		let profile = profile_of(sps)?;
		let size = (sps.mb_width * 16, sps.mb_height * 16);
		let caps = self.device.check(profile, size.0, size.1, surfaces)?;
		let crop = [sps.crop[0], sps.crop[2], sps.width(), sps.height()];
		self.session = Some(Session::new(&self.device.device, profile, caps, size, surfaces, crop)?);
		Ok(())
	}

	fn decode(&mut self, pic: &H264Picture<'_>) -> Result<()> {
		let session = self.session.as_mut().ok_or(Message::Codec("vulkan decode before configure"))?;
		let mut ps = params(pic);
		let key = ps.key();
		ps.link();
		let device = session.device.clone();
		let handle = device.device.handle();
		let params = session.params(key, |vs, out| {
			let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default()
				.std_sp_ss(std::slice::from_ref(&ps.sps))
				.std_pp_ss(std::slice::from_ref(&ps.pps));
			let mut h = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default()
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

		let intra =
			pic.slices.iter().all(|s| s.header.slice_type == rmp::codecs::h264::slice::SliceType::I);
		let first = pic.slices.first().ok_or(Message::Codec("h264 picture without slices"))?.header;
		let mut std_pic = StdVideoDecodeH264PictureInfo::zeroed();
		std_pic.flags.set_is_intra(u32::from(intra));
		std_pic.flags.set_IdrPicFlag(u32::from(pic.idr));
		std_pic.flags.set_is_reference(u32::from(pic.reference));
		std_pic.seq_parameter_set_id = pic.sps.id as u8;
		std_pic.pic_parameter_set_id = pic.pps.id as u8;
		std_pic.frame_num = pic.frame_num as u16;
		std_pic.idr_pic_id = first.idr_pic_id as u16;
		std_pic.PicOrderCnt = pic.field_poc;

		let (bitstream, offsets) = annex_b(pic.slices.iter().map(|s| s.nal));
		let picture = vk::VideoDecodeH264PictureInfoKHR::default()
			.std_picture_info(&std_pic)
			.slice_offsets(&offsets);
		let setup_std = reference(pic.frame_num, pic.field_poc, pic.long_term);
		let setup = vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(&setup_std);

		let refs: Vec<(u32, StdVideoDecodeH264ReferenceInfo)> = pic
			.refs
			.iter()
			.filter_map(|r| {
				r.slot.as_ref().map(|s| (s.index(), reference(r.frame_idx, r.field_poc, r.long_term)))
			})
			.filter(|(s, _)| *s != pic.target.index())
			.collect();
		let infos: Vec<vk::VideoDecodeH264DpbSlotInfoKHR> = refs
			.iter()
			.map(|(_, r)| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(r))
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

	fn export(&mut self, slot: &Slot) -> Result<Arc<dyn GpuTexture>> {
		let session = self.session.as_ref().ok_or(Message::Codec("vulkan export before configure"))?;
		session.texture(slot, session.images.crop)
	}

	fn surface_format(&self) -> SurfaceFormat {
		SurfaceFormat::Nv12
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn levels_map_to_the_std_enum() {
		assert_eq!(level(10), StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0);
		assert_eq!(level(31), StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_3_1);
		assert_eq!(level(62), StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_2);
	}
}
