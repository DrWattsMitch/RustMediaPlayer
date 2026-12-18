//! HEVC / H.265 encoder (ITU-T H.265): Main profile, 8-bit 4:2:0.
//!
//! * [`syntax`] — slice data syntax with CABAC (the H.264 encoder's
//!   arithmetic coder with HEVC contexts), residual coding.
//! * [`pred`] — forward transforms, quantisation, the decoder-exact
//!   inverse path, intra references, motion compensation, SAD / SATD.
//! * [`ctu`] — coding tree analysis and coding of each coding unit.
//!
//! What the streams use: 32x32 coding tree blocks split down to 8x8
//! coding units, 2Nx2N partitions, transform blocks the size of the coding
//! unit (32x32 to 4x4 chroma), the 35 intra modes, skip / merge (one merge
//! candidate) and AMVP with quarter-sample motion from the previous
//! picture, constant QP per picture. IDR and P pictures only (no
//! reordering), one reference picture. Not used: SAO, the deblocking
//! filter (disabled in the PPS), AMP, transform skip, sign hiding,
//! scaling lists, RDOQ, temporal motion vector prediction and B pictures,
//! so the streams cost more bits than x265's at the same quality.
//!
//! The reconstruction uses the decoder's own inverse transforms and intra
//! predictor and the standard's interpolation, so references are exactly
//! what a decoder reconstructs (the tests check this bit for bit against
//! RMP's decoder, and FFmpeg decodes the output).
//!
//! Threads: each picture is cut into slices of whole CTU rows (`-slices`,
//! by default one per four CTU rows, at most eight), coded in parallel;
//! the output does not depend on the number of threads.
//!
//! Rate control: constant QP (`-qp`, P pictures; IDR pictures 3 lower) or
//! a target bit rate (`-b:v`) with a complexity model per picture type
//! and a one-second correction window. Without either, QP 28 (x265's
//! default CRF).
//!
//! Output: `hvcC` extradata (VPS, SPS, PPS) and one access unit per
//! packet of 4-byte length-prefixed NAL units, as MP4 and Matroska store
//! them.
//!
//! x265 / HM counterparts: `encoder/encoder.cpp`, `frameencoder.cpp`,
//! `analysis.cpp`, `search.cpp`, `entropy.cpp` (parameter sets, slice
//! header, CU syntax), `ratecontrol.cpp`; HM `TEncSbac.cpp`,
//! `TEncCavlc.cpp`.

mod ctu;
mod pred;
mod syntax;

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::codecs::bitstream::BitWriter;
use crate::codecs::threading;
use crate::core::{
	self, CodecPrivate, CodecState, EncodeOut, Frame, Packet, Parameters, Pixel, PixelFormat, State,
	StreamId, Time, TimeBase, VideoFrame, VideoState,
};
use crate::message::{Message, Result};
pub use ctu::CuStats;
use ctu::{CTB, Frame as Picture, LOG2_CTB, LOG2_MIN_CB, PicParams, Reference, SliceCoder};

/// QP of P pictures without `-qp` or `-b:v` (x265's default CRF).
pub const DEFAULT_QP: u8 = 28;
/// IDR interval without `-g` (x265's default `keyint`).
pub const DEFAULT_GOP: u32 = 250;
/// Most slices per picture (`-slices`).
pub const MAX_SLICES: u32 = 32;
/// IDR pictures use a QP this much lower than P pictures.
const IP_OFFSET: i32 = 3;
/// `log2_max_pic_order_cnt_lsb`.
const LOG2_MAX_POC_LSB: u32 = 8;
/// CTU rows per slice that [`auto_slices`] aims for.
const AUTO_SLICE_ROWS: usize = 4;
/// Most slices [`auto_slices`] picks.
const AUTO_SLICES: usize = 8;
/// Largest picture.
const MAX_WIDTH: u32 = 8192;
const MAX_HEIGHT: u32 = 4352;

/// NAL unit types.
const NAL_TRAIL_R: u8 = 1;
const NAL_IDR_W_RADL: u8 = 19;
const NAL_VPS: u8 = 32;
const NAL_SPS: u8 = 33;
const NAL_PPS: u8 = 34;

/// Slices per picture when `-slices` isn't given: one per
/// [`AUTO_SLICE_ROWS`] CTU rows (128 luma rows), at most [`AUTO_SLICES`]
/// (1080p: 8, 720p: 5, 480p: 3). Depends only on the picture size, so
/// the output is the same whatever `-threads` is.
pub fn auto_slices(ctb_rows: usize) -> usize {
	(ctb_rows / AUTO_SLICE_ROWS).clamp(1, AUTO_SLICES)
}

/// How the QP is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateMode {
	/// Constant QP of P pictures.
	Qp(u8),
	/// Average bit rate in bits per second.
	Bitrate(u32),
}

/// `qstep` of a QP (doubles every 6).
fn qstep(qp: f64) -> f64 {
	0.625 * 2f64.powf(qp / 6.0)
}

/// Bit-rate control: `bits ≈ complexity / qstep` per picture type, with
/// the target corrected by the over- or under-spend of the last second.
#[derive(Debug, Clone)]
struct RateControl {
	mode: RateMode,
	bits_per_frame: f64,
	window: f64,
	/// Complexity estimate of I and P pictures (bits · qstep).
	cplx: [Option<f64>; 2],
	spent: f64,
	budget: f64,
}

impl RateControl {
	fn new(mode: RateMode, fps: f64) -> Self {
		let bits_per_frame = match mode {
			RateMode::Bitrate(b) => f64::from(b) / fps.max(1.0),
			RateMode::Qp(_) => 0.0,
		};
		Self {
			mode,
			bits_per_frame,
			window: bits_per_frame * fps.max(1.0),
			cplx: [None; 2],
			spent: 0.0,
			budget: 0.0,
		}
	}

	fn qp(&self, intra: bool, pixels: u32) -> i32 {
		if let RateMode::Qp(q) = self.mode {
			let ip = if intra { IP_OFFSET } else { 0 };
			return (i32::from(q) - ip).clamp(0, 51);
		}
		let t = usize::from(!intra);
		// Unknown complexity: from the other type (I pictures cost about
		// four P pictures), else about 0.5 bit per pixel at QP 30.
		let cplx = self.cplx[t]
			.or(self.cplx[1 - t].map(|c| if intra { c * 4.0 } else { c / 4.0 }))
			.unwrap_or(f64::from(pixels) * 0.5 * qstep(30.0));
		let share = if intra { 3.0 } else { 1.0 };
		let correction = ((self.budget - self.spent + self.window) / self.window).clamp(0.5, 2.0);
		let target = (self.bits_per_frame * share * correction).max(1.0);
		let qp = 6.0 * (cplx / target / 0.625).log2();
		(qp.round() as i32).clamp(1, 51)
	}

	fn update(&mut self, intra: bool, qp: i32, bits: usize) {
		if matches!(self.mode, RateMode::Qp(_)) {
			return;
		}
		let t = usize::from(!intra);
		let c = bits as f64 * qstep(f64::from(qp));
		self.cplx[t] = Some(self.cplx[t].map_or(c, |old| 0.6 * old + 0.4 * c));
		self.spent += bits as f64;
		self.budget += self.bits_per_frame;
	}
}

/// One coded picture.
#[derive(Debug, Clone)]
pub struct CodedPicture {
	/// The access unit: length-prefixed NAL units.
	pub data: Vec<u8>,
	pub idr: bool,
	pub pts: Option<Time>,
	pub qp: i32,
	pub stats: CuStats,
	/// The encoder's reconstruction, cropped I420 (only with
	/// [`HevcEncoderState::keep_recon`]).
	pub recon: Option<Vec<u8>>,
}

/// Encoder state: parameter sets, reference picture, GOP position and
/// rate control.
#[derive(Debug, Clone)]
pub struct HevcEncoderState {
	pub width: u32,
	pub height: u32,
	/// Coded size: the picture rounded up to whole 8x8 coding blocks.
	coded_w: usize,
	coded_h: usize,
	gop: u32,
	fps: f64,
	level_idc: u8,
	vps: Vec<u8>,
	sps: Vec<u8>,
	pps: Vec<u8>,
	reference: Option<Reference>,
	/// Pictures since the last IDR picture.
	since_idr: u32,
	rc: RateControl,
	/// CTU rows of each slice.
	slice_rows: Vec<std::ops::Range<usize>>,
	/// Threads that code the slices of a picture (any value gives the
	/// same bits).
	pub workers: usize,
	/// Return each picture's reconstruction (tests).
	pub keep_recon: bool,
}

impl HevcEncoderState {
	/// `slices`: slices per picture, 0 for [`auto_slices`].
	pub fn new(
		width: u32,
		height: u32,
		fps: f64,
		mode: RateMode,
		gop: u32,
		slices: u32,
	) -> Result<Self> {
		if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
			return Err(Message::Codec("hevc encoder: width and height must be even and non-zero"));
		}
		if width > MAX_WIDTH || height > MAX_HEIGHT {
			return Err(Message::Codec("hevc encoder: picture larger than 8192x4352"));
		}
		let min_cb = 1usize << LOG2_MIN_CB;
		let coded_w = (width as usize).next_multiple_of(min_cb);
		let coded_h = (height as usize).next_multiple_of(min_cb);
		let ctb_rows = coded_h.div_ceil(CTB);
		let n =
			if slices == 0 { auto_slices(ctb_rows) } else { (slices as usize).min(ctb_rows) }.max(1);
		let slice_rows = (0..n).map(|i| i * ctb_rows / n..(i + 1) * ctb_rows / n).collect();
		let fps = if fps.is_finite() && fps > 0.0 { fps } else { 25.0 };
		let mut s = Self {
			width,
			height,
			coded_w,
			coded_h,
			gop: gop.max(1),
			fps,
			level_idc: choose_level(coded_w * coded_h, fps),
			vps: Vec::new(),
			sps: Vec::new(),
			pps: Vec::new(),
			reference: None,
			since_idr: 0,
			rc: RateControl::new(mode, fps),
			slice_rows,
			workers: threading::default_threads(),
			keep_recon: false,
		};
		s.vps = nal(NAL_VPS, &s.write_vps());
		s.sps = nal(NAL_SPS, &s.write_sps());
		s.pps = nal(NAL_PPS, &write_pps());
		Ok(s)
	}

	fn profile_tier_level(&self, w: &mut BitWriter) {
		w.put(0, 2); // general_profile_space
		w.bit(false); // general_tier_flag (Main tier)
		w.put(1, 5); // general_profile_idc: Main
		// general_profile_compatibility_flag[1] (Main) and [2] (Main 10).
		w.put(0x6000, 16);
		w.put(0, 16);
		w.bit(true); // general_progressive_source_flag
		w.bit(false); // general_interlaced_source_flag
		w.bit(false); // general_non_packed_constraint_flag
		w.bit(true); // general_frame_only_constraint_flag
		w.put(0, 22); // general_reserved_zero_43bits ...
		w.put(0, 22); // ... and general_inbld_flag
		w.put(u32::from(self.level_idc), 8);
	}

	fn write_vps(&self) -> Vec<u8> {
		let mut w = BitWriter::new();
		w.put(0, 4); // vps_video_parameter_set_id
		w.bit(true); // vps_base_layer_internal_flag
		w.bit(true); // vps_base_layer_available_flag
		w.put(0, 6); // vps_max_layers_minus1
		w.put(0, 3); // vps_max_sub_layers_minus1
		w.bit(true); // vps_temporal_id_nesting_flag
		w.put(0xFFFF, 16);
		self.profile_tier_level(&mut w);
		w.bit(true); // vps_sub_layer_ordering_info_present_flag
		w.ue(1); // vps_max_dec_pic_buffering_minus1
		w.ue(0); // vps_max_num_reorder_pics
		w.ue(0); // vps_max_latency_increase_plus1
		w.put(0, 6); // vps_max_layer_id
		w.ue(0); // vps_num_layer_sets_minus1
		w.bit(false); // vps_timing_info_present_flag
		w.bit(false); // vps_extension_flag
		w.rbsp_trailing();
		w.finish()
	}

	fn write_sps(&self) -> Vec<u8> {
		let mut w = BitWriter::new();
		w.put(0, 4); // sps_video_parameter_set_id
		w.put(0, 3); // sps_max_sub_layers_minus1
		w.bit(true); // sps_temporal_id_nesting_flag
		self.profile_tier_level(&mut w);
		w.ue(0); // sps_seq_parameter_set_id
		w.ue(1); // chroma_format_idc: 4:2:0
		w.ue(self.coded_w as u32);
		w.ue(self.coded_h as u32);
		let (crop_r, crop_b) =
			(self.coded_w - self.width as usize, self.coded_h - self.height as usize);
		w.bit(crop_r + crop_b > 0); // conformance_window_flag
		if crop_r + crop_b > 0 {
			// Offsets in chroma samples.
			w.ue(0);
			w.ue((crop_r / 2) as u32);
			w.ue(0);
			w.ue((crop_b / 2) as u32);
		}
		w.ue(0); // bit_depth_luma_minus8
		w.ue(0); // bit_depth_chroma_minus8
		w.ue(LOG2_MAX_POC_LSB - 4);
		w.bit(true); // sps_sub_layer_ordering_info_present_flag
		w.ue(1); // sps_max_dec_pic_buffering_minus1
		w.ue(0); // sps_max_num_reorder_pics
		w.ue(0); // sps_max_latency_increase_plus1
		w.ue(LOG2_MIN_CB - 3);
		w.ue(LOG2_CTB - LOG2_MIN_CB);
		w.ue(0); // log2_min_luma_transform_block_size_minus2
		w.ue(3); // log2_diff_max_min_luma_transform_block_size (4..32)
		w.ue(0); // max_transform_hierarchy_depth_inter
		w.ue(0); // max_transform_hierarchy_depth_intra
		w.bit(false); // scaling_list_enabled_flag
		w.bit(false); // amp_enabled_flag
		w.bit(false); // sample_adaptive_offset_enabled_flag
		w.bit(false); // pcm_enabled_flag
		w.ue(1); // num_short_term_ref_pic_sets
		// st_ref_pic_set(0): the previous picture.
		w.ue(1); // num_negative_pics
		w.ue(0); // num_positive_pics
		w.ue(0); // delta_poc_s0_minus1
		w.bit(true); // used_by_curr_pic_s0_flag
		w.bit(false); // long_term_ref_pics_present_flag
		w.bit(false); // sps_temporal_mvp_enabled_flag
		w.bit(false); // strong_intra_smoothing_enabled_flag
		w.bit(true); // vui_parameters_present_flag
		w.bit(false); // aspect_ratio_info_present_flag
		w.bit(false); // overscan_info_present_flag
		w.bit(false); // video_signal_type_present_flag
		w.bit(false); // chroma_loc_info_present_flag
		w.bit(false); // neutral_chroma_indication_flag
		w.bit(false); // field_seq_flag
		w.bit(false); // frame_field_info_present_flag
		w.bit(false); // default_display_window_flag
		w.bit(true); // vui_timing_info_present_flag
		let (num, den) = frame_rate_fraction(self.fps);
		w.put(num, 32); // vui_num_units_in_tick
		w.put(den, 32); // vui_time_scale
		w.bit(false); // vui_poc_proportional_to_timing_flag
		w.bit(false); // vui_hrd_parameters_present_flag
		w.bit(false); // bitstream_restriction_flag
		w.bit(false); // sps_extension_present_flag
		w.rbsp_trailing();
		w.finish()
	}

	/// `hvcC` extradata.
	pub fn hvcc(&self) -> Vec<u8> {
		let mut annex_b = Vec::new();
		for n in [&self.vps, &self.sps, &self.pps] {
			annex_b.extend_from_slice(&[0, 0, 0, 1]);
			annex_b.extend_from_slice(n);
		}
		crate::container::bsf::hvcc_from_annex_b(&annex_b).unwrap_or_default()
	}

	/// Pads a planar 4:2:0 picture to the coded size by edge replication.
	fn source(&self, planes: [(&[u8], usize); 3]) -> Result<Picture> {
		let (w, h) = (self.width as usize, self.height as usize);
		let (cw, ch) = (w / 2, h / 2);
		let fits = |(data, stride): (&[u8], usize), pw: usize, ph: usize| {
			stride >= pw && (ph == 0 || data.len() >= stride * (ph - 1) + pw)
		};
		if !(fits(planes[0], w, h) && fits(planes[1], cw, ch) && fits(planes[2], cw, ch)) {
			return Err(Message::Codec("hevc encoder: frame data shorter than its yuv420p size"));
		}
		let mut pic = Picture::new(self.coded_w, self.coded_h);
		let pad = |(plane, stride): (&[u8], usize), pw: usize, ph: usize, out: &mut pred::Plane8| {
			let ow = out.width;
			for y in 0..out.height {
				let sy = y.min(ph - 1);
				let src = &plane[sy * stride..sy * stride + pw];
				let row = &mut out.data[y * ow..(y + 1) * ow];
				row[..pw].copy_from_slice(src);
				row[pw..].fill(src[pw - 1]);
			}
		};
		pad(planes[0], w, h, &mut pic.y);
		pad(planes[1], cw, ch, &mut pic.cb);
		pad(planes[2], cw, ch, &mut pic.cr);
		Ok(pic)
	}

	/// Codes `frame` (yuv420p, any stride).
	pub fn push_frame(&mut self, frame: &VideoFrame) -> Result<CodedPicture> {
		let plane = |i: usize| frame.plane(i).map_or((&[][..], 0), |p| (p.bytes(), p.stride()));
		let src = self.source([plane(0), plane(1), plane(2)])?;
		Ok(self.code_picture(&src, frame.pts))
	}

	/// Like [`Self::push_frame`] for a packed I420 picture.
	pub fn push_picture(&mut self, data: &[u8], pts: Option<Time>) -> Result<CodedPicture> {
		let (w, h) = (self.width as usize, self.height as usize);
		let (luma, chroma) = (w * h, (w / 2) * (h / 2));
		if data.len() < luma + 2 * chroma {
			return Err(Message::Codec("hevc encoder: frame data shorter than its yuv420p size"));
		}
		let src = self.source([
			(&data[..luma], w),
			(&data[luma..luma + chroma], w / 2),
			(&data[luma + chroma..luma + 2 * chroma], w / 2),
		])?;
		Ok(self.code_picture(&src, pts))
	}

	fn code_picture(&mut self, src: &Picture, pts: Option<Time>) -> CodedPicture {
		let idr = self.reference.is_none() || self.since_idr >= self.gop;
		if idr {
			self.since_idr = 0;
		}
		let poc = self.since_idr as i32;
		let pixels = self.width * self.height;
		let qp = self.rc.qp(idr, pixels);
		let params = PicParams { src, reference: if idr { None } else { self.reference.as_ref() }, qp };
		let slices = self.code_slices(&params, idr, poc);
		let mut data = Vec::new();
		let mut rec = Picture::new(self.coded_w, self.coded_h);
		let mut stats = CuStats::default();
		let kind = if idr { NAL_IDR_W_RADL } else { NAL_TRAIL_R };
		for (rows, rbsp, slice_rec, st) in slices {
			let unit = nal(kind, &rbsp);
			data.extend_from_slice(&(unit.len() as u32).to_be_bytes());
			data.extend_from_slice(&unit);
			let luma = rows.start * CTB..(rows.end * CTB).min(self.coded_h);
			rec.copy_rows(&slice_rec, luma);
			stats.add(&st);
		}
		self.rc.update(idr, qp, data.len() * 8);
		let recon = self.keep_recon.then(|| self.crop(&rec));
		self.reference = Some(Reference::new(rec, self.workers));
		self.since_idr += 1;
		CodedPicture { data, idr, pts, qp, stats, recon }
	}

	/// Codes the slices of a picture on up to [`Self::workers`] threads.
	fn code_slices(
		&self,
		params: &PicParams<'_>,
		idr: bool,
		poc: i32,
	) -> Vec<(std::ops::Range<usize>, Vec<u8>, Picture, CuStats)> {
		let ctb_w = self.coded_w.div_ceil(CTB);
		let code = |i: usize| {
			let rows = self.slice_rows[i].clone();
			let mut w = BitWriter::with_capacity(ctb_w * rows.len() * 256);
			self.write_slice_header(&mut w, idr, rows.start * ctb_w, poc, params.qp);
			let mut cw = syntax::Writer::new(w, ctu::slice_states(idr, params.qp));
			let mut coder = SliceCoder::new(*params);
			coder.code_rows(&mut cw, rows.clone());
			(rows, cw.finish(), coder.rec, coder.stats)
		};
		let n = self.slice_rows.len();
		let workers = self.workers.clamp(1, n);
		if workers == 1 {
			return (0..n).map(code).collect();
		}
		let next = AtomicUsize::new(0);
		let mut done: Vec<_> = std::thread::scope(|scope| {
			let take = || {
				let mut mine = Vec::new();
				loop {
					let i = next.fetch_add(1, Ordering::Relaxed);
					if i >= n {
						break mine;
					}
					mine.push((i, code(i)));
				}
			};
			let handles: Vec<_> = (1..workers).map(|_| scope.spawn(take)).collect();
			let mut all = take();
			for h in handles {
				match h.join() {
					Ok(v) => all.extend(v),
					Err(e) => std::panic::resume_unwind(e),
				}
			}
			all
		});
		done.sort_by_key(|(i, _)| *i);
		done.into_iter().map(|(_, r)| r).collect()
	}

	/// slice_segment_header() (7.3.6.1) and byte_alignment().
	fn write_slice_header(&self, w: &mut BitWriter, idr: bool, first_ctb: usize, poc: i32, qp: i32) {
		w.bit(first_ctb == 0); // first_slice_segment_in_pic_flag
		if idr {
			w.bit(false); // no_output_of_prior_pics_flag
		}
		w.ue(0); // slice_pic_parameter_set_id
		if first_ctb != 0 {
			let ctbs = self.coded_w.div_ceil(CTB) * self.coded_h.div_ceil(CTB);
			let bits = usize::BITS - (ctbs - 1).leading_zeros();
			w.put(first_ctb as u32, bits); // slice_segment_address
		}
		w.ue(if idr { 2 } else { 1 }); // slice_type: I or P
		if !idr {
			w.put((poc as u32) & ((1 << LOG2_MAX_POC_LSB) - 1), LOG2_MAX_POC_LSB);
			w.bit(true); // short_term_ref_pic_set_sps_flag
			w.bit(false); // num_ref_idx_active_override_flag
			w.ue(4); // five_minus_max_num_merge_cand: one candidate
		}
		w.se(qp - 26); // slice_qp_delta
		w.rbsp_trailing(); // byte_alignment()
	}

	/// The visible part of a reconstruction as packed I420.
	fn crop(&self, pic: &Picture) -> Vec<u8> {
		let (w, h) = (self.width as usize, self.height as usize);
		let mut out = Vec::with_capacity(w * h * 3 / 2);
		for (p, pw, ph) in [(&pic.y, w, h), (&pic.cb, w / 2, h / 2), (&pic.cr, w / 2, h / 2)] {
			for y in 0..ph {
				out.extend_from_slice(&p.data[y * p.width..y * p.width + pw]);
			}
		}
		out
	}
}

fn write_pps() -> Vec<u8> {
	let mut w = BitWriter::new();
	w.ue(0); // pps_pic_parameter_set_id
	w.ue(0); // pps_seq_parameter_set_id
	w.bit(false); // dependent_slice_segments_enabled_flag
	w.bit(false); // output_flag_present_flag
	w.put(0, 3); // num_extra_slice_header_bits
	w.bit(false); // sign_data_hiding_enabled_flag
	w.bit(false); // cabac_init_present_flag
	w.ue(0); // num_ref_idx_l0_default_active_minus1
	w.ue(0); // num_ref_idx_l1_default_active_minus1
	w.se(0); // init_qp_minus26
	w.bit(false); // constrained_intra_pred_flag
	w.bit(false); // transform_skip_enabled_flag
	w.bit(false); // cu_qp_delta_enabled_flag
	w.se(0); // pps_cb_qp_offset
	w.se(0); // pps_cr_qp_offset
	w.bit(false); // pps_slice_chroma_qp_offsets_present_flag
	w.bit(false); // weighted_pred_flag
	w.bit(false); // weighted_bipred_flag
	w.bit(false); // transquant_bypass_enabled_flag
	w.bit(false); // tiles_enabled_flag
	w.bit(false); // entropy_coding_sync_enabled_flag
	w.bit(false); // pps_loop_filter_across_slices_enabled_flag
	w.bit(true); // deblocking_filter_control_present_flag
	w.bit(false); // deblocking_filter_override_enabled_flag
	w.bit(true); // pps_deblocking_filter_disabled_flag
	w.bit(false); // pps_scaling_list_data_present_flag
	w.bit(false); // lists_modification_present_flag
	w.ue(0); // log2_parallel_merge_level_minus2
	w.bit(false); // slice_segment_header_extension_present_flag
	w.bit(false); // pps_extension_present_flag
	w.rbsp_trailing();
	w.finish()
}

/// general_level_idc (Table A.8: luma picture size and sample rate).
fn choose_level(luma_ps: usize, fps: f64) -> u8 {
	const LEVELS: [(u8, f64, f64); 13] = [
		(30, 36_864.0, 552_960.0),
		(60, 122_880.0, 3_686_400.0),
		(63, 245_760.0, 7_372_800.0),
		(90, 552_960.0, 16_588_800.0),
		(93, 983_040.0, 33_177_600.0),
		(120, 2_228_224.0, 66_846_720.0),
		(123, 2_228_224.0, 133_693_440.0),
		(150, 8_912_896.0, 267_386_880.0),
		(153, 8_912_896.0, 534_773_760.0),
		(156, 8_912_896.0, 1_069_547_520.0),
		(180, 35_651_584.0, 1_069_547_520.0),
		(183, 35_651_584.0, 2_139_095_040.0),
		(186, 35_651_584.0, 4_278_190_080.0),
	];
	let ps = luma_ps as f64;
	let rate = ps * fps;
	LEVELS.iter().find(|l| ps <= l.1 && rate <= l.2).map_or(186, |l| l.0)
}

/// `num_units_in_tick` and `time_scale` of a frame rate, exact for the
/// usual NTSC rates.
fn frame_rate_fraction(fps: f64) -> (u32, u32) {
	for (num, den) in [(1001u32, 24_000u32), (1001, 30_000), (1001, 60_000)] {
		if (fps - f64::from(den) / f64::from(num)).abs() < 0.001 {
			return (num, den);
		}
	}
	(1000, (fps * 1000.0).round().clamp(1.0, 2.0e9) as u32)
}

/// A NAL unit: the two-byte header (layer 0, temporal id 0) and the RBSP
/// with emulation prevention (7.4.2).
fn nal(kind: u8, rbsp: &[u8]) -> Vec<u8> {
	let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 3);
	out.push(kind << 1);
	out.push(1);
	let mut zeros = 0;
	for &b in rbsp {
		if zeros >= 2 && b <= 3 {
			out.push(3);
			zeros = 0;
		}
		out.push(b);
		zeros = if b == 0 { zeros + 1 } else { 0 };
	}
	out
}

/// HEVC encoder (`-c:v hevc`, also accepted as `libx265`).
#[derive(Debug, Clone, Copy)]
pub struct HevcEncoder {
	stream_id: StreamId,
	mode: RateMode,
	gop: u32,
	slices: u32,
	frame_rate: f64,
}

impl HevcEncoder {
	pub fn new(stream_id: StreamId) -> Self {
		Self {
			stream_id,
			mode: RateMode::Qp(DEFAULT_QP),
			gop: DEFAULT_GOP,
			slices: 0,
			frame_rate: 25.0,
		}
	}

	/// `-qp` (constant QP) takes precedence over `-b:v`.
	pub fn with_rate(mut self, qp: Option<u8>, bitrate: Option<u32>) -> Self {
		self.mode = match (qp, bitrate) {
			(Some(q), _) => RateMode::Qp(q.min(51)),
			(None, Some(b)) if b > 0 => RateMode::Bitrate(b),
			_ => RateMode::Qp(DEFAULT_QP),
		};
		self
	}

	pub fn with_gop(mut self, gop: Option<u32>) -> Self {
		self.gop = gop.filter(|&g| g > 0).unwrap_or(DEFAULT_GOP);
		self
	}

	/// `-slices`: slices per picture (0 or `None`: [`auto_slices`]).
	pub fn with_slices(mut self, slices: Option<u32>) -> Self {
		self.slices = slices.unwrap_or(0).min(MAX_SLICES);
		self
	}

	/// Frame rate from the stream's per-frame time base (e.g. 1/30).
	pub fn with_time_base(mut self, tb: TimeBase) -> Self {
		if tb.num > 0 && tb.den > 0 {
			self.frame_rate = f64::from(tb.den) / f64::from(tb.num);
		}
		self
	}

	fn new_state(&self, parameters: &Parameters) -> Result<HevcEncoderState> {
		let (w, h) = (parameters.width.unwrap_or(0), parameters.height.unwrap_or(0));
		HevcEncoderState::new(w, h, self.frame_rate, self.mode, self.gop, self.slices)
	}

	/// `hvcC` extradata for `parameters`.
	pub fn extradata(&self, parameters: &Parameters) -> Result<Vec<u8>> {
		Ok(self.new_state(parameters)?.hvcc())
	}

	fn state<'a>(&self, state: &'a mut State) -> Result<&'a mut HevcEncoderState> {
		let State::Video(video) = state else {
			return Err(Message::Codec("hevc encoder requires a video state"));
		};
		match &mut video.private {
			CodecPrivate::HevcEncoder(enc) => Ok(enc),
			_ => Err(Message::Codec(
				"hevc encoder: invalid picture size (even width and height, up to 8192x4352)",
			)),
		}
	}

	fn packet(&self, state: &mut State, p: CodedPicture) -> EncodeOut {
		let mut packet = Packet::new(self.stream_id, p.data);
		packet.pts = p.pts;
		packet.dts = p.pts;
		packet.keyframe = p.idr;
		if let State::Video(v) = state {
			v.has_keyframe |= p.idr;
		}
		EncodeOut { value: vec![packet] }
	}
}

impl core::Encoder for HevcEncoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		let enc = self.new_state(parameters).ok();
		State::Video(VideoState {
			width: parameters.width.unwrap_or(0),
			height: parameters.height.unwrap_or(0),
			pixel: Pixel { depth: 8, format: PixelFormat::YUV420 },
			reorder: Vec::new(),
			has_keyframe: false,
			hdr: parameters.hdr,
			codec_state: CodecState {
				extradata: enc.as_ref().map(HevcEncoderState::hvcc).unwrap_or_default(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: enc.map_or(CodecPrivate::None, |e| CodecPrivate::HevcEncoder(Box::new(e))),
		})
	}

	fn encode(&self, state: &mut State, frame: Frame) -> Result<EncodeOut> {
		let Frame::Video(frame) = frame else {
			return Err(Message::Codec("hevc encoder requires video frames"));
		};
		let enc = self.state(state)?;
		if frame.pixel.depth != 8 || frame.pixel.format != PixelFormat::YUV420 {
			return Err(Message::Codec(
				"hevc encoder needs yuv420p frames (convert with -pix_fmt yuv420p)",
			));
		}
		if frame.width != enc.width || frame.height != enc.height {
			return Err(Message::Codec("hevc encoder: frame size does not match the stream"));
		}
		let picture = enc.push_frame(&frame)?;
		Ok(self.packet(state, picture))
	}

	fn flush(&self, _state: &mut State) -> Result<EncodeOut> {
		// No lookahead or reordering: nothing is held back.
		Ok(EncodeOut { value: Vec::new() })
	}
}

#[cfg(test)]
mod tests;
