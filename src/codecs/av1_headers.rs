//! AV1 OBU, sequence header and frame header parsing (AV1 spec §5, with the
//! reference-frame state of §7.20/§7.21), for the hardware decoders that
//! take parsed headers (VAAPI, D3D11VA, Vulkan Video).
//!
//! The software AV1 decoder (rav1d, `codecs::av1`, behind the `av1`
//! feature) parses its own headers. This module is plain safe Rust with
//! no dependency, so the hardware path works in builds without rav1d.
//!
//! [`Av1Parser`] keeps the state that crosses frames (the eight reference
//! slots' sizes, order hints, frame types, saved loop filter deltas,
//! segmentation, global motion and film grain parameters) and turns each
//! temporal unit into [`Av1Frame`]s: a parsed [`FrameHeader`] plus where
//! each tile's data is in the OBUs.

use crate::codecs::bitstream::BitReader;

pub const NUM_REF_FRAMES: usize = 8;
pub const REFS_PER_FRAME: usize = 7;
/// `primary_ref_frame` value for "none".
pub const PRIMARY_REF_NONE: u8 = 7;

/// Reference frame names (`LAST_FRAME` ... `ALTREF_FRAME`); index 0 is
/// `INTRA_FRAME`.
pub const LAST_FRAME: usize = 1;
pub const GOLDEN_FRAME: usize = 4;
pub const BWDREF_FRAME: usize = 5;
pub const ALTREF2_FRAME: usize = 6;
pub const ALTREF_FRAME: usize = 7;

pub const WARPEDMODEL_PREC_BITS: u32 = 16;

/// OBU types.
pub mod obu {
	pub const SEQUENCE_HEADER: u8 = 1;
	pub const TEMPORAL_DELIMITER: u8 = 2;
	pub const FRAME_HEADER: u8 = 3;
	pub const TILE_GROUP: u8 = 4;
	pub const METADATA: u8 = 5;
	pub const FRAME: u8 = 6;
	pub const REDUNDANT_FRAME_HEADER: u8 = 7;
	pub const TILE_LIST: u8 = 8;
	pub const PADDING: u8 = 15;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderError(pub &'static str);

impl std::fmt::Display for HeaderError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.write_str(self.0)
	}
}

type Res<T> = std::result::Result<T, HeaderError>;

fn check(cond: bool, what: &'static str) -> Res<()> {
	if cond { Ok(()) } else { Err(HeaderError(what)) }
}

/// Frame types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameType {
	#[default]
	Key = 0,
	Inter = 1,
	IntraOnly = 2,
	Switch = 3,
}

/// Colour configuration (§5.5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColorConfig {
	pub bit_depth: u8,
	pub mono_chrome: bool,
	pub color_primaries: u8,
	pub transfer_characteristics: u8,
	pub matrix_coefficients: u8,
	pub color_range: bool,
	pub subsampling_x: bool,
	pub subsampling_y: bool,
	pub chroma_sample_position: u8,
	pub separate_uv_delta_q: bool,
}

impl ColorConfig {
	pub fn num_planes(&self) -> usize {
		if self.mono_chrome { 1 } else { 3 }
	}
}

/// The sequence header OBU (§5.5).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SequenceHeader {
	pub profile: u8,
	pub still_picture: bool,
	pub reduced_still_picture_header: bool,
	/// `seq_level_idx[0]` and `seq_tier[0]`.
	pub level_idx: u8,
	pub tier: bool,
	/// `operating_point_idc[0]`.
	pub operating_point_idc: u16,
	pub timing_info_present: bool,
	pub decoder_model_info_present: bool,
	pub equal_picture_interval: bool,
	pub encoder_decoder_buffer_delay_length: u32,
	pub buffer_removal_time_length: u32,
	pub frame_presentation_time_length: u32,
	/// `decoder_model_present_for_this_op[i]` and `operating_point_idc[i]`.
	pub operating_points: Vec<(u16, bool)>,
	pub frame_width_bits: u32,
	pub frame_height_bits: u32,
	pub max_frame_width: u32,
	pub max_frame_height: u32,
	pub frame_id_numbers_present: bool,
	pub delta_frame_id_length: u32,
	pub frame_id_length: u32,
	pub use_128x128_superblock: bool,
	pub enable_filter_intra: bool,
	pub enable_intra_edge_filter: bool,
	pub enable_interintra_compound: bool,
	pub enable_masked_compound: bool,
	pub enable_warped_motion: bool,
	pub enable_dual_filter: bool,
	pub enable_order_hint: bool,
	pub enable_jnt_comp: bool,
	pub enable_ref_frame_mvs: bool,
	/// 0, 1, or 2 (`SELECT_SCREEN_CONTENT_TOOLS`).
	pub seq_force_screen_content_tools: u8,
	/// 0, 1, or 2 (`SELECT_INTEGER_MV`).
	pub seq_force_integer_mv: u8,
	pub order_hint_bits: u32,
	pub enable_superres: bool,
	pub enable_cdef: bool,
	pub enable_restoration: bool,
	pub color: ColorConfig,
	pub film_grain_params_present: bool,
}

fn uvlc(b: &mut BitReader) -> Res<u32> {
	let mut zeros = 0;
	while !b.bit() {
		zeros += 1;
		check(zeros < 32 && !b.overrun(), "av1: invalid uvlc")?;
	}
	Ok(if zeros == 0 { 0 } else { b.bits(zeros) + ((1u32 << zeros) - 1) })
}

/// `su(n)`.
fn su(b: &mut BitReader, n: u32) -> i32 {
	b.signed(n)
}

/// `ns(n)`.
fn ns(b: &mut BitReader, n: u32) -> u32 {
	if n <= 1 {
		return 0;
	}
	let w = 32 - n.leading_zeros();
	let m = (1u32 << w) - n;
	let v = b.bits(w - 1);
	if v < m { v } else { (v << 1) - m + b.bits(1) }
}

/// `le(n)`: little-endian bytes.
fn le(data: &[u8], n: usize) -> Option<u32> {
	let bytes = data.get(..n)?;
	Some(bytes.iter().enumerate().fold(0u32, |acc, (i, &b)| acc | u32::from(b) << (8 * i)))
}

/// `leb128()`: value and bytes read.
pub fn leb128(data: &[u8]) -> Option<(u64, usize)> {
	let mut value = 0u64;
	for (i, &b) in data.iter().take(8).enumerate() {
		value |= u64::from(b & 0x7F) << (7 * i);
		if b & 0x80 == 0 {
			return Some((value, i + 1));
		}
	}
	None
}

fn tile_log2(blk: u32, target: u32) -> u32 {
	let mut k = 0;
	while (blk << k) < target {
		k += 1;
	}
	k
}

impl SequenceHeader {
	pub fn parse(data: &[u8]) -> Res<Self> {
		let mut b = BitReader::new(data);
		let mut s = SequenceHeader { profile: b.bits(3) as u8, ..Default::default() };
		check(s.profile <= 2, "av1: invalid seq_profile")?;
		s.still_picture = b.bit();
		s.reduced_still_picture_header = b.bit();
		if s.reduced_still_picture_header {
			check(s.still_picture, "av1: reduced still picture header without still_picture")?;
			s.level_idx = b.bits(5) as u8;
			s.operating_points = vec![(0, false)];
		} else {
			s.timing_info_present = b.bit();
			if s.timing_info_present {
				b.skip(64); // num_units_in_display_tick, time_scale
				s.equal_picture_interval = b.bit();
				if s.equal_picture_interval {
					uvlc(&mut b)?;
				}
				s.decoder_model_info_present = b.bit();
				if s.decoder_model_info_present {
					s.encoder_decoder_buffer_delay_length = b.bits(5) + 1;
					b.skip(32); // num_units_in_decoding_tick
					s.buffer_removal_time_length = b.bits(5) + 1;
					s.frame_presentation_time_length = b.bits(5) + 1;
				}
			}
			let initial_display_delay_present = b.bit();
			let count = b.bits(5) as usize + 1;
			for i in 0..count {
				let idc = b.bits(12) as u16;
				let level = b.bits(5) as u8;
				let tier = level > 7 && b.bit();
				let mut model = false;
				if s.decoder_model_info_present {
					model = b.bit();
					if model {
						// operating_parameters_info(): delays of
						// encoder_decoder_buffer_delay_length bits each.
						let n = s.encoder_decoder_buffer_delay_length;
						b.skip(2 * n as usize + 1);
					}
				}
				if initial_display_delay_present && b.bit() {
					b.skip(4);
				}
				if i == 0 {
					s.operating_point_idc = idc;
					s.level_idx = level;
					s.tier = tier;
				}
				s.operating_points.push((idc, model));
			}
		}
		s.frame_width_bits = b.bits(4) + 1;
		s.frame_height_bits = b.bits(4) + 1;
		s.max_frame_width = b.bits(s.frame_width_bits) + 1;
		s.max_frame_height = b.bits(s.frame_height_bits) + 1;
		if !s.reduced_still_picture_header {
			s.frame_id_numbers_present = b.bit();
		}
		if s.frame_id_numbers_present {
			s.delta_frame_id_length = b.bits(4) + 2;
			s.frame_id_length = b.bits(3) + 1 + s.delta_frame_id_length;
		}
		s.use_128x128_superblock = b.bit();
		s.enable_filter_intra = b.bit();
		s.enable_intra_edge_filter = b.bit();
		s.seq_force_screen_content_tools = 2;
		s.seq_force_integer_mv = 2;
		if !s.reduced_still_picture_header {
			s.enable_interintra_compound = b.bit();
			s.enable_masked_compound = b.bit();
			s.enable_warped_motion = b.bit();
			s.enable_dual_filter = b.bit();
			s.enable_order_hint = b.bit();
			if s.enable_order_hint {
				s.enable_jnt_comp = b.bit();
				s.enable_ref_frame_mvs = b.bit();
			}
			s.seq_force_screen_content_tools = if b.bit() { 2 } else { b.bits(1) as u8 };
			if s.seq_force_screen_content_tools > 0 {
				s.seq_force_integer_mv = if b.bit() { 2 } else { b.bits(1) as u8 };
			}
			if s.enable_order_hint {
				s.order_hint_bits = b.bits(3) + 1;
			}
		}
		s.enable_superres = b.bit();
		s.enable_cdef = b.bit();
		s.enable_restoration = b.bit();
		s.color = color_config(&mut b, s.profile)?;
		s.film_grain_params_present = b.bit();
		check(!b.overrun(), "av1: truncated sequence header")?;
		Ok(s)
	}

	/// `NumPlanes`.
	pub fn num_planes(&self) -> usize {
		self.color.num_planes()
	}
}

fn color_config(b: &mut BitReader, profile: u8) -> Res<ColorConfig> {
	let mut c = ColorConfig { bit_depth: 8, ..Default::default() };
	let high = b.bit();
	if profile == 2 && high {
		c.bit_depth = if b.bit() { 12 } else { 10 };
	} else if high {
		c.bit_depth = 10;
	}
	c.mono_chrome = profile != 1 && b.bit();
	let described = b.bit();
	(c.color_primaries, c.transfer_characteristics, c.matrix_coefficients) = (2, 2, 2);
	if described {
		c.color_primaries = b.bits(8) as u8;
		c.transfer_characteristics = b.bits(8) as u8;
		c.matrix_coefficients = b.bits(8) as u8;
	}
	if c.mono_chrome {
		c.color_range = b.bit();
		c.subsampling_x = true;
		c.subsampling_y = true;
		return Ok(c);
	}
	if c.color_primaries == 1 && c.transfer_characteristics == 13 && c.matrix_coefficients == 0 {
		// sRGB.
		c.color_range = true;
	} else {
		c.color_range = b.bit();
		match profile {
			0 => (c.subsampling_x, c.subsampling_y) = (true, true),
			1 => {}
			_ if c.bit_depth == 12 => {
				c.subsampling_x = b.bit();
				c.subsampling_y = c.subsampling_x && b.bit();
			}
			_ => c.subsampling_x = true,
		}
		if c.subsampling_x && c.subsampling_y {
			c.chroma_sample_position = b.bits(2) as u8;
		}
	}
	c.separate_uv_delta_q = b.bit();
	Ok(c)
}

/// Segmentation parameters (§5.9.14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Segmentation {
	pub enabled: bool,
	pub update_map: bool,
	pub temporal_update: bool,
	pub update_data: bool,
	pub feature_enabled: [[bool; 8]; 8],
	pub feature_data: [[i16; 8]; 8],
}

impl Segmentation {
	/// `FeatureEnabled[s]` as a bit mask.
	pub fn feature_mask(&self, segment: usize) -> u8 {
		self.feature_enabled[segment].iter().enumerate().fold(0, |m, (j, &e)| m | (u8::from(e) << j))
	}
}

/// Film grain parameters (§5.9.30).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilmGrain {
	pub apply_grain: bool,
	pub grain_seed: u16,
	pub update_grain: bool,
	pub num_y_points: u8,
	pub point_y_value: [u8; 14],
	pub point_y_scaling: [u8; 14],
	pub chroma_scaling_from_luma: bool,
	pub num_cb_points: u8,
	pub point_cb_value: [u8; 10],
	pub point_cb_scaling: [u8; 10],
	pub num_cr_points: u8,
	pub point_cr_value: [u8; 10],
	pub point_cr_scaling: [u8; 10],
	pub grain_scaling_minus_8: u8,
	pub ar_coeff_lag: u8,
	/// `ar_coeffs_*_plus_128 - 128`.
	pub ar_coeffs_y: [i8; 24],
	pub ar_coeffs_cb: [i8; 25],
	pub ar_coeffs_cr: [i8; 25],
	pub ar_coeff_shift_minus_6: u8,
	pub grain_scale_shift: u8,
	pub cb_mult: u8,
	pub cb_luma_mult: u8,
	pub cb_offset: u16,
	pub cr_mult: u8,
	pub cr_luma_mult: u8,
	pub cr_offset: u16,
	pub overlap_flag: bool,
	pub clip_to_restricted_range: bool,
}

/// Global motion types.
pub const IDENTITY: u8 = 0;
pub const TRANSLATION: u8 = 1;
pub const ROTZOOM: u8 = 2;
pub const AFFINE: u8 = 3;

/// One reference's global motion (§5.9.24).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalMotion {
	pub kind: u8,
	pub params: [i32; 6],
	/// `!warpValid` from the shear setup (§7.11.3.6): the hardware APIs
	/// take it as `invalid` / `wminvalid`.
	pub invalid: bool,
}

impl Default for GlobalMotion {
	fn default() -> Self {
		Self { kind: IDENTITY, params: DEFAULT_GM, invalid: false }
	}
}

const DEFAULT_GM: [i32; 6] = [0, 0, 1 << WARPEDMODEL_PREC_BITS, 0, 0, 1 << WARPEDMODEL_PREC_BITS];

/// Tile layout (§5.9.15).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TileInfo {
	pub uniform: bool,
	pub cols: u32,
	pub rows: u32,
	pub cols_log2: u32,
	pub rows_log2: u32,
	/// `MiColStarts` / `MiRowStarts` (cols + 1, rows + 1 entries).
	pub mi_col_starts: Vec<u32>,
	pub mi_row_starts: Vec<u32>,
	pub context_update_tile_id: u32,
	pub tile_size_bytes: u32,
}

impl TileInfo {
	/// Tile widths in superblocks (`width_in_sbs_minus_1 + 1`).
	pub fn widths_sb(&self, sb_shift: u32) -> Vec<u32> {
		self.mi_col_starts.windows(2).map(|w| (w[1] - w[0]).div_ceil(1 << sb_shift)).collect()
	}

	pub fn heights_sb(&self, sb_shift: u32) -> Vec<u32> {
		self.mi_row_starts.windows(2).map(|w| (w[1] - w[0]).div_ceil(1 << sb_shift)).collect()
	}
}

/// The uncompressed frame header (§5.9), with the derived values the
/// hardware APIs want.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FrameHeader {
	pub show_existing_frame: bool,
	pub frame_to_show_map_idx: u8,
	pub frame_type: FrameType,
	pub show_frame: bool,
	pub showable_frame: bool,
	pub error_resilient_mode: bool,
	pub disable_cdf_update: bool,
	pub allow_screen_content_tools: bool,
	pub force_integer_mv: bool,
	pub current_frame_id: u32,
	pub frame_size_override_flag: bool,
	pub order_hint: u32,
	pub primary_ref_frame: u8,
	pub refresh_frame_flags: u8,
	/// `ref_order_hint[i]` when signalled (error resilient mode).
	pub ref_order_hint: [u32; NUM_REF_FRAMES],
	pub frame_width: u32,
	pub frame_height: u32,
	pub upscaled_width: u32,
	pub render_width: u32,
	pub render_height: u32,
	pub use_superres: bool,
	/// `SuperresDenom` (8 without superres).
	pub superres_denom: u32,
	pub mi_cols: u32,
	pub mi_rows: u32,
	pub allow_intrabc: bool,
	pub frame_refs_short_signaling: bool,
	/// Slots of LAST..ALTREF.
	pub ref_frame_idx: [u8; REFS_PER_FRAME],
	pub allow_high_precision_mv: bool,
	/// 0..=3, or 4 = switchable.
	pub interpolation_filter: u8,
	pub is_motion_mode_switchable: bool,
	pub use_ref_frame_mvs: bool,
	/// `OrderHints[LAST..=ALTREF]` (index 0 unused).
	pub order_hints: [u32; 8],
	pub ref_frame_sign_bias: [bool; 8],
	pub disable_frame_end_update_cdf: bool,
	pub tile_info: TileInfo,
	pub base_q_idx: u8,
	pub delta_q_y_dc: i8,
	pub delta_q_u_dc: i8,
	pub delta_q_u_ac: i8,
	pub delta_q_v_dc: i8,
	pub delta_q_v_ac: i8,
	pub using_qmatrix: bool,
	pub qm_y: u8,
	pub qm_u: u8,
	pub qm_v: u8,
	pub segmentation: Segmentation,
	pub delta_q_present: bool,
	pub delta_q_res: u8,
	pub delta_lf_present: bool,
	pub delta_lf_res: u8,
	pub delta_lf_multi: bool,
	pub coded_lossless: bool,
	pub all_lossless: bool,
	pub loop_filter_level: [u8; 4],
	pub loop_filter_sharpness: u8,
	pub loop_filter_delta_enabled: bool,
	pub loop_filter_delta_update: bool,
	pub loop_filter_ref_deltas: [i8; 8],
	pub loop_filter_mode_deltas: [i8; 2],
	pub cdef_damping_minus_3: u8,
	pub cdef_bits: u8,
	/// As coded: primary 0..=15, secondary 0..=3 (3 means 4).
	pub cdef_y_pri_strength: [u8; 8],
	pub cdef_y_sec_strength: [u8; 8],
	pub cdef_uv_pri_strength: [u8; 8],
	pub cdef_uv_sec_strength: [u8; 8],
	/// `FrameRestorationType`: 0 none, 1 Wiener, 2 self-guided, 3
	/// switchable.
	pub lr_type: [u8; 3],
	pub lr_unit_shift: u8,
	pub lr_uv_shift: u8,
	/// 0 ONLY_4X4, 1 TX_MODE_LARGEST, 2 TX_MODE_SELECT.
	pub tx_mode: u8,
	pub reference_select: bool,
	pub skip_mode_present: bool,
	pub skip_mode_frame: [u8; 2],
	pub allow_warped_motion: bool,
	pub reduced_tx_set: bool,
	/// Global motion of LAST..ALTREF (index 0 unused).
	pub global_motion: [GlobalMotion; 8],
	pub film_grain: FilmGrain,
	/// Bytes of the frame header in its OBU.
	pub header_bytes: usize,
}

impl FrameHeader {
	pub fn intra(&self) -> bool {
		matches!(self.frame_type, FrameType::Key | FrameType::IntraOnly)
	}
}

/// What one reference slot remembers (§7.20).
#[derive(Debug, Clone, Default)]
pub struct RefSlot {
	pub valid: bool,
	pub frame_id: u32,
	pub upscaled_width: u32,
	pub frame_width: u32,
	pub frame_height: u32,
	pub render_width: u32,
	pub render_height: u32,
	pub mi_cols: u32,
	pub mi_rows: u32,
	pub frame_type: FrameType,
	pub order_hint: u32,
	pub saved_order_hints: [u32; 8],
	pub gm: [GlobalMotion; 8],
	pub loop_filter_ref_deltas: [i8; 8],
	pub loop_filter_mode_deltas: [i8; 2],
	pub segmentation: Segmentation,
	pub film_grain: FilmGrain,
	pub bit_depth: u8,
	pub subsampling: (bool, bool),
	/// The frame was showable (`showable_frame`), for show_existing_frame.
	pub showable: bool,
	/// The frame's `disable_frame_end_update_cdf` (Vulkan's reference info).
	pub disable_frame_end_update_cdf: bool,
}

/// One tile's data inside a temporal unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileData {
	/// Byte range in the temporal unit.
	pub offset: usize,
	pub size: usize,
	pub row: u32,
	pub col: u32,
}

/// A frame of a temporal unit: its header and tiles, or a
/// `show_existing_frame`.
#[derive(Debug, Clone)]
pub struct Av1Frame {
	pub header: FrameHeader,
	pub tiles: Vec<TileData>,
	/// The reference slots as this frame saw them (before its refresh).
	pub refs: Box<[RefSlot; NUM_REF_FRAMES]>,
}

const DEFAULT_REF_DELTAS: [i8; 8] = [1, 0, 0, 0, -1, 0, -1, -1];

/// Parses temporal units and keeps the state between frames.
#[derive(Debug, Clone, Default)]
pub struct Av1Parser {
	pub seq: Option<SequenceHeader>,
	pub refs: Box<[RefSlot; NUM_REF_FRAMES]>,
	current: Option<Av1Frame>,
}

/// Segmentation feature bits, signedness and limits (§5.9.14).
const SEG_BITS: [u32; 8] = [8, 6, 6, 6, 6, 3, 0, 0];
const SEG_SIGNED: [bool; 8] = [true, true, true, true, true, false, false, false];
const SEG_MAX: [i16; 8] = [255, 63, 63, 63, 63, 7, 0, 0];

impl Av1Parser {
	pub fn new() -> Self {
		Self::default()
	}

	/// Primes the sequence header from `av1C` (its `configOBUs`) or raw
	/// OBUs.
	pub fn prime(&mut self, extradata: &[u8]) {
		let obus = if extradata.first() == Some(&0x81) && extradata.len() > 4 {
			&extradata[4..]
		} else {
			extradata
		};
		let _ = self.parse(obus);
	}

	/// Drops everything but the sequence header (after a seek).
	pub fn reset(&mut self) {
		*self.refs = Default::default();
		self.current = None;
	}

	/// Parses one temporal unit (low-overhead OBUs with size fields) into
	/// its frames. A frame whose tiles are incomplete is dropped.
	pub fn parse(&mut self, data: &[u8]) -> Res<Vec<Av1Frame>> {
		let mut out = Vec::new();
		let mut at = 0;
		while at < data.len() {
			let h = data[at];
			check(h & 0x80 == 0, "av1: forbidden bit set")?;
			let kind = (h >> 3) & 0xF;
			let ext = h & 4 != 0;
			let has_size = h & 2 != 0;
			let mut p = at + 1;
			let (mut tid, mut sid) = (0, 0);
			if ext {
				let e = *data.get(p).ok_or(HeaderError("av1: truncated OBU header"))?;
				tid = e >> 5;
				sid = (e >> 3) & 3;
				p += 1;
			}
			let size = if has_size {
				let (v, n) = leb128(&data[p.min(data.len())..]).ok_or(HeaderError("av1: bad OBU size"))?;
				p += n;
				usize::try_from(v).map_err(|_| HeaderError("av1: bad OBU size"))?
			} else {
				data.len() - p.min(data.len())
			};
			let end = p
				.checked_add(size)
				.filter(|&e| e <= data.len())
				.ok_or(HeaderError("av1: truncated OBU"))?;
			at = end;
			// Operating point 0 only.
			if let Some(seq) = &self.seq {
				let idc = seq.operating_point_idc;
				if ext && idc != 0 && (idc >> tid & 1 == 0 || idc >> (sid + 8) & 1 == 0) {
					continue;
				}
			}
			let payload = &data[p..end];
			match kind {
				obu::SEQUENCE_HEADER => {
					let seq = SequenceHeader::parse(payload)?;
					if self.seq.as_ref() != Some(&seq) {
						self.seq = Some(seq);
					}
				}
				obu::TEMPORAL_DELIMITER => self.current = None,
				obu::FRAME_HEADER | obu::REDUNDANT_FRAME_HEADER | obu::FRAME => {
					if self.current.is_some() {
						// frame_header_copy(): nothing new.
						if kind == obu::FRAME {
							return Err(HeaderError("av1: frame OBU inside a frame"));
						}
						continue;
					}
					let header = self.frame_header(payload, tid, sid)?;
					let refs = self.refs.clone();
					if header.show_existing_frame {
						self.show_existing(&header);
						out.push(Av1Frame { header, tiles: Vec::new(), refs });
						continue;
					}
					let n = header.header_bytes;
					self.current = Some(Av1Frame { header, tiles: Vec::new(), refs });
					if kind == obu::FRAME {
						if let Some(f) = self.tile_group(data, p + n, end)? {
							out.push(f);
						}
					}
				}
				obu::TILE_GROUP => {
					if let Some(f) = self.tile_group(data, p, end)? {
						out.push(f);
					}
				}
				obu::TILE_LIST => {
					return Err(HeaderError("av1: large scale tile (tile lists) is not supported"));
				}
				_ => {}
			}
		}
		Ok(out)
	}

	fn tile_group(&mut self, data: &[u8], start: usize, end: usize) -> Res<Option<Av1Frame>> {
		let Some(cur) = self.current.as_mut() else {
			return Err(HeaderError("av1: tile group without a frame header"));
		};
		let ti = &cur.header.tile_info;
		let num_tiles = ti.cols * ti.rows;
		let mut b = BitReader::new(&data[start..end]);
		let flag = num_tiles > 1 && b.bit();
		let (tg_start, tg_end) = if flag {
			let n = ti.cols_log2 + ti.rows_log2;
			(b.bits(n), b.bits(n))
		} else {
			(0, num_tiles - 1)
		};
		b.align();
		check(!b.overrun() && tg_start <= tg_end && tg_end < num_tiles, "av1: invalid tile group")?;
		check(tg_start as usize == cur.tiles.len(), "av1: tile group out of order")?;
		let mut at = start + b.pos() / 8;
		for tile in tg_start..=tg_end {
			let size = if tile == tg_end {
				end - at
			} else {
				let n = ti.tile_size_bytes as usize;
				let s = le(&data[at..end], n).ok_or(HeaderError("av1: truncated tile size"))? as usize + 1;
				at += n;
				check(s <= end - at, "av1: tile larger than its group")?;
				s
			};
			cur.tiles.push(TileData { offset: at, size, row: tile / ti.cols, col: tile % ti.cols });
			at += size;
		}
		if tg_end == num_tiles - 1 {
			let frame = self.current.take().expect("checked");
			self.refresh(&frame.header);
			return Ok(Some(frame));
		}
		Ok(None)
	}

	/// The reference frame update process (§7.20).
	fn refresh(&mut self, h: &FrameHeader) {
		let seq = self.seq.as_ref().expect("frame header needs a sequence header");
		for i in 0..NUM_REF_FRAMES {
			if h.refresh_frame_flags >> i & 1 == 1 {
				self.refs[i] = RefSlot {
					valid: true,
					frame_id: h.current_frame_id,
					upscaled_width: h.upscaled_width,
					frame_width: h.frame_width,
					frame_height: h.frame_height,
					render_width: h.render_width,
					render_height: h.render_height,
					mi_cols: h.mi_cols,
					mi_rows: h.mi_rows,
					frame_type: h.frame_type,
					order_hint: h.order_hint,
					saved_order_hints: h.order_hints,
					gm: h.global_motion,
					loop_filter_ref_deltas: h.loop_filter_ref_deltas,
					loop_filter_mode_deltas: h.loop_filter_mode_deltas,
					segmentation: h.segmentation,
					film_grain: h.film_grain,
					bit_depth: seq.color.bit_depth,
					subsampling: (seq.color.subsampling_x, seq.color.subsampling_y),
					showable: h.showable_frame,
					disable_frame_end_update_cdf: h.disable_frame_end_update_cdf,
				};
			}
		}
	}

	/// `show_existing_frame` of a key frame refreshes every slot with it
	/// (§7.21).
	fn show_existing(&mut self, h: &FrameHeader) {
		let slot = &self.refs[usize::from(h.frame_to_show_map_idx)];
		if slot.frame_type == FrameType::Key {
			let shown = RefSlot { showable: false, ..slot.clone() };
			for r in self.refs.iter_mut() {
				*r = shown.clone();
			}
		} else {
			self.refs[usize::from(h.frame_to_show_map_idx)].showable = false;
		}
	}

	fn relative_dist(&self, a: u32, b: u32) -> i32 {
		let seq = self.seq.as_ref().expect("sequence header");
		if !seq.enable_order_hint {
			return 0;
		}
		let bits = seq.order_hint_bits;
		let diff = a as i32 - b as i32;
		let m = 1i32 << (bits - 1);
		(diff & (m - 1)) - (diff & m)
	}

	/// `uncompressed_header()` (§5.9.2).
	fn frame_header(&mut self, data: &[u8], temporal_id: u8, spatial_id: u8) -> Res<FrameHeader> {
		let seq = self.seq.clone().ok_or(HeaderError("av1: frame before the sequence header"))?;
		let mut b = BitReader::new(data);
		let mut h = FrameHeader { superres_denom: 8, ..Default::default() };
		let id_len = seq.frame_id_length;
		let all_frames = 0xFFu8;
		let frame_is_intra;
		if seq.reduced_still_picture_header {
			h.frame_type = FrameType::Key;
			frame_is_intra = true;
			h.show_frame = true;
		} else {
			h.show_existing_frame = b.bit();
			if h.show_existing_frame {
				h.frame_to_show_map_idx = b.bits(3) as u8;
				if seq.decoder_model_info_present && !seq.equal_picture_interval {
					b.skip(seq.frame_presentation_time_length as usize);
				}
				if seq.frame_id_numbers_present {
					b.skip(id_len as usize);
				}
				let slot = &self.refs[usize::from(h.frame_to_show_map_idx)];
				check(slot.valid, "av1: show_existing_frame of an empty slot")?;
				h.frame_type = slot.frame_type;
				h.show_frame = true;
				if h.frame_type == FrameType::Key {
					h.refresh_frame_flags = all_frames;
				}
				h.film_grain = slot.film_grain;
				h.frame_width = slot.frame_width;
				h.frame_height = slot.frame_height;
				h.upscaled_width = slot.upscaled_width;
				h.render_width = slot.render_width;
				h.render_height = slot.render_height;
				h.order_hint = slot.order_hint;
				check(!b.overrun(), "av1: truncated frame header")?;
				h.header_bytes = b.pos().div_ceil(8);
				return Ok(h);
			}
			h.frame_type = match b.bits(2) {
				0 => FrameType::Key,
				1 => FrameType::Inter,
				2 => FrameType::IntraOnly,
				_ => FrameType::Switch,
			};
			frame_is_intra = h.intra();
			h.show_frame = b.bit();
			if h.show_frame && seq.decoder_model_info_present && !seq.equal_picture_interval {
				b.skip(seq.frame_presentation_time_length as usize);
			}
			h.showable_frame = if h.show_frame { h.frame_type != FrameType::Key } else { b.bit() };
			h.error_resilient_mode = h.frame_type == FrameType::Switch
				|| (h.frame_type == FrameType::Key && h.show_frame)
				|| b.bit();
		}
		if h.frame_type == FrameType::Key && h.show_frame {
			for r in self.refs.iter_mut() {
				r.valid = false;
				r.order_hint = 0;
			}
		}
		h.disable_cdf_update = b.bit();
		h.allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
			b.bit()
		} else {
			seq.seq_force_screen_content_tools == 1
		};
		if h.allow_screen_content_tools {
			h.force_integer_mv =
				if seq.seq_force_integer_mv == 2 { b.bit() } else { seq.seq_force_integer_mv == 1 };
		}
		if frame_is_intra {
			h.force_integer_mv = true;
		}
		if seq.frame_id_numbers_present {
			h.current_frame_id = b.bits(id_len);
			// mark_ref_frames(): slots too old for the frame id window.
			let diff_len = seq.delta_frame_id_length;
			for r in self.refs.iter_mut() {
				if h.frame_type == FrameType::Key && h.show_frame {
					continue;
				}
				let cur = h.current_frame_id;
				let limit = 1u32 << diff_len;
				if cur > limit {
					if r.frame_id > cur || r.frame_id < cur - limit {
						r.valid = false;
					}
				} else if r.frame_id > cur && r.frame_id < (1 << id_len) + cur - limit {
					r.valid = false;
				}
			}
		}
		h.frame_size_override_flag = if h.frame_type == FrameType::Switch {
			true
		} else {
			!seq.reduced_still_picture_header && b.bit()
		};
		h.order_hint = b.bits(seq.order_hint_bits);
		h.primary_ref_frame =
			if frame_is_intra || h.error_resilient_mode { PRIMARY_REF_NONE } else { b.bits(3) as u8 };
		if seq.decoder_model_info_present && b.bit() {
			for &(idc, model) in &seq.operating_points {
				if model {
					let in_t = idc >> temporal_id & 1 == 1;
					let in_s = idc >> (spatial_id + 8) & 1 == 1;
					if idc == 0 || (in_t && in_s) {
						b.skip(seq.buffer_removal_time_length as usize);
					}
				}
			}
		}
		h.refresh_frame_flags =
			if h.frame_type == FrameType::Switch || (h.frame_type == FrameType::Key && h.show_frame) {
				all_frames
			} else {
				b.bits(8) as u8
			};
		if (!frame_is_intra || h.refresh_frame_flags != all_frames)
			&& h.error_resilient_mode
			&& seq.enable_order_hint
		{
			for i in 0..NUM_REF_FRAMES {
				h.ref_order_hint[i] = b.bits(seq.order_hint_bits);
				if h.ref_order_hint[i] != self.refs[i].order_hint {
					self.refs[i].valid = false;
					self.refs[i].order_hint = h.ref_order_hint[i];
				}
			}
		}
		if frame_is_intra {
			self.frame_size(&mut b, &seq, &mut h)?;
			render_size(&mut b, &mut h);
			if h.allow_screen_content_tools && h.upscaled_width == h.frame_width {
				h.allow_intrabc = b.bit();
			}
		} else {
			let short_signaling = seq.enable_order_hint && b.bit();
			h.frame_refs_short_signaling = short_signaling;
			if short_signaling {
				let last = b.bits(3) as u8;
				let gold = b.bits(3) as u8;
				h.ref_frame_idx = self.set_frame_refs(last, gold, h.order_hint)?;
			}
			for i in 0..REFS_PER_FRAME {
				if !short_signaling {
					h.ref_frame_idx[i] = b.bits(3) as u8;
				}
				if seq.frame_id_numbers_present {
					b.skip(seq.delta_frame_id_length as usize);
				}
			}
			for &i in &h.ref_frame_idx {
				check(self.refs[usize::from(i)].valid, "av1: reference to an empty slot")?;
			}
			if h.frame_size_override_flag && !h.error_resilient_mode {
				// frame_size_with_refs().
				let mut found = false;
				for i in 0..REFS_PER_FRAME {
					if b.bit() {
						let r = &self.refs[usize::from(h.ref_frame_idx[i])];
						h.upscaled_width = r.upscaled_width;
						h.frame_width = h.upscaled_width;
						h.frame_height = r.frame_height;
						h.render_width = r.render_width;
						h.render_height = r.render_height;
						found = true;
						break;
					}
				}
				if found {
					superres_params(&mut b, &seq, &mut h);
					compute_image_size(&mut h);
				} else {
					self.frame_size(&mut b, &seq, &mut h)?;
					render_size(&mut b, &mut h);
				}
			} else {
				self.frame_size(&mut b, &seq, &mut h)?;
				render_size(&mut b, &mut h);
			}
			h.allow_high_precision_mv = !h.force_integer_mv && b.bit();
			h.interpolation_filter = if b.bit() { 4 } else { b.bits(2) as u8 };
			h.is_motion_mode_switchable = b.bit();
			h.use_ref_frame_mvs = !h.error_resilient_mode && seq.enable_ref_frame_mvs && b.bit();
			for i in 0..REFS_PER_FRAME {
				let hint = self.refs[usize::from(h.ref_frame_idx[i])].order_hint;
				h.order_hints[LAST_FRAME + i] = hint;
				h.ref_frame_sign_bias[LAST_FRAME + i] =
					seq.enable_order_hint && self.relative_dist(hint, h.order_hint) > 0;
			}
		}
		check(
			h.frame_width <= seq.max_frame_width && h.frame_height <= seq.max_frame_height,
			"av1: frame larger than the sequence allows",
		)?;
		h.disable_frame_end_update_cdf =
			seq.reduced_still_picture_header || h.disable_cdf_update || b.bit();

		// load_previous() / setup_past_independence().
		let (prev_gm, prev_ref_deltas, prev_mode_deltas, prev_seg) =
			if h.primary_ref_frame == PRIMARY_REF_NONE {
				([GlobalMotion::default(); 8], DEFAULT_REF_DELTAS, [0; 2], Segmentation::default())
			} else {
				let r = &self.refs[usize::from(h.ref_frame_idx[usize::from(h.primary_ref_frame)])];
				(r.gm, r.loop_filter_ref_deltas, r.loop_filter_mode_deltas, r.segmentation)
			};
		h.loop_filter_ref_deltas = prev_ref_deltas;
		h.loop_filter_mode_deltas = prev_mode_deltas;

		h.tile_info = tile_info(&mut b, &seq, &h)?;
		quantization_params(&mut b, &seq, &mut h);
		segmentation_params(&mut b, &mut h, prev_seg);
		h.delta_q_res = 0;
		h.delta_q_present = h.base_q_idx > 0 && b.bit();
		if h.delta_q_present {
			h.delta_q_res = b.bits(2) as u8;
		}
		if h.delta_q_present {
			h.delta_lf_present = !h.allow_intrabc && b.bit();
			if h.delta_lf_present {
				h.delta_lf_res = b.bits(2) as u8;
				h.delta_lf_multi = b.bit();
			}
		}
		h.coded_lossless = (0..8).all(|s| {
			let q = qindex(&h, s);
			q == 0
				&& h.delta_q_y_dc == 0
				&& h.delta_q_u_ac == 0
				&& h.delta_q_u_dc == 0
				&& h.delta_q_v_ac == 0
				&& h.delta_q_v_dc == 0
		});
		h.all_lossless = h.coded_lossless && h.frame_width == h.upscaled_width;
		loop_filter_params(&mut b, &seq, &mut h);
		cdef_params(&mut b, &seq, &mut h);
		lr_params(&mut b, &seq, &mut h);
		h.tx_mode = if h.coded_lossless {
			0
		} else if b.bit() {
			2
		} else {
			1
		};
		h.reference_select = !frame_is_intra && b.bit();
		self.skip_mode_params(&mut b, &seq, &mut h);
		h.allow_warped_motion =
			!frame_is_intra && !h.error_resilient_mode && seq.enable_warped_motion && b.bit();
		h.reduced_tx_set = b.bit();
		global_motion_params(&mut b, &mut h, &prev_gm, frame_is_intra);
		self.film_grain_params(&mut b, &seq, &mut h)?;
		check(!b.overrun(), "av1: truncated frame header")?;
		h.header_bytes = b.pos().div_ceil(8);
		Ok(h)
	}

	fn frame_size(&self, b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) -> Res<()> {
		if h.frame_size_override_flag {
			h.frame_width = b.bits(seq.frame_width_bits) + 1;
			h.frame_height = b.bits(seq.frame_height_bits) + 1;
		} else {
			h.frame_width = seq.max_frame_width;
			h.frame_height = seq.max_frame_height;
		}
		superres_params(b, seq, h);
		compute_image_size(h);
		Ok(())
	}

	/// `set_frame_refs()` (§7.8).
	fn set_frame_refs(&self, last: u8, gold: u8, order_hint: u32) -> Res<[u8; REFS_PER_FRAME]> {
		let seq = self.seq.as_ref().expect("sequence header");
		let mut idx = [-1i32; REFS_PER_FRAME];
		idx[0] = i32::from(last);
		idx[GOLDEN_FRAME - LAST_FRAME] = i32::from(gold);
		let mut used = [false; NUM_REF_FRAMES];
		used[usize::from(last)] = true;
		used[usize::from(gold)] = true;
		let cur = 1i32 << (seq.order_hint_bits - 1);
		let shifted: Vec<i32> =
			self.refs.iter().map(|r| cur + self.relative_dist(r.order_hint, order_hint)).collect();
		check(
			shifted[usize::from(last)] < cur && shifted[usize::from(gold)] < cur,
			"av1: invalid short reference signaling",
		)?;
		let find = |used: &[bool; 8], backward: bool, latest: bool| -> Option<usize> {
			let mut best: Option<(usize, i32)> = None;
			for (i, &hint) in shifted.iter().enumerate() {
				if used[i] || (hint >= cur) != backward {
					continue;
				}
				let better = match best {
					None => true,
					Some((_, b)) if latest => hint >= b,
					Some((_, b)) => hint < b,
				};
				if better {
					best = Some((i, hint));
				}
			}
			best.map(|(i, _)| i)
		};
		if let Some(r) = find(&used, true, true) {
			idx[ALTREF_FRAME - LAST_FRAME] = r as i32;
			used[r] = true;
		}
		if let Some(r) = find(&used, true, false) {
			idx[BWDREF_FRAME - LAST_FRAME] = r as i32;
			used[r] = true;
		}
		if let Some(r) = find(&used, true, false) {
			idx[ALTREF2_FRAME - LAST_FRAME] = r as i32;
			used[r] = true;
		}
		for rf in [2, 3, BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME] {
			if idx[rf - LAST_FRAME] < 0 {
				if let Some(r) = find(&used, false, true) {
					idx[rf - LAST_FRAME] = r as i32;
					used[r] = true;
				}
			}
		}
		let mut earliest: Option<(usize, i32)> = None;
		for (i, &hint) in shifted.iter().enumerate() {
			if earliest.is_none_or(|(_, e)| hint < e) {
				earliest = Some((i, hint));
			}
		}
		let fallback = earliest.map_or(0, |(i, _)| i as i32);
		Ok(idx.map(|v| if v < 0 { fallback } else { v } as u8))
	}

	fn skip_mode_params(&self, b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) {
		h.skip_mode_present = false;
		if h.intra() || !h.reference_select || !seq.enable_order_hint {
			return;
		}
		let hint_of = |i: usize| self.refs[usize::from(h.ref_frame_idx[i])].order_hint;
		// (reference index, order hint) of the nearest forward/backward refs.
		type Nearest = Option<(usize, u32)>;
		let (mut fwd, mut bwd): (Nearest, Nearest) = (None, None);
		for i in 0..REFS_PER_FRAME {
			let r = hint_of(i);
			if self.relative_dist(r, h.order_hint) < 0 {
				if fwd.is_none_or(|(_, f)| self.relative_dist(r, f) > 0) {
					fwd = Some((i, r));
				}
			} else if self.relative_dist(r, h.order_hint) > 0
				&& bwd.is_none_or(|(_, bh)| self.relative_dist(r, bh) < 0)
			{
				bwd = Some((i, r));
			}
		}
		let pair = match (fwd, bwd) {
			(None, _) => None,
			(Some((f, _)), Some((k, _))) => Some((f, k)),
			(Some((f, fh)), None) => {
				let mut second: Option<(usize, u32)> = None;
				for i in 0..REFS_PER_FRAME {
					let r = hint_of(i);
					if self.relative_dist(r, fh) < 0
						&& second.is_none_or(|(_, s)| self.relative_dist(r, s) > 0)
					{
						second = Some((i, r));
					}
				}
				second.map(|(s, _)| (f, s))
			}
		};
		if let Some((a, c)) = pair {
			h.skip_mode_frame = [(LAST_FRAME + a.min(c)) as u8, (LAST_FRAME + a.max(c)) as u8];
			h.skip_mode_present = b.bit();
		}
	}

	fn film_grain_params(
		&self,
		b: &mut BitReader,
		seq: &SequenceHeader,
		h: &mut FrameHeader,
	) -> Res<()> {
		h.film_grain = FilmGrain::default();
		if !seq.film_grain_params_present || (!h.show_frame && !h.showable_frame) {
			return Ok(());
		}
		let g = &mut h.film_grain;
		g.apply_grain = b.bit();
		if !g.apply_grain {
			*g = FilmGrain::default();
			return Ok(());
		}
		g.grain_seed = b.bits(16) as u16;
		g.update_grain = h.frame_type != FrameType::Inter || b.bit();
		if !g.update_grain {
			let idx = b.bits(3) as usize;
			check(h.ref_frame_idx.contains(&(idx as u8)), "av1: film grain from an unused reference")?;
			let seed = g.grain_seed;
			*g = self.refs[idx].film_grain;
			g.grain_seed = seed;
			g.update_grain = false;
			return Ok(());
		}
		g.num_y_points = b.bits(4) as u8;
		check(g.num_y_points <= 14, "av1: too many film grain luma points")?;
		for i in 0..usize::from(g.num_y_points) {
			g.point_y_value[i] = b.bits(8) as u8;
			g.point_y_scaling[i] = b.bits(8) as u8;
		}
		let c = &seq.color;
		g.chroma_scaling_from_luma = !c.mono_chrome && b.bit();
		if c.mono_chrome
			|| g.chroma_scaling_from_luma
			|| (c.subsampling_x && c.subsampling_y && g.num_y_points == 0)
		{
			g.num_cb_points = 0;
			g.num_cr_points = 0;
		} else {
			g.num_cb_points = b.bits(4) as u8;
			check(g.num_cb_points <= 10, "av1: too many film grain cb points")?;
			for i in 0..usize::from(g.num_cb_points) {
				g.point_cb_value[i] = b.bits(8) as u8;
				g.point_cb_scaling[i] = b.bits(8) as u8;
			}
			g.num_cr_points = b.bits(4) as u8;
			check(g.num_cr_points <= 10, "av1: too many film grain cr points")?;
			for i in 0..usize::from(g.num_cr_points) {
				g.point_cr_value[i] = b.bits(8) as u8;
				g.point_cr_scaling[i] = b.bits(8) as u8;
			}
		}
		g.grain_scaling_minus_8 = b.bits(2) as u8;
		g.ar_coeff_lag = b.bits(2) as u8;
		let lag = usize::from(g.ar_coeff_lag);
		let pos_luma = 2 * lag * (lag + 1);
		let pos_chroma = if g.num_y_points > 0 { pos_luma + 1 } else { pos_luma };
		if g.num_y_points > 0 {
			for i in 0..pos_luma {
				g.ar_coeffs_y[i] = (b.bits(8) as i32 - 128) as i8;
			}
		}
		if g.chroma_scaling_from_luma || g.num_cb_points > 0 {
			for i in 0..pos_chroma {
				g.ar_coeffs_cb[i] = (b.bits(8) as i32 - 128) as i8;
			}
		}
		if g.chroma_scaling_from_luma || g.num_cr_points > 0 {
			for i in 0..pos_chroma {
				g.ar_coeffs_cr[i] = (b.bits(8) as i32 - 128) as i8;
			}
		}
		g.ar_coeff_shift_minus_6 = b.bits(2) as u8;
		g.grain_scale_shift = b.bits(2) as u8;
		if g.num_cb_points > 0 {
			g.cb_mult = b.bits(8) as u8;
			g.cb_luma_mult = b.bits(8) as u8;
			g.cb_offset = b.bits(9) as u16;
		}
		if g.num_cr_points > 0 {
			g.cr_mult = b.bits(8) as u8;
			g.cr_luma_mult = b.bits(8) as u8;
			g.cr_offset = b.bits(9) as u16;
		}
		g.overlap_flag = b.bit();
		g.clip_to_restricted_range = b.bit();
		Ok(())
	}
}

fn superres_params(b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) {
	h.use_superres = seq.enable_superres && b.bit();
	h.superres_denom = if h.use_superres { b.bits(3) + 9 } else { 8 };
	h.upscaled_width = h.frame_width;
	h.frame_width = (h.upscaled_width * 8 + h.superres_denom / 2) / h.superres_denom;
}

fn compute_image_size(h: &mut FrameHeader) {
	h.mi_cols = 2 * h.frame_width.div_ceil(8);
	h.mi_rows = 2 * h.frame_height.div_ceil(8);
}

fn render_size(b: &mut BitReader, h: &mut FrameHeader) {
	if b.bit() {
		h.render_width = b.bits(16) + 1;
		h.render_height = b.bits(16) + 1;
	} else {
		h.render_width = h.upscaled_width;
		h.render_height = h.frame_height;
	}
}

fn tile_info(b: &mut BitReader, seq: &SequenceHeader, h: &FrameHeader) -> Res<TileInfo> {
	let (sb_cols, sb_rows, sb_shift) = if seq.use_128x128_superblock {
		(h.mi_cols.div_ceil(32), h.mi_rows.div_ceil(32), 5)
	} else {
		(h.mi_cols.div_ceil(16), h.mi_rows.div_ceil(16), 4)
	};
	let sb_size = sb_shift + 2;
	let max_tile_width_sb = 4096 >> sb_size;
	let mut max_tile_area_sb = (4096 * 2304) >> (2 * sb_size);
	let min_log2_cols = tile_log2(max_tile_width_sb, sb_cols);
	let max_log2_cols = tile_log2(1, sb_cols.min(64));
	let max_log2_rows = tile_log2(1, sb_rows.min(64));
	let min_log2_tiles = min_log2_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));
	let mut t = TileInfo { uniform: b.bit(), ..Default::default() };
	if t.uniform {
		t.cols_log2 = min_log2_cols;
		while t.cols_log2 < max_log2_cols && b.bit() {
			t.cols_log2 += 1;
		}
		let w = (sb_cols + (1 << t.cols_log2) - 1) >> t.cols_log2;
		let mut start = 0;
		while start < sb_cols {
			t.mi_col_starts.push(start << sb_shift);
			start += w;
		}
		t.mi_col_starts.push(h.mi_cols);
		t.cols = t.mi_col_starts.len() as u32 - 1;
		let min_log2_rows = min_log2_tiles.saturating_sub(t.cols_log2);
		t.rows_log2 = min_log2_rows;
		while t.rows_log2 < max_log2_rows && b.bit() {
			t.rows_log2 += 1;
		}
		let hgt = (sb_rows + (1 << t.rows_log2) - 1) >> t.rows_log2;
		let mut start = 0;
		while start < sb_rows {
			t.mi_row_starts.push(start << sb_shift);
			start += hgt;
		}
		t.mi_row_starts.push(h.mi_rows);
		t.rows = t.mi_row_starts.len() as u32 - 1;
	} else {
		let mut widest = 0;
		let mut start = 0;
		while start < sb_cols {
			check(t.mi_col_starts.len() < 64, "av1: too many tile columns")?;
			t.mi_col_starts.push(start << sb_shift);
			let max_w = (sb_cols - start).min(max_tile_width_sb);
			let size = ns(b, max_w) + 1;
			widest = widest.max(size);
			start += size;
		}
		t.mi_col_starts.push(h.mi_cols);
		t.cols = t.mi_col_starts.len() as u32 - 1;
		t.cols_log2 = tile_log2(1, t.cols);
		max_tile_area_sb = if min_log2_tiles > 0 {
			(sb_rows * sb_cols) >> (min_log2_tiles + 1)
		} else {
			sb_rows * sb_cols
		};
		let max_h = (max_tile_area_sb / widest.max(1)).max(1);
		let mut start = 0;
		while start < sb_rows {
			check(t.mi_row_starts.len() < 64, "av1: too many tile rows")?;
			t.mi_row_starts.push(start << sb_shift);
			let max = (sb_rows - start).min(max_h);
			start += ns(b, max) + 1;
		}
		t.mi_row_starts.push(h.mi_rows);
		t.rows = t.mi_row_starts.len() as u32 - 1;
		t.rows_log2 = tile_log2(1, t.rows);
	}
	if t.cols_log2 > 0 || t.rows_log2 > 0 {
		t.context_update_tile_id = b.bits(t.rows_log2 + t.cols_log2);
		t.tile_size_bytes = b.bits(2) + 1;
		check(t.context_update_tile_id < t.cols * t.rows, "av1: invalid context_update_tile_id")?;
	} else {
		t.tile_size_bytes = 4;
	}
	Ok(t)
}

fn read_delta_q(b: &mut BitReader) -> i8 {
	if b.bit() { su(b, 7) as i8 } else { 0 }
}

fn quantization_params(b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) {
	h.base_q_idx = b.bits(8) as u8;
	h.delta_q_y_dc = read_delta_q(b);
	if seq.num_planes() > 1 {
		let diff_uv = seq.color.separate_uv_delta_q && b.bit();
		h.delta_q_u_dc = read_delta_q(b);
		h.delta_q_u_ac = read_delta_q(b);
		if diff_uv {
			h.delta_q_v_dc = read_delta_q(b);
			h.delta_q_v_ac = read_delta_q(b);
		} else {
			h.delta_q_v_dc = h.delta_q_u_dc;
			h.delta_q_v_ac = h.delta_q_u_ac;
		}
	}
	h.using_qmatrix = b.bit();
	if h.using_qmatrix {
		h.qm_y = b.bits(4) as u8;
		h.qm_u = b.bits(4) as u8;
		h.qm_v = if seq.color.separate_uv_delta_q { b.bits(4) as u8 } else { h.qm_u };
	}
}

fn segmentation_params(b: &mut BitReader, h: &mut FrameHeader, prev: Segmentation) {
	let s = &mut h.segmentation;
	*s = Segmentation {
		feature_enabled: prev.feature_enabled,
		feature_data: prev.feature_data,
		..Default::default()
	};
	s.enabled = b.bit();
	if !s.enabled {
		s.feature_enabled = [[false; 8]; 8];
		s.feature_data = [[0; 8]; 8];
		return;
	}
	if h.primary_ref_frame == PRIMARY_REF_NONE {
		s.update_map = true;
		s.update_data = true;
	} else {
		s.update_map = b.bit();
		if s.update_map {
			s.temporal_update = b.bit();
		}
		s.update_data = b.bit();
	}
	if s.update_data {
		for i in 0..8 {
			for j in 0..8 {
				let enabled = b.bit();
				let mut v = 0i16;
				if enabled {
					let bits = SEG_BITS[j];
					let limit = SEG_MAX[j];
					v = if SEG_SIGNED[j] {
						(su(b, 1 + bits) as i16).clamp(-limit, limit)
					} else {
						(b.bits(bits) as i16).clamp(0, limit)
					};
				}
				s.feature_enabled[i][j] = enabled;
				s.feature_data[i][j] = v;
			}
		}
	}
}

/// `get_qindex(1, segment)`.
fn qindex(h: &FrameHeader, segment: usize) -> i32 {
	let s = &h.segmentation;
	if s.enabled && s.feature_enabled[segment][0] {
		(i32::from(h.base_q_idx) + i32::from(s.feature_data[segment][0])).clamp(0, 255)
	} else {
		i32::from(h.base_q_idx)
	}
}

fn loop_filter_params(b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) {
	if h.coded_lossless || h.allow_intrabc {
		h.loop_filter_ref_deltas = DEFAULT_REF_DELTAS;
		h.loop_filter_mode_deltas = [0; 2];
		return;
	}
	h.loop_filter_level[0] = b.bits(6) as u8;
	h.loop_filter_level[1] = b.bits(6) as u8;
	if seq.num_planes() > 1 && (h.loop_filter_level[0] != 0 || h.loop_filter_level[1] != 0) {
		h.loop_filter_level[2] = b.bits(6) as u8;
		h.loop_filter_level[3] = b.bits(6) as u8;
	}
	h.loop_filter_sharpness = b.bits(3) as u8;
	h.loop_filter_delta_enabled = b.bit();
	if h.loop_filter_delta_enabled {
		h.loop_filter_delta_update = b.bit();
		if h.loop_filter_delta_update {
			for d in h.loop_filter_ref_deltas.iter_mut() {
				if b.bit() {
					*d = su(b, 7) as i8;
				}
			}
			for d in h.loop_filter_mode_deltas.iter_mut() {
				if b.bit() {
					*d = su(b, 7) as i8;
				}
			}
		}
	}
}

fn cdef_params(b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) {
	if h.coded_lossless || h.allow_intrabc || !seq.enable_cdef {
		h.cdef_bits = 0;
		h.cdef_damping_minus_3 = 0;
		return;
	}
	h.cdef_damping_minus_3 = b.bits(2) as u8;
	h.cdef_bits = b.bits(2) as u8;
	for i in 0..1usize << h.cdef_bits {
		h.cdef_y_pri_strength[i] = b.bits(4) as u8;
		h.cdef_y_sec_strength[i] = b.bits(2) as u8;
		if seq.num_planes() > 1 {
			h.cdef_uv_pri_strength[i] = b.bits(4) as u8;
			h.cdef_uv_sec_strength[i] = b.bits(2) as u8;
		}
	}
}

fn lr_params(b: &mut BitReader, seq: &SequenceHeader, h: &mut FrameHeader) {
	h.lr_type = [0; 3];
	if h.all_lossless || h.allow_intrabc || !seq.enable_restoration {
		return;
	}
	// Remap_Lr_Type: coded 0 none, 1 switchable, 2 Wiener, 3 self-guided.
	const REMAP: [u8; 4] = [0, 3, 1, 2];
	let (mut uses_lr, mut uses_chroma_lr) = (false, false);
	for i in 0..seq.num_planes() {
		h.lr_type[i] = REMAP[b.bits(2) as usize];
		if h.lr_type[i] != 0 {
			uses_lr = true;
			uses_chroma_lr |= i > 0;
		}
	}
	if uses_lr {
		if seq.use_128x128_superblock {
			h.lr_unit_shift = b.bits(1) as u8 + 1;
		} else {
			h.lr_unit_shift = b.bits(1) as u8;
			if h.lr_unit_shift != 0 {
				h.lr_unit_shift += b.bits(1) as u8;
			}
		}
		if seq.color.subsampling_x && seq.color.subsampling_y && uses_chroma_lr {
			h.lr_uv_shift = b.bits(1) as u8;
		}
	}
}

fn global_motion_params(
	b: &mut BitReader,
	h: &mut FrameHeader,
	prev: &[GlobalMotion; 8],
	intra: bool,
) {
	h.global_motion = [GlobalMotion::default(); 8];
	if intra {
		return;
	}
	#[allow(clippy::needless_range_loop)] // `rf` indexes `prev` and `h.global_motion` alike
	for rf in LAST_FRAME..=ALTREF_FRAME {
		let kind = if b.bit() {
			if b.bit() {
				ROTZOOM
			} else if b.bit() {
				TRANSLATION
			} else {
				AFFINE
			}
		} else {
			IDENTITY
		};
		let mut gm = GlobalMotion { kind, ..Default::default() };
		let hp = h.allow_high_precision_mv;
		let mut param = |idx: usize, gm: &mut GlobalMotion| {
			gm.params[idx] = read_global_param(b, kind, idx, prev[rf].params[idx], hp);
		};
		if kind >= ROTZOOM {
			param(2, &mut gm);
			param(3, &mut gm);
			if kind == AFFINE {
				param(4, &mut gm);
				param(5, &mut gm);
			} else {
				gm.params[4] = -gm.params[3];
				gm.params[5] = gm.params[2];
			}
		}
		if kind >= TRANSLATION {
			param(0, &mut gm);
			param(1, &mut gm);
		}
		gm.invalid = kind > TRANSLATION && !shear_valid(&gm.params);
		h.global_motion[rf] = gm;
	}
}

fn read_global_param(b: &mut BitReader, kind: u8, idx: usize, prev: i32, hp: bool) -> i32 {
	let (mut abs_bits, mut prec_bits) = (12u32, 15u32);
	if idx < 2 {
		if kind == TRANSLATION {
			abs_bits = 9 - u32::from(!hp);
			prec_bits = 3 - u32::from(!hp);
		} else {
			abs_bits = 12;
			prec_bits = 6;
		}
	}
	let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
	let round = if idx % 3 == 2 { 1i32 << WARPEDMODEL_PREC_BITS } else { 0 };
	let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
	let mx = 1i32 << abs_bits;
	let r = (prev >> prec_diff) - sub;
	(decode_signed_subexp_with_ref(b, -mx, mx + 1, r) << prec_diff) + round
}

fn decode_signed_subexp_with_ref(b: &mut BitReader, low: i32, high: i32, r: i32) -> i32 {
	decode_unsigned_subexp_with_ref(b, high - low, r - low) + low
}

fn decode_unsigned_subexp_with_ref(b: &mut BitReader, mx: i32, r: i32) -> i32 {
	let v = decode_subexp(b, mx);
	if (r << 1) <= mx { inverse_recenter(r, v) } else { mx - 1 - inverse_recenter(mx - 1 - r, v) }
}

fn decode_subexp(b: &mut BitReader, num_syms: i32) -> i32 {
	let (mut i, mut mk, k) = (0u32, 0i32, 3u32);
	loop {
		let b2 = if i > 0 { k + i - 1 } else { k };
		let a = 1i32 << b2;
		if num_syms <= mk + 3 * a {
			return ns(b, (num_syms - mk) as u32) as i32 + mk;
		}
		if b.bit() {
			i += 1;
			mk += a;
		} else {
			return b.bits(b2) as i32 + mk;
		}
		if b.overrun() {
			return mk;
		}
	}
}

fn inverse_recenter(r: i32, v: i32) -> i32 {
	if v > 2 * r {
		v
	} else if v & 1 == 1 {
		r - ((v + 1) >> 1)
	} else {
		r + (v >> 1)
	}
}

/// `Div_Lut` (§7.11.3.7): round(2^14 · 256 / (256 + i)).
const DIV_LUT: [i32; 257] = {
	let mut t = [0i32; 257];
	let mut i = 0;
	while i < 257 {
		let d = 256 + i as i64;
		t[i] = (((1i64 << 14) * 256 * 2 + d) / (2 * d)) as i32;
		i += 1;
	}
	t
};

fn round2signed(x: i64, n: u32) -> i64 {
	if n == 0 {
		return x;
	}
	if x >= 0 { (x + (1 << (n - 1))) >> n } else { -((-x + (1 << (n - 1))) >> n) }
}

/// `resolve_divisor()`: (shift, factor).
fn resolve_divisor(d: i32) -> (u32, i64) {
	let a = i64::from(d).abs();
	let n = 63 - a.leading_zeros();
	let e = a - (1i64 << n);
	let f = if n > 8 { round2signed(e, n - 8) } else { e << (8 - n) };
	let factor = i64::from(DIV_LUT[f as usize]);
	(n + 14, if d < 0 { -factor } else { factor })
}

/// `setup_shear()`'s `warpValid` (§7.11.3.6).
pub fn shear_valid(p: &[i32; 6]) -> bool {
	if p[2] <= 0 {
		return false;
	}
	let clamp = |v: i64| v.clamp(-32768, 32767);
	let one = 1i64 << WARPEDMODEL_PREC_BITS;
	let alpha0 = clamp(i64::from(p[2]) - one);
	let beta0 = clamp(i64::from(p[3]));
	let (shift, factor) = resolve_divisor(p[2]);
	let v = i64::from(p[4]) << WARPEDMODEL_PREC_BITS;
	let gamma0 = clamp(round2signed(v * factor, shift));
	let w = i64::from(p[3]) * i64::from(p[4]);
	let delta0 = clamp(i64::from(p[5]) - round2signed(w * factor, shift) - one);
	let reduce = |v: i64| round2signed(v, 6) << 6;
	let (alpha, beta, gamma, delta) = (reduce(alpha0), reduce(beta0), reduce(gamma0), reduce(delta0));
	4 * alpha.abs() + 7 * beta.abs() < one && 4 * gamma.abs() + 4 * delta.abs() < one
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn div_lut_matches_the_spec() {
		assert_eq!(&DIV_LUT[..8], &[16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948]);
		assert_eq!(DIV_LUT[128], 10923);
		assert_eq!(DIV_LUT[256], 8192);
	}

	#[test]
	fn small_readers() {
		// ns(5): w = 3, m = 3; "00" -> 0, "10" -> 2, "110" -> 3, "111" -> 4.
		let data = [0b0010_1101, 0b1100_0000];
		let mut b = BitReader::new(&data);
		assert_eq!(ns(&mut b, 5), 0);
		assert_eq!(ns(&mut b, 5), 2);
		assert_eq!(ns(&mut b, 5), 3);
		assert_eq!(ns(&mut b, 5), 4);
		assert_eq!(leb128(&[0x80, 0x01]), Some((128, 2)));
		assert_eq!(le(&[1, 2], 2), Some(0x201));
		assert_eq!(inverse_recenter(5, 3), 3);
		assert_eq!(tile_log2(1, 5), 3);
	}

	#[test]
	fn identity_and_small_warps_are_valid() {
		assert!(shear_valid(&DEFAULT_GM));
		let mut p = DEFAULT_GM;
		p[2] += 1000;
		p[3] = 500;
		p[4] = -500;
		assert!(shear_valid(&p));
		p[3] = 40_000;
		assert!(!shear_valid(&p));
	}
}
