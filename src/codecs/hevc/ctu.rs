//! Slice segment data: coding tree units, coding/prediction/transform
//! units, residual coding and reconstruction (ITU-T H.265 §7.3.8, §8.4,
//! §8.6; FFmpeg `hevcdec.c`, `hevc/cabac.c`).

use std::sync::Arc;

use super::cabac::Cabac;
pub use super::cabac::Contexts;
use super::intra;
use super::mc;
use super::picture::{
	Frame, FrameRef, MvField, PF_BI, PF_INTRA, PF_L0, PF_L1, Pixel, Plane, RefInfo, RefPic, Samples,
	px,
};
use super::ps::{Layout, Pps, Sps};
use super::slice::{SliceHeader, SliceType};
use super::tables::*;
use super::transform;

#[path = "mvs.rs"]
mod mvs;
use mvs::Pb;

/// A scaling matrix (8x8, upsampled for larger blocks) and its DC value.
type ScaleMatrix<'a> = (&'a [u8; 64], u8);

/// SAO parameters of one CTB.
#[derive(Clone, Copy, Default, Debug)]
pub struct Sao {
	/// 0 off, 1 band, 2 edge; per component.
	pub type_idx: [u8; 3],
	pub band_position: [u8; 3],
	pub eo_class: [u8; 3],
	pub offset: [[i16; 5]; 3],
}

/// Per-slice-segment information kept for in-loop filtering.
#[derive(Clone, Debug)]
pub struct SliceInfo {
	pub beta_offset: i32,
	pub tc_offset: i32,
	pub lf_across_slices: bool,
	pub refs: RefInfo,
}

/// The picture under construction and all its block-level side data.
pub struct PicState {
	pub sps: Arc<Sps>,
	pub pps: Arc<Pps>,
	pub layout: Arc<Layout>,
	pub planes: [Plane; 3],
	pub poc: i32,
	pub w4: usize,
	pub h4: usize,
	pub mvf: Vec<MvField>,
	pub ipm: Vec<u8>,
	pub cbf_luma: Vec<u8>,
	/// 1 where deblocking and SAO must leave samples alone (PCM with
	/// pcm_loop_filter_disabled, or transquant bypass).
	pub no_filter: Vec<u8>,
	pub bs_v: Vec<u8>,
	pub bs_h: Vec<u8>,
	pub skip: Vec<u8>,
	pub ct_depth: Vec<u8>,
	pub qp_y: Vec<i8>,
	/// SliceAddrRs of each CTB (u32::MAX: not decoded).
	pub ctb_addr: Vec<u32>,
	pub ctb_slice: Vec<u16>,
	pub slices: Vec<SliceInfo>,
	pub sao: Vec<Sao>,
	/// Contexts at the end of the previous slice segment (dependent slices).
	pub ds_contexts: Option<Box<Contexts>>,
	/// Contexts saved after the second CTB of a row (WPP).
	pub wpp_contexts: Option<Box<Contexts>>,
	/// Last QpY of the previous slice segment (dependent slices continue it).
	pub ds_qp_y: i32,
	pub ctbs_decoded: usize,
	// In-loop filter progress (see `filter.rs`).
	/// CTBs decoded in each CTB row.
	pub row_ctbs: Vec<u32>,
	/// CTB rows fully decoded (counted from the top), deblocked, and final
	/// (SAO applied and padding written).
	pub rows_complete: usize,
	pub rows_deblocked: usize,
	pub rows_final: usize,
	/// CTB rows whose motion has been published.
	pub motion_published: usize,
	/// Per component: the deblocked rows SAO reads around its band, and
	/// the last such row of the band done before (with its row number).
	pub sao_band: [Samples; 3],
	pub sao_last: [Samples; 3],
	pub sao_last_row: [Option<usize>; 3],
	/// Where finished rows are published for other picture jobs.
	pub out: Option<Arc<RefPic>>,
	/// A WPP row thread's private copy: it holds only the rows that thread
	/// decodes (and the edge of the row above); no filtering here.
	pub workspace: bool,
	/// The planes started mid-grey (otherwise each CTB is filled as its
	/// decoding starts).
	pub filled: bool,
	/// CTB rows already filled mid-grey as a whole (see
	/// [`PicState::prepare_ctb`]).
	row_filled: Vec<bool>,
}

impl PicState {
	pub fn new(sps: Arc<Sps>, pps: Arc<Pps>, layout: Arc<Layout>, poc: i32) -> Self {
		Self::with_pool(sps, pps, layout, poc, None)
	}

	/// Like [`PicState::new`], taking the planes from `pool` if it has some.
	pub fn with_pool(
		sps: Arc<Sps>,
		pps: Arc<Pps>,
		layout: Arc<Layout>,
		poc: i32,
		pool: Option<&super::picture::PlanePool>,
	) -> Self {
		let (w, h) = (sps.width as usize, sps.height as usize);
		let mid = 1u16 << (sps.bit_depth - 1);
		let (planes, filled) = super::picture::pooled_planes(pool, &sps, mid);
		let (w4, h4) = (w.div_ceil(4), h.div_ceil(4));
		let mincb = (sps.min_cb_width * sps.min_cb_height) as usize;
		let nctb = (sps.ctb_width * sps.ctb_height) as usize;
		Self {
			planes,
			poc,
			w4,
			h4,
			mvf: vec![MvField::default(); w4 * h4],
			ipm: vec![intra::MODE_DC as u8; w4 * h4],
			cbf_luma: vec![0; w4 * h4],
			no_filter: vec![0; w4 * h4],
			bs_v: vec![0; w4 * h4],
			bs_h: vec![0; w4 * h4],
			skip: vec![0; mincb],
			ct_depth: vec![0; mincb],
			qp_y: vec![0; mincb],
			ctb_addr: vec![u32::MAX; nctb],
			ctb_slice: vec![0; nctb],
			slices: Vec::new(),
			sao: vec![Sao::default(); nctb],
			ds_contexts: None,
			wpp_contexts: None,
			ds_qp_y: 0,
			ctbs_decoded: 0,
			row_ctbs: vec![0; sps.ctb_height as usize],
			rows_complete: 0,
			rows_deblocked: 0,
			rows_final: 0,
			motion_published: 0,
			sao_band: std::array::from_fn(|_| Samples::U16(Vec::new())),
			sao_last: std::array::from_fn(|_| Samples::U16(Vec::new())),
			sao_last_row: [None; 3],
			out: None,
			workspace: false,
			filled,
			row_filled: vec![false; sps.ctb_height as usize],
			sps,
			pps,
			layout,
		}
	}

	/// Fills CTB `rs` with mid-grey before it is decoded, if the planes
	/// were recycled (fresh planes start mid-grey). A CTB that fails part
	/// way, or is never decoded, then looks the same either way.
	#[inline]
	pub fn prepare_ctb(&mut self, rs: usize) {
		if self.filled {
			return;
		}
		let cw = self.sps.ctb_width as usize;
		let log2 = self.sps.log2_ctb_size;
		let cy = rs / cw;
		if self.row_filled.get(cy) == Some(&true) {
			return;
		}
		if rs.is_multiple_of(cw) && self.ctb_addr[cy * cw..(cy + 1) * cw].iter().all(|&a| a == u32::MAX)
		{
			// The first CTB of a row nothing has been decoded in yet (the
			// usual raster order): fill the whole band in one go. Every CTB
			// of the row gets the same fill before it decodes either way, and
			// nothing else writes these rows before the row is decoded.
			self.row_filled[cy] = true;
			let mid = 1u16 << (self.sps.bit_depth - 1);
			let y0 = cy << log2;
			let y1 = (y0 + (1 << log2)).min(self.sps.height as usize);
			for c in 0..self.sps.num_comps() {
				let vs = self.sps.vshift[c] as usize;
				let p = &mut self.planes[c];
				let (a, b) =
					(p.idx(0, (y0 >> vs) as isize), p.idx(p.width as isize, ((y1 >> vs) - 1) as isize));
				p.fill(a..b, mid);
			}
			return;
		}
		let (x0, y0) = ((rs % cw) << log2, cy << log2);
		let x1 = (x0 + (1 << log2)).min(self.sps.width as usize);
		let y1 = (y0 + (1 << log2)).min(self.sps.height as usize);
		let mid = 1u16 << (self.sps.bit_depth - 1);
		for c in 0..self.sps.num_comps() {
			let (hs, vs) = (self.sps.hshift[c] as usize, self.sps.vshift[c] as usize);
			let p = &mut self.planes[c];
			for y in y0 >> vs..y1 >> vs {
				let at = p.idx(0, y as isize);
				p.fill(at + (x0 >> hs)..at + (x1 >> hs), mid);
			}
		}
	}

	/// Fills the CTBs that were never decoded (see [`PicState::prepare_ctb`]).
	pub fn fill_missing(&mut self) {
		if self.filled {
			return;
		}
		for rs in 0..self.ctb_addr.len() {
			if self.ctb_addr[rs] == u32::MAX {
				self.prepare_ctb(rs);
			}
		}
	}
}

impl PicState {
	/// The finished picture, for the DPB.
	pub fn into_frame(self) -> Frame {
		Frame {
			planes: self.planes,
			poc: self.poc,
			mvf: self.mvf,
			w4: self.w4,
			ctb_slice: self.ctb_slice,
			slice_refs: self.slices.into_iter().map(|s| s.refs).collect(),
			log2_ctb_size: self.sps.log2_ctb_size,
			ctb_width: self.sps.ctb_width as usize,
			bit_depth: self.sps.bit_depth,
			chroma_format: self.sps.chroma_format_idc,
		}
	}

	/// Records that CTB `rs` has been decoded, and runs the in-loop
	/// filters on rows that are complete.
	#[inline]
	pub fn ctb_done(&mut self, rs: usize) {
		if self.workspace {
			return;
		}
		let cw = self.sps.ctb_width as usize;
		let row = rs / cw;
		self.row_ctbs[row] += 1;
		self.ctbs_decoded += 1;
		if self.row_ctbs[row] as usize == cw && row == self.rows_complete {
			self.advance(false);
		}
	}
}

#[derive(Debug)]
pub struct DecodeError(pub &'static str);

impl SliceInfo {
	pub fn of(sh: &SliceHeader, refs: &SliceRefs) -> Self {
		Self {
			beta_offset: sh.beta_offset,
			tc_offset: sh.tc_offset,
			lf_across_slices: sh.loop_filter_across_slices,
			refs: refs.info.clone(),
		}
	}
}

/// initType of a slice (Table 9-4 selection).
pub fn init_type_of(sh: &SliceHeader) -> usize {
	let t = match sh.slice_type {
		SliceType::I => 0,
		SliceType::P => 1,
		SliceType::B => 2,
	};
	if sh.cabac_init && sh.slice_type != SliceType::I { 3 - t } else { t }
}

/// Synchronisation of a WPP row with the row above it.
pub trait RowHooks {
	/// Called before CTB column `cx`: waits until the row above has decoded
	/// CTB `cx + 1` (or ended) and makes its bottom edge visible in `pic`.
	/// `false`: the row above failed first, stop.
	fn before(&mut self, pic: &mut PicState, cx: usize) -> bool;
	/// Contexts for the row start (after `before(_, 0)`), `None` to keep
	/// the ones the decoder was created with.
	fn start_contexts(&mut self) -> Option<Contexts>;
	/// Called after CTB `cx`, with the contexts after it for `cx <= 1` (the
	/// row below starts from those after CTB 1).
	fn after(&mut self, pic: &PicState, cx: usize, ctx: Option<&Contexts>);
}

/// Reference pictures of the current slice.
pub struct SliceRefs {
	pub list: [Vec<Option<FrameRef>>; 2],
	pub info: RefInfo,
	pub collocated: Option<FrameRef>,
	/// All references precede the current picture in output order.
	pub no_backward_pred: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PartMode {
	P2Nx2N,
	P2NxN,
	PNx2N,
	PNxN,
	P2NxnU,
	P2NxnD,
	PnLx2N,
	PnRx2N,
}

/// Coding unit state.
struct Cu {
	x: i32,
	y: i32,
	log2_size: u32,
	intra: bool,
	part: PartMode,
	bypass: bool,
	intra_split: bool,
	max_trafo_depth: u32,
	intra_mode: [u32; 4],
	/// Chroma prediction mode per prediction block (one unless 4:4:4 NxN),
	/// after the 4:2:2 mapping.
	intra_mode_c: [u32; 4],
	/// intra_chroma_pred_mode == 4 (derived from luma), per block.
	chroma_dm: [bool; 4],
	merge_flag: bool,
}

/// Prediction buffer of one list (the vector stores read up to 8 samples
/// past a block's end).
const PRED_LEN: usize = mc::MAX_PB * mc::MAX_PB + 16;

const SCAN_DIAG: usize = 0;
const SCAN_HORIZ: usize = 1;
const SCAN_VERT: usize = 2;

/// Scan orders built at compile time (6.5.3-6.5.5): positions within a
/// 4x4 sub-block, sub-block positions within a transform block, and the
/// inverse of each (raster position -> scan position).
struct ScanTables {
	/// [scan][n]: x | y << 4 of scan position `n` in a 4x4 sub-block.
	sub: [[u8; 16]; 3],
	/// [scan][y * 4 + x]: scan position.
	sub_pos: [[u8; 16]; 3],
	/// [scan][log2 size - 2][i]: x | y << 4 of sub-block `i` (1, 2, 4 or
	/// 8 sub-blocks per side).
	cg: [[[u8; 64]; 4]; 3],
	/// [scan][log2 size - 2][y * 8 + x]: scan index of a sub-block.
	cg_pos: [[[u8; 64]; 4]; 3],
	/// [scan][SIG_CTX_MAP row][n]: sigCtx of scan position `n`.
	sig_ctx: [[[u8; 16]; 5]; 3],
}

/// Scan position `i` of an `n`x`n` scan (`n` <= 8) as x | y << 4.
const fn scan_xy(scan: usize, n: usize, i: usize) -> u8 {
	let (x, y) = match scan {
		SCAN_HORIZ => (i % n, i / n),
		SCAN_VERT => (i / n, i % n),
		_ => {
			// Up-right diagonal (6.5.3).
			let mut k = 0;
			let mut found = (0, 0);
			let (mut x, mut y) = (0i32, 0i32);
			while k <= i {
				while y >= 0 {
					if x < n as i32 && y < n as i32 {
						if k == i {
							found = (x as usize, y as usize);
						}
						k += 1;
					}
					y -= 1;
					x += 1;
				}
				y = x;
				x = 0;
			}
			found
		}
	};
	(x | y << 4) as u8
}

static SCAN_TABLES: ScanTables = {
	let mut t = ScanTables {
		sub: [[0; 16]; 3],
		sub_pos: [[0; 16]; 3],
		cg: [[[0; 64]; 4]; 3],
		cg_pos: [[[0; 64]; 4]; 3],
		sig_ctx: [[[0; 16]; 5]; 3],
	};
	let mut scan = 0;
	while scan < 3 {
		let mut i = 0;
		while i < 16 {
			let xy = scan_xy(scan, 4, i);
			let (x, y) = ((xy & 15) as usize, (xy >> 4) as usize);
			t.sub[scan][i] = xy;
			t.sub_pos[scan][y * 4 + x] = i as u8;
			let mut row = 0;
			while row < 5 {
				t.sig_ctx[scan][row][i] = SIG_CTX_MAP[row][y * 4 + x];
				row += 1;
			}
			i += 1;
		}
		let mut l = 0;
		while l < 4 {
			let n = 1 << l;
			let mut i = 0;
			while i < n * n {
				let xy = scan_xy(scan, n, i);
				t.cg[scan][l][i] = xy;
				t.cg_pos[scan][l][(xy >> 4) as usize * 8 + (xy & 15) as usize] = i as u8;
				i += 1;
			}
			l += 1;
		}
		scan += 1;
	}
	t
};

/// Largest Rice parameter (only damaged streams come near it).
const MAX_RICE: u32 = 24;

/// sigCtx by position (y * 4 + x) in a 4x4 sub-block: 4x4 transform
/// blocks, then by coded_sub_block_flag of the right / lower neighbours
/// (prevCsbf 0..3), then one context for every position (positions 0 of
/// the prevCsbf rows are not used: the DC position is handled apart).
const SIG_CTX_MAP: [[u8; 16]; 5] = [
	[0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8],
	[2, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
	[2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
	[2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0],
	[2; 16],
];
const QP_C_TABLE: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// 4:2:2 chroma intra mode mapping (Table 8-3; FFmpeg `tab_mode_idx`).
const MODE_422: [u8; 35] = [
	0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25, 26,
	27, 27, 28, 28, 29, 29, 30, 31,
];

/// Chroma QP mapping (Table 8-10 for 4:2:0; Min(qPi, 51) otherwise).
pub fn chroma_qp_for(chroma_format: u32, qp_i: i32) -> i32 {
	if chroma_format == 1 { chroma_qp(qp_i) } else { qp_i.min(51) }
}

/// Chroma QP mapping for 4:2:0 (Table 8-10).
pub fn chroma_qp(qp_i: i32) -> i32 {
	if qp_i < 30 {
		qp_i
	} else if qp_i > 43 {
		qp_i - 6
	} else {
		QP_C_TABLE[(qp_i - 30) as usize]
	}
}

pub struct SliceDecoder<'a, 'b> {
	pub pic: &'a mut PicState,
	pub sh: &'a SliceHeader,
	pub refs: &'a SliceRefs,
	pub slice_idx: u16,
	cabac: Cabac<'b>,
	sps: Arc<Sps>,
	pps: Arc<Pps>,
	layout: Arc<Layout>,
	init_type: usize,
	// QP state.
	qp_y: i32,
	qp_prev: i32,
	is_cu_qp_delta_coded: bool,
	cu_qp_delta: i32,
	qg_x: i32,
	qg_y: i32,
	ct_depth: u32,
	ctb_x: i32,
	ctb_y: i32,
	coeffs: Box<[i32; 32 * 32]>,
	/// Prediction of each list, one component at a time.
	pred: Box<[[i16; PRED_LEN]; 2]>,
	mc_tmp: Box<[i16; mc::TMP_LEN]>,
	tr_tmp: Box<[i32; 32 * 32]>,
	tr_tmp2: Box<[i32; 32 * 32]>,
	/// 16-bit scratch for the vector inverse DCT (two 32x32 blocks).
	tr16: Box<[i16; 2 * 32 * 32]>,
	/// Luma residual of the current transform unit, for cross-component
	/// prediction.
	res_y: Box<[i32; 32 * 32]>,
	/// CuQpOffsetCb / Cr and IsCuChromaQpOffsetCoded (range extensions).
	cu_qp_offset_c: [i32; 2],
	is_cu_chroma_qp_offset_coded: bool,
	pub(super) cur_slice_addr: u32,
}

impl<'a, 'b> SliceDecoder<'a, 'b> {
	pub fn new(
		pic: &'a mut PicState,
		sh: &'a SliceHeader,
		refs: &'a SliceRefs,
		data: &'b [u8],
	) -> Self {
		pic.slices.push(SliceInfo::of(sh, refs));
		let slice_idx = (pic.slices.len() - 1) as u16;
		let ctx = Contexts::new(init_type_of(sh), sh.slice_qp);
		Self::with_slice(pic, sh, refs, data, sh.data_offset, slice_idx, ctx)
	}

	/// A decoder for one substream (a WPP row) starting at byte `start` of
	/// `data`, for slice `slice_idx` of the picture, with contexts `ctx`.
	pub fn with_slice(
		pic: &'a mut PicState,
		sh: &'a SliceHeader,
		refs: &'a SliceRefs,
		data: &'b [u8],
		start: usize,
		slice_idx: u16,
		ctx: Contexts,
	) -> Self {
		let sps = pic.sps.clone();
		let pps = pic.pps.clone();
		let layout = pic.layout.clone();
		let init_type = init_type_of(sh);
		let cabac = Cabac::new(data, start, ctx);
		Self {
			pic,
			sh,
			refs,
			slice_idx,
			cabac,
			sps,
			pps,
			layout,
			init_type,
			qp_y: sh.slice_qp,
			qp_prev: sh.slice_qp,
			is_cu_qp_delta_coded: false,
			cu_qp_delta: 0,
			qg_x: 0,
			qg_y: 0,
			ct_depth: 0,
			ctb_x: 0,
			ctb_y: 0,
			coeffs: Box::new([0; 32 * 32]),
			pred: Box::new([[0; PRED_LEN]; 2]),
			mc_tmp: Box::new([0; mc::TMP_LEN]),
			tr_tmp: Box::new([0; 32 * 32]),
			tr_tmp2: Box::new([0; 32 * 32]),
			tr16: Box::new([0; 2 * 32 * 32]),
			res_y: Box::new([0; 32 * 32]),
			cu_qp_offset_c: [0; 2],
			is_cu_chroma_qp_offset_coded: false,
			cur_slice_addr: sh.slice_addr_rs,
		}
	}

	/// Moves to another substream (the next WPP row), keeping the scratch
	/// buffers.
	pub fn restart(&mut self, start: usize, ctx: Contexts) {
		self.cabac.restart(start, ctx);
	}

	/// Contexts and QpY where decoding stopped (for a dependent slice
	/// segment that follows).
	pub fn final_state(&self) -> (Contexts, i32) {
		(self.cabac.ctx.clone(), self.qp_y)
	}

	/// Decodes CTB row `cy` of a WPP slice segment from its own substream
	/// (FFmpeg `hls_decode_entry_wpp`). `hooks` synchronise with the row
	/// above. Returns the number of CTBs decoded, the number written to
	/// (one more when a CTB failed half way), and whether the segment ended
	/// in this row (end_of_slice_segment_flag).
	pub fn decode_row(
		&mut self,
		cy: usize,
		hooks: &mut dyn RowHooks,
	) -> (usize, usize, Result<bool, DecodeError>) {
		let sps = self.sps.clone();
		let cw = sps.ctb_width as usize;
		let log2 = sps.log2_ctb_size;
		self.qp_y = self.sh.slice_qp;
		for cx in 0..cw {
			if !hooks.before(self.pic, cx) {
				return (cx, cx, Err(DecodeError("hevc: row above failed")));
			}
			if cx == 0 {
				if let Some(c) = hooks.start_contexts() {
					self.cabac.ctx = c;
				}
			}
			let rs = cy * cw + cx;
			self.pic.prepare_ctb(rs);
			self.pic.ctb_addr[rs] = self.cur_slice_addr;
			self.pic.ctb_slice[rs] = self.slice_idx;
			self.ctb_x = (cx as i32) << log2;
			self.ctb_y = (cy as i32) << log2;
			self.sao_syntax(cx, cy, rs);
			if let Err(e) = self.coding_quadtree(self.ctb_x, self.ctb_y, log2, 0) {
				return (cx, cx + 1, Err(e));
			}
			self.pic.ctb_done(rs);
			let end_of_slice = self.cabac.terminate();
			hooks.after(self.pic, cx, (cx <= 1).then_some(&self.cabac.ctx));
			if self.cabac.overrun() {
				return (cx + 1, cx + 1, Err(DecodeError("hevc: slice data truncated")));
			}
			if end_of_slice {
				return (cx + 1, cx + 1, Ok(true));
			}
		}
		(cw, cw, Ok(false))
	}

	fn fresh_contexts(&self) -> Contexts {
		Contexts::new(self.init_type, self.sh.slice_qp)
	}

	/// Decodes every CTB of the slice segment.
	pub fn decode(&mut self) -> Result<(), DecodeError> {
		let sps = self.sps.clone();
		let pps = self.pps.clone();
		let layout = self.layout.clone();
		let ctb_w = sps.ctb_width as usize;
		let nctb = (sps.ctb_width * sps.ctb_height) as usize;
		let mut ts = layout.ctb_addr_rs_to_ts[self.sh.segment_address as usize] as usize;
		let first_ts = ts;
		if self.sh.dependent {
			if let Some(c) = self.pic.ds_contexts.take() {
				self.cabac.ctx = *c;
			}
			self.qp_y = self.pic.ds_qp_y;
		}
		loop {
			if ts >= nctb {
				return Err(DecodeError("hevc: slice runs past the picture"));
			}
			let rs = layout.ctb_addr_ts_to_rs[ts] as usize;
			let (cx, cy) = (rs % ctb_w, rs / ctb_w);
			let tile_x0 = tile_col_start(&layout, cx);
			let first_in_tile =
				pps.tiles_enabled && ts > 0 && layout.tile_id[ts] != layout.tile_id[ts - 1];
			let row_start = pps.entropy_coding_sync && cx == tile_x0;
			// The CTB above-right of a tile row's first CTB, for WPP sync.
			let tr_available = row_start && cy > 0 && cx + 1 < ctb_w && {
				let tr = rs + 1 - ctb_w;
				self.pic.ctb_addr[tr] == self.cur_slice_addr
					&& layout.tile_id[layout.ctb_addr_rs_to_ts[tr] as usize] == layout.tile_id[ts]
			};
			if ts == first_ts {
				// Independent segments start from fresh contexts (set up in
				// `new`); dependent ones from the previous segment's.
				if first_in_tile {
					self.cabac.ctx = self.fresh_contexts();
				} else if row_start && !self.sh.first_slice_in_pic {
					if tr_available {
						if let Some(c) = &self.pic.wpp_contexts {
							self.cabac.ctx = (**c).clone();
						}
					} else {
						self.cabac.ctx = self.fresh_contexts();
					}
				}
				if !self.sh.dependent || first_in_tile || row_start {
					self.qp_y = self.sh.slice_qp;
				}
			} else if first_in_tile {
				self.cabac.ctx = self.fresh_contexts();
				self.qp_y = self.sh.slice_qp;
			} else if row_start {
				match (&self.pic.wpp_contexts, tr_available) {
					(Some(c), true) => self.cabac.ctx = (**c).clone(),
					_ => self.cabac.ctx = self.fresh_contexts(),
				}
				self.qp_y = self.sh.slice_qp;
			}
			if self.pic.ctb_addr[rs] != u32::MAX {
				// Rewriting a CTB (a damaged or overlapping slice) could change
				// rows that are already filtered and published.
				return Err(DecodeError("hevc: slice overlaps decoded CTBs"));
			}
			self.pic.prepare_ctb(rs);
			self.pic.ctb_addr[rs] = self.cur_slice_addr;
			self.pic.ctb_slice[rs] = self.slice_idx;
			let log2 = sps.log2_ctb_size;
			self.ctb_x = (cx as i32) << log2;
			self.ctb_y = (cy as i32) << log2;
			self.sao_syntax(cx, cy, rs);
			self.coding_quadtree(self.ctb_x, self.ctb_y, log2, 0)?;
			self.pic.ctb_done(rs);
			let end_of_slice = self.cabac.terminate();
			if pps.entropy_coding_sync && cx - tile_x0 <= 1 {
				// Stored after a tile row's second CTB (the first's copy is
				// only ever read when the tile is one CTB wide, never).
				self.pic.wpp_contexts = Some(Box::new(self.cabac.ctx.clone()));
			}
			if self.cabac.overrun() {
				return Err(DecodeError("hevc: slice data truncated"));
			}
			ts += 1;
			if end_of_slice {
				break;
			}
			if ts >= nctb {
				return Err(DecodeError("hevc: missing end of slice"));
			}
			let next_new_tile = pps.tiles_enabled && layout.tile_id[ts] != layout.tile_id[ts - 1];
			let next_cx = layout.ctb_addr_ts_to_rs[ts] as usize % ctb_w;
			let next_row = pps.entropy_coding_sync && next_cx == tile_col_start(&layout, next_cx);
			if next_new_tile || next_row {
				// end_of_subset_one_bit, then byte_alignment().
				self.cabac.terminate();
				self.cabac.reinit_after_terminate();
			}
		}
		self.pic.ds_contexts = Some(Box::new(self.cabac.ctx.clone()));
		self.pic.ds_qp_y = self.qp_y;
		Ok(())
	}

	// -----------------------------------------------------------------
	// Availability (§6.4)
	// -----------------------------------------------------------------

	/// z-scan order block availability (6.4.1), luma coordinates.
	///
	/// A neighbour at or above-left of the current sample in the same CTB
	/// (the left / above neighbours that CABAC context selection and
	/// intra mode prediction ask about) is always available: z-scan order
	/// is monotonic in x and in y, and a CTB lies in one slice and tile.
	#[inline]
	fn available(&self, xc: i32, yc: i32, xn: i32, yn: i32) -> bool {
		let log2 = self.sps.log2_ctb_size;
		if xn <= xc && yn <= yc && (xn | yn) >= 0 && ((xn ^ xc) | (yn ^ yc)) >> log2 == 0 {
			return true;
		}
		self.available_general(xc, yc, xn, yn)
	}

	/// [`Self::available`] for any neighbour.
	fn available_general(&self, xc: i32, yc: i32, xn: i32, yn: i32) -> bool {
		let sps = &*self.sps;
		if xn < 0 || yn < 0 || xn >= sps.width as i32 || yn >= sps.height as i32 {
			return false;
		}
		let s = sps.log2_min_tb_size;
		let l = &*self.layout;
		if l.zs(xn >> s, yn >> s) > l.zs(xc >> s, yc >> s) {
			return false;
		}
		let log2 = sps.log2_ctb_size;
		let cw = sps.ctb_width as i32;
		let ctb_n = ((yn >> log2) * cw + (xn >> log2)) as usize;
		let ctb_c = ((yc >> log2) * cw + (xc >> log2)) as usize;
		if self.pic.ctb_addr[ctb_n] != self.cur_slice_addr {
			return false;
		}
		ctb_n == ctb_c
			|| l.tile_id[l.ctb_addr_rs_to_ts[ctb_n] as usize]
				== l.tile_id[l.ctb_addr_rs_to_ts[ctb_c] as usize]
	}

	#[inline]
	fn i4(&self, x: i32, y: i32) -> usize {
		(y as usize >> 2) * self.pic.w4 + (x as usize >> 2)
	}

	#[inline]
	fn min_cb(&self, x: i32, y: i32) -> usize {
		let s = self.sps.log2_min_cb_size;
		(y as usize >> s) * self.sps.min_cb_width as usize + (x as usize >> s)
	}

	// -----------------------------------------------------------------
	// SAO syntax (§7.3.8.3)
	// -----------------------------------------------------------------

	fn sao_syntax(&mut self, cx: usize, cy: usize, rs: usize) {
		let mut sao = Sao::default();
		if !(self.sh.sao_luma || self.sh.sao_chroma) {
			self.pic.sao[rs] = sao;
			return;
		}
		let ctb_w = self.sps.ctb_width as usize;
		let (x, y) = (self.ctb_x, self.ctb_y);
		let size = 1 << self.sps.log2_ctb_size;
		let mut merge_left = false;
		let mut merge_up = false;
		if cx > 0 && self.available(x, y, x - size, y) {
			merge_left = self.cabac.decode(SAO_MERGE_FLAG);
		}
		if cy > 0 && !merge_left && self.available(x, y, x, y - size) {
			merge_up = self.cabac.decode(SAO_MERGE_FLAG);
		}
		if merge_left || merge_up {
			let src = if merge_left { rs - 1 } else { rs - ctb_w };
			sao = self.pic.sao[src];
			if !self.sh.sao_luma {
				sao.type_idx[0] = 0;
			}
			if !self.sh.sao_chroma {
				sao.type_idx[1] = 0;
				sao.type_idx[2] = 0;
			}
			self.pic.sao[rs] = sao;
			return;
		}
		let bit_depth = self.sps.bit_depth;
		let max_abs = (1 << (bit_depth.min(10) - 5)) - 1;
		for c in 0..self.sps.num_comps() {
			let enabled = if c == 0 { self.sh.sao_luma } else { self.sh.sao_chroma };
			if !enabled {
				continue;
			}
			if c == 2 {
				sao.type_idx[2] = sao.type_idx[1];
				sao.eo_class[2] = sao.eo_class[1];
			} else {
				sao.type_idx[c] = if !self.cabac.decode(SAO_TYPE_IDX) {
					0
				} else if !self.cabac.bypass() {
					1
				} else {
					2
				};
			}
			if sao.type_idx[c] == 0 {
				continue;
			}
			let mut abs = [0i16; 4];
			for a in &mut abs {
				let mut v = 0;
				while v < max_abs && self.cabac.bypass() {
					v += 1;
				}
				*a = v as i16;
			}
			if sao.type_idx[c] == 1 {
				for a in &mut abs {
					if *a != 0 && self.cabac.bypass() {
						*a = -*a;
					}
				}
				sao.band_position[c] = self.cabac.bypass_bits(5) as u8;
			} else {
				abs[2] = -abs[2];
				abs[3] = -abs[3];
				if c != 2 {
					sao.eo_class[c] = self.cabac.bypass_bits(2) as u8;
				}
			}
			let scale = if c == 0 {
				self.pps.log2_sao_offset_scale_luma
			} else {
				self.pps.log2_sao_offset_scale_chroma
			};
			sao.offset[c] = [0, abs[0] << scale, abs[1] << scale, abs[2] << scale, abs[3] << scale];
		}
		self.pic.sao[rs] = sao;
	}

	// -----------------------------------------------------------------
	// Coding quadtree / coding unit
	// -----------------------------------------------------------------

	fn coding_quadtree(
		&mut self,
		x0: i32,
		y0: i32,
		log2: u32,
		depth: u32,
	) -> Result<(), DecodeError> {
		let sps = self.sps.clone();
		let size = 1i32 << log2;
		let split = if x0 + size <= sps.width as i32
			&& y0 + size <= sps.height as i32
			&& log2 > sps.log2_min_cb_size
		{
			let mut inc = 0;
			if self.available(x0, y0, x0 - 1, y0)
				&& u32::from(self.pic.ct_depth[self.min_cb(x0 - 1, y0)]) > depth
			{
				inc += 1;
			}
			if self.available(x0, y0, x0, y0 - 1)
				&& u32::from(self.pic.ct_depth[self.min_cb(x0, y0 - 1)]) > depth
			{
				inc += 1;
			}
			self.cabac.decode(SPLIT_CODING_UNIT_FLAG + inc)
		} else {
			log2 > sps.log2_min_cb_size
		};
		if self.pps.cu_qp_delta_enabled && log2 >= sps.log2_ctb_size - self.pps.diff_cu_qp_delta_depth {
			self.is_cu_qp_delta_coded = false;
			self.cu_qp_delta = 0;
			self.qg_x = x0;
			self.qg_y = y0;
			self.qp_prev = self.qp_y;
		}
		if self.sh.cu_chroma_qp_offset_enabled
			&& log2 >= sps.log2_ctb_size - self.pps.diff_cu_chroma_qp_offset_depth
		{
			self.is_cu_chroma_qp_offset_coded = false;
		}
		if split {
			let half = size >> 1;
			let (x1, y1) = (x0 + half, y0 + half);
			self.coding_quadtree(x0, y0, log2 - 1, depth + 1)?;
			if x1 < sps.width as i32 {
				self.coding_quadtree(x1, y0, log2 - 1, depth + 1)?;
			}
			if y1 < sps.height as i32 {
				self.coding_quadtree(x0, y1, log2 - 1, depth + 1)?;
			}
			if x1 < sps.width as i32 && y1 < sps.height as i32 {
				self.coding_quadtree(x1, y1, log2 - 1, depth + 1)?;
			}
		} else {
			self.ct_depth = depth;
			self.coding_unit(x0, y0, log2)?;
		}
		Ok(())
	}

	/// QpY prediction and update (8.6.1).
	fn set_qp_y(&mut self) {
		let sps = &*self.sps;
		let mask = (1i32 << sps.log2_ctb_size) - 1;
		let (xq, yq) = (self.qg_x, self.qg_y);
		let pred = self.qp_prev;
		let qa = if xq & mask != 0 { i32::from(self.pic.qp_y[self.min_cb(xq - 1, yq)]) } else { pred };
		let qb = if yq & mask != 0 { i32::from(self.pic.qp_y[self.min_cb(xq, yq - 1)]) } else { pred };
		let p = (qa + qb + 1) >> 1;
		let off = sps.qp_bd_offset;
		self.qp_y = if self.cu_qp_delta != 0 {
			(p + self.cu_qp_delta + 52 + 2 * off).rem_euclid(52 + off) - off
		} else {
			p
		};
	}

	fn coding_unit(&mut self, x0: i32, y0: i32, log2: u32) -> Result<(), DecodeError> {
		let sps = self.sps.clone();
		let pps = self.pps.clone();
		let size = 1i32 << log2;
		let mut cu = Cu {
			x: x0,
			y: y0,
			log2_size: log2,
			intra: true,
			part: PartMode::P2Nx2N,
			bypass: false,
			intra_split: false,
			max_trafo_depth: 0,
			intra_mode: [intra::MODE_DC; 4],
			intra_mode_c: [intra::MODE_DC; 4],
			chroma_dm: [false; 4],
			merge_flag: false,
		};
		if !self.pps.cu_qp_delta_enabled {
			// No QGs: every CU predicts from the slice QP.
		}
		if pps.transquant_bypass_enabled {
			cu.bypass = self.cabac.decode(CU_TRANSQUANT_BYPASS_FLAG);
		}
		let mut skip = false;
		if self.sh.slice_type != SliceType::I {
			let mut inc = 0;
			if self.available(x0, y0, x0 - 1, y0) && self.pic.skip[self.min_cb(x0 - 1, y0)] != 0 {
				inc += 1;
			}
			if self.available(x0, y0, x0, y0 - 1) && self.pic.skip[self.min_cb(x0, y0 - 1)] != 0 {
				inc += 1;
			}
			skip = self.cabac.decode(SKIP_FLAG + inc);
			cu.intra = false;
		}
		self.fill_min_cb(x0, y0, log2, |p, i| p.skip[i] = u8::from(skip));
		let mut pcm = false;
		if skip {
			self.prediction_unit(&mut cu, x0, y0, size, size, 0)?;
			self.set_intra_default(x0, y0, size, false);
			self.mark_cu_edges_and_bs(x0, y0, log2, &cu);
		} else {
			if self.sh.slice_type != SliceType::I {
				cu.intra = self.cabac.decode(PRED_MODE_FLAG);
			}
			if !cu.intra || log2 == sps.log2_min_cb_size {
				cu.part = self.part_mode(&cu, log2);
				cu.intra_split = cu.part == PartMode::PNxN && cu.intra;
			}
			if cu.intra {
				if cu.part == PartMode::P2Nx2N
					&& sps.pcm_enabled
					&& log2 >= sps.log2_min_pcm_cb_size
					&& log2 <= sps.log2_max_pcm_cb_size
				{
					pcm = self.cabac.terminate();
				}
				if pcm {
					self.set_intra_default(x0, y0, size, true);
					self.pcm_sample(x0, y0, log2);
					if sps.pcm_loop_filter_disabled {
						self.fill_4x4(x0, y0, size, size, |p, i| p.no_filter[i] = 1);
					}
					self.mark_cu_edges_and_bs(x0, y0, log2, &cu);
				} else {
					self.intra_prediction_unit(&mut cu, x0, y0, log2);
				}
			} else {
				self.set_intra_default(x0, y0, size, false);
				let (h, q) = (size / 2, size / 4);
				let parts: &[(i32, i32, i32, i32)] = match cu.part {
					PartMode::P2Nx2N => &[(0, 0, size, size)],
					PartMode::P2NxN => &[(0, 0, size, h), (0, h, size, h)],
					PartMode::PNx2N => &[(0, 0, h, size), (h, 0, h, size)],
					PartMode::P2NxnU => &[(0, 0, size, q), (0, q, size, size - q)],
					PartMode::P2NxnD => &[(0, 0, size, size - q), (0, size - q, size, q)],
					PartMode::PnLx2N => &[(0, 0, q, size), (q, 0, size - q, size)],
					PartMode::PnRx2N => &[(0, 0, size - q, size), (size - q, 0, q, size)],
					PartMode::PNxN => &[(0, 0, h, h), (h, 0, h, h), (0, h, h, h), (h, h, h, h)],
				};
				let parts = parts.to_vec();
				for (idx, &(dx, dy, w, hh)) in parts.iter().enumerate() {
					self.prediction_unit(&mut cu, x0 + dx, y0 + dy, w, hh, idx)?;
				}
			}
			if !pcm {
				let mut rqt_root_cbf = true;
				if !cu.intra && !(cu.part == PartMode::P2Nx2N && cu.merge_flag) {
					rqt_root_cbf = self.cabac.decode(NO_RESIDUAL_DATA_FLAG);
				}
				if rqt_root_cbf {
					cu.max_trafo_depth = if cu.intra {
						sps.max_transform_hierarchy_depth_intra + u32::from(cu.intra_split)
					} else {
						sps.max_transform_hierarchy_depth_inter
					};
					self.transform_tree(&cu, x0, y0, x0, y0, log2, 0, 0, [[false; 2]; 2])?;
				} else {
					self.mark_cu_edges_and_bs(x0, y0, log2, &cu);
				}
			}
		}
		if self.pps.cu_qp_delta_enabled && !self.is_cu_qp_delta_coded {
			self.set_qp_y();
		} else if !self.pps.cu_qp_delta_enabled {
			self.qp_y = self.sh.slice_qp;
		}
		let qp = self.qp_y as i8;
		let depth = self.ct_depth as u8;
		self.fill_min_cb(x0, y0, log2, |p, i| {
			p.qp_y[i] = qp;
			p.ct_depth[i] = depth;
		});
		if cu.bypass {
			self.fill_4x4(x0, y0, size, size, |p, i| p.no_filter[i] = 1);
		}
		Ok(())
	}

	fn fill_min_cb(&mut self, x0: i32, y0: i32, log2: u32, mut f: impl FnMut(&mut PicState, usize)) {
		let s = self.sps.log2_min_cb_size;
		let n = 1usize << (log2 - s);
		let w = self.sps.min_cb_width as usize;
		let (xb, yb) = ((x0 >> s) as usize, (y0 >> s) as usize);
		for y in yb..(yb + n).min(self.sps.min_cb_height as usize) {
			for x in xb..(xb + n).min(w) {
				f(self.pic, y * w + x);
			}
		}
	}

	fn fill_4x4(
		&mut self,
		x0: i32,
		y0: i32,
		w: i32,
		h: i32,
		mut f: impl FnMut(&mut PicState, usize),
	) {
		let (w4, h4) = (self.pic.w4, self.pic.h4);
		let (xb, yb) = ((x0 >> 2) as usize, (y0 >> 2) as usize);
		for y in yb..(yb + (h as usize).div_ceil(4)).min(h4) {
			for x in xb..(xb + (w as usize).div_ceil(4)).min(w4) {
				f(self.pic, y * w4 + x);
			}
		}
	}

	fn set_intra_default(&mut self, x0: i32, y0: i32, size: i32, intra: bool) {
		self.fill_4x4(x0, y0, size, size, |p, i| {
			p.ipm[i] = intra::MODE_DC as u8;
			if intra {
				p.mvf[i] = MvField { pred: PF_INTRA, ..Default::default() };
			}
		});
	}

	fn part_mode(&mut self, cu: &Cu, log2: u32) -> PartMode {
		let sps = &*self.sps;
		if self.cabac.decode(PART_MODE) {
			return PartMode::P2Nx2N;
		}
		if log2 == sps.log2_min_cb_size {
			if cu.intra {
				return PartMode::PNxN;
			}
			if self.cabac.decode(PART_MODE + 1) {
				return PartMode::P2NxN;
			}
			if log2 == 3 {
				return PartMode::PNx2N;
			}
			if self.cabac.decode(PART_MODE + 2) {
				return PartMode::PNx2N;
			}
			return PartMode::PNxN;
		}
		if !sps.amp_enabled {
			return if self.cabac.decode(PART_MODE + 1) { PartMode::P2NxN } else { PartMode::PNx2N };
		}
		if self.cabac.decode(PART_MODE + 1) {
			if self.cabac.decode(PART_MODE + 3) {
				return PartMode::P2NxN;
			}
			return if self.cabac.bypass() { PartMode::P2NxnD } else { PartMode::P2NxnU };
		}
		if self.cabac.decode(PART_MODE + 3) {
			return PartMode::PNx2N;
		}
		if self.cabac.bypass() { PartMode::PnRx2N } else { PartMode::PnLx2N }
	}

	fn pcm_sample(&mut self, x0: i32, y0: i32, log2: u32) {
		let sps = self.sps.clone();
		let size = 1usize << log2;
		let chroma = (size >> sps.hshift[1]) * (size >> sps.vshift[1]);
		let mut bits = size * size * sps.pcm_bit_depth as usize;
		if sps.has_chroma() {
			bits += 2 * chroma * sps.pcm_bit_depth_chroma as usize;
		}
		let raw = self.cabac.take_raw(bits.div_ceil(8));
		let mut br = crate::codecs::bitstream::BitReader::new(raw);
		let bd = sps.bit_depth;
		for c in 0..sps.num_comps() {
			let (w, h) = (size >> sps.hshift[c], size >> sps.vshift[c]);
			let pbd = if c == 0 { sps.pcm_bit_depth } else { sps.pcm_bit_depth_chroma };
			let (px, py) = (x0 >> sps.hshift[c], y0 >> sps.vshift[c]);
			let plane = &mut self.pic.planes[c];
			for y in 0..h {
				let at = plane.idx(px as isize, py as isize + y as isize);
				for x in 0..w {
					plane.set(at + x, (br.bits(pbd) << (bd - pbd)) as u16);
				}
			}
		}
	}

	// -----------------------------------------------------------------
	// Intra mode signalling (§8.4.2)
	// -----------------------------------------------------------------

	fn intra_prediction_unit(&mut self, cu: &mut Cu, x0: i32, y0: i32, log2: u32) {
		let split = cu.part == PartMode::PNxN;
		let pb = (1i32 << log2) >> u32::from(split);
		let side = if split { 2 } else { 1 };
		let mut prev = [false; 4];
		for p in prev.iter_mut().take(side * side) {
			*p = self.cabac.decode(PREV_INTRA_LUMA_PRED_FLAG);
		}
		for i in 0..side {
			for j in 0..side {
				let k = 2 * i + j;
				let (mpm_idx, rem) = if prev[k] {
					let mut m = 0;
					while m < 2 && self.cabac.bypass() {
						m += 1;
					}
					(m, 0)
				} else {
					(0, self.cabac.bypass_bits(5))
				};
				let (px, py) = (x0 + pb * j as i32, y0 + pb * i as i32);
				cu.intra_mode[k] = self.luma_intra_mode(px, py, pb, prev[k], mpm_idx, rem);
			}
		}
		if !split {
			cu.intra_mode = [cu.intra_mode[0]; 4];
		}
		const CHROMA_TABLE: [u32; 4] = [0, 26, 10, 1];
		let cf = self.sps.chroma_format_idc;
		if cf == 0 {
			return;
		}
		// One chroma mode per prediction block in 4:4:4, else one per CU.
		let n = if cf == 3 { side * side } else { 1 };
		for k in 0..n {
			let chroma_mode =
				if !self.cabac.decode(INTRA_CHROMA_PRED_MODE) { 4 } else { self.cabac.bypass_bits(2) };
			let luma = cu.intra_mode[k];
			let mode = if chroma_mode == 4 {
				luma
			} else if luma == CHROMA_TABLE[chroma_mode as usize] {
				34
			} else {
				CHROMA_TABLE[chroma_mode as usize]
			};
			cu.intra_mode_c[k] = if cf == 2 { u32::from(MODE_422[mode as usize]) } else { mode };
			cu.chroma_dm[k] = chroma_mode == 4;
		}
	}

	fn luma_intra_mode(
		&mut self,
		x0: i32,
		y0: i32,
		pb: i32,
		prev_flag: bool,
		mpm_idx: usize,
		rem: u32,
	) -> u32 {
		let log2_ctb = self.sps.log2_ctb_size;
		let cand_left =
			if self.available(x0, y0, x0 - 1, y0) && self.pic.mvf[self.i4(x0 - 1, y0)].pred == PF_INTRA {
				u32::from(self.pic.ipm[self.i4(x0 - 1, y0)])
			} else {
				intra::MODE_DC
			};
		let cand_up = if self.available(x0, y0, x0, y0 - 1)
			&& self.pic.mvf[self.i4(x0, y0 - 1)].pred == PF_INTRA
			&& ((y0 - 1) >> log2_ctb) == (y0 >> log2_ctb)
		{
			u32::from(self.pic.ipm[self.i4(x0, y0 - 1)])
		} else {
			intra::MODE_DC
		};
		let mut c = if cand_left == cand_up {
			if cand_left < 2 {
				[0, 1, 26]
			} else {
				[cand_left, 2 + ((cand_left + 29) % 32), 2 + ((cand_left - 2 + 1) % 32)]
			}
		} else {
			let third = if cand_left != 0 && cand_up != 0 {
				0
			} else if cand_left != 1 && cand_up != 1 {
				1
			} else {
				26
			};
			[cand_left, cand_up, third]
		};
		let mode = if prev_flag {
			c[mpm_idx]
		} else {
			c.sort_unstable();
			let mut m = rem;
			for &v in &c {
				if m >= v {
					m += 1;
				}
			}
			m
		};
		let ipm = mode as u8;
		self.fill_4x4(x0, y0, pb, pb, |p, i| {
			p.ipm[i] = ipm;
			p.mvf[i] = MvField { pred: PF_INTRA, ..Default::default() };
		});
		mode
	}

	// -----------------------------------------------------------------
	// Transform tree / unit (§7.3.8.8-10)
	// -----------------------------------------------------------------

	/// `transform_tree()`. `parent_cbf[c][i]`: cbf_cb (`c` 0) or cbf_cr
	/// (`c` 1) of the parent node, for chroma block `i` (4:2:2 has two, one
	/// above the other).
	#[allow(clippy::too_many_arguments)]
	fn transform_tree(
		&mut self,
		cu: &Cu,
		x0: i32,
		y0: i32,
		x_base: i32,
		y_base: i32,
		log2: u32,
		depth: u32,
		blk_idx: usize,
		parent_cbf: [[bool; 2]; 2],
	) -> Result<(), DecodeError> {
		let sps = self.sps.clone();
		let cf = sps.chroma_format_idc;
		let split = if log2 <= sps.log2_max_tb_size
			&& log2 > sps.log2_min_tb_size
			&& depth < cu.max_trafo_depth
			&& !(cu.intra_split && depth == 0)
		{
			self.cabac.decode(SPLIT_TRANSFORM_FLAG + 5 - log2 as usize)
		} else {
			let inter_split = sps.max_transform_hierarchy_depth_inter == 0
				&& !cu.intra
				&& cu.part != PartMode::P2Nx2N
				&& depth == 0;
			log2 > sps.log2_max_tb_size || (cu.intra_split && depth == 0) || inter_split
		};
		let mut cbf = parent_cbf;
		if cf != 0 && (log2 > 2 || cf == 3) {
			for c in 0..2 {
				if depth == 0 || parent_cbf[c][0] {
					cbf[c][0] = self.cabac.decode(CBF_CB_CR + depth as usize);
					// 4:2:2: a flag per chroma block where the blocks are coded
					// (leaves, and 8x8 nodes whose chroma the last 4x4 carries).
					if cf == 2 && (!split || log2 == 3) {
						cbf[c][1] = self.cabac.decode(CBF_CB_CR + depth as usize);
					}
				} else {
					cbf[c] = [false; 2];
				}
			}
		}
		if split {
			let h = 1 << (log2 - 1);
			self.transform_tree(cu, x0, y0, x0, y0, log2 - 1, depth + 1, 0, cbf)?;
			self.transform_tree(cu, x0 + h, y0, x0, y0, log2 - 1, depth + 1, 1, cbf)?;
			self.transform_tree(cu, x0, y0 + h, x0, y0, log2 - 1, depth + 1, 2, cbf)?;
			self.transform_tree(cu, x0 + h, y0 + h, x0, y0, log2 - 1, depth + 1, 3, cbf)?;
		} else {
			let cbf_chroma = cbf[0][0] || cbf[1][0] || (cf == 2 && (cbf[0][1] || cbf[1][1]));
			let cbf_luma = if cu.intra || depth != 0 || cbf_chroma {
				self.cabac.decode(CBF_LUMA + usize::from(depth == 0))
			} else {
				true
			};
			// Prediction block of this TU (intra NxN: one per quadrant).
			let pb = if cu.intra_split && depth >= 1 {
				if depth == 1 { blk_idx } else { self.split_blk(cu, x0, y0) }
			} else {
				0
			};
			self.transform_unit(cu, x0, y0, x_base, y_base, log2, blk_idx, cbf_luma, cbf, pb)?;
			if cbf_luma {
				let n = 1 << log2;
				self.fill_4x4(x0, y0, n, n, |p, i| p.cbf_luma[i] = 1);
			}
			self.boundary_strengths(x0, y0, log2, true);
		}
		Ok(())
	}

	/// Which NxN prediction block contains (x0, y0) of an intra-split CU.
	fn split_blk(&self, cu: &Cu, x0: i32, y0: i32) -> usize {
		let h = 1 << (cu.log2_size - 1);
		usize::from(x0 >= cu.x + h) + 2 * usize::from(y0 >= cu.y + h)
	}

	/// `transform_unit()` with its prediction and reconstruction. `pb`: the
	/// prediction block the TU lies in (for the intra modes).
	#[allow(clippy::too_many_arguments)]
	fn transform_unit(
		&mut self,
		cu: &Cu,
		x0: i32,
		y0: i32,
		x_base: i32,
		y_base: i32,
		log2: u32,
		blk_idx: usize,
		cbf_luma: bool,
		cbf: [[bool; 2]; 2],
		pb: usize,
	) -> Result<(), DecodeError> {
		let sps = self.sps.clone();
		let pps = self.pps.clone();
		let cf = sps.chroma_format_idc;
		let luma_mode = cu.intra_mode[pb];
		// 4:4:4 has a chroma mode per prediction block.
		let pbc = if cf == 3 { pb } else { 0 };
		let chroma_mode = cu.intra_mode_c[pbc];
		let no_edge_filters = sps.implicit_rdpcm && cu.bypass;
		if cu.intra {
			self.intra_pred(x0, y0, log2, 0, luma_mode, no_edge_filters);
		}
		// Chroma blocks of this TU: luma position and log2 size. 4:2:0 and
		// 4:2:2 code the chroma of four 4x4 luma TUs with the last one.
		let chroma = if cf == 0 {
			None
		} else if log2 > 2 || cf == 3 {
			Some((x0, y0, log2 - sps.hshift[1]))
		} else if blk_idx == 3 {
			Some((x_base, y_base, 2))
		} else {
			None
		};
		// 4:2:2 chroma blocks are two squares, one above the other.
		let nsub = if cf == 2 { 2 } else { 1 };
		let cbf_chroma = cbf[0][0] || cbf[1][0] || (cf == 2 && (cbf[0][1] || cbf[1][1]));
		if cbf_luma || cbf_chroma {
			if self.pps.cu_qp_delta_enabled && !self.is_cu_qp_delta_coded {
				let mut v = 0i32;
				let mut inc = 0;
				while v < 5 && self.cabac.decode(CU_QP_DELTA + inc) {
					v += 1;
					inc = 1;
				}
				if v >= 5 {
					let mut k = 0;
					let mut suffix = 0;
					while k < 7 && self.cabac.bypass() {
						suffix += 1 << k;
						k += 1;
					}
					if k == 7 {
						return Err(DecodeError("hevc: invalid cu_qp_delta"));
					}
					suffix += self.cabac.bypass_bits(k) as i32;
					v += suffix;
				}
				if v != 0 && self.cabac.bypass() {
					v = -v;
				}
				let off = self.sps.qp_bd_offset;
				if v < -(26 + off / 2) || v > 25 + off / 2 {
					return Err(DecodeError("hevc: cu_qp_delta out of range"));
				}
				self.cu_qp_delta = v;
				self.is_cu_qp_delta_coded = true;
				self.set_qp_y();
			}
			if self.sh.cu_chroma_qp_offset_enabled
				&& cbf_chroma
				&& !cu.bypass
				&& !self.is_cu_chroma_qp_offset_coded
			{
				self.cu_qp_offset_c = if self.cabac.decode(CU_CHROMA_QP_OFFSET_FLAG) {
					let len = pps.chroma_qp_offset_list_len;
					let mut idx = 0;
					if len > 1 {
						while idx < len - 1 && self.cabac.decode(CU_CHROMA_QP_OFFSET_IDX) {
							idx += 1;
						}
					}
					[pps.cb_qp_offset_list[idx], pps.cr_qp_offset_list[idx]]
				} else {
					[0, 0]
				};
				self.is_cu_chroma_qp_offset_coded = true;
			}
			// Mode-dependent scans for intra 4x4 and 8x8 TUs (by the luma
			// size: chroma 4x4, and 8x8 in 4:4:4).
			let scan = |mode: u32| -> usize {
				if cu.intra && log2 < 4 {
					if (6..=14).contains(&mode) {
						SCAN_VERT
					} else if (22..=30).contains(&mode) {
						SCAN_HORIZ
					} else {
						SCAN_DIAG
					}
				} else {
					SCAN_DIAG
				}
			};
			if cbf_luma {
				self.residual(cu, x0, y0, log2, 0, scan(luma_mode), luma_mode, 0);
			}
			if let Some((xl, yl, l2c)) = chroma {
				// Cross-component prediction (4:4:4): chroma residual plus a
				// scaled copy of the luma residual.
				let cross = pps.cross_component_prediction
					&& cbf_luma
					&& (!cu.intra || cu.chroma_dm[pbc])
					&& log2 == l2c;
				for c in 1..3 {
					let res_scale = if cross { self.cross_component_scale(c - 1) } else { 0 };
					for i in 0..nsub {
						let (xc, yc) = (xl >> sps.hshift[c], (yl >> sps.vshift[c]) + (i << l2c) as i32);
						if cu.intra {
							self.intra_pred(xc, yc, l2c, c, chroma_mode, no_edge_filters);
						}
						if cbf[c - 1][i] {
							self.residual(cu, xc, yc, l2c, c, scan(chroma_mode), chroma_mode, res_scale);
						} else if res_scale != 0 {
							self.add_cross_component(xc, yc, l2c, c, res_scale);
						}
					}
				}
			}
		} else if cu.intra {
			if let Some((xl, yl, l2c)) = chroma {
				for c in 1..3 {
					for i in 0..nsub {
						let (xc, yc) = (xl >> sps.hshift[c], (yl >> sps.vshift[c]) + (i << l2c) as i32);
						self.intra_pred(xc, yc, l2c, c, chroma_mode, no_edge_filters);
					}
				}
			}
		}
		Ok(())
	}

	/// `cross_comp_pred(x0, y0, c)`: ResScaleVal of chroma component `c`
	/// (0 Cb, 1 Cr).
	fn cross_component_scale(&mut self, c: usize) -> i32 {
		let mut v = 0;
		while v < 4 && self.cabac.decode(LOG2_RES_SCALE_ABS + 4 * c + v) {
			v += 1;
		}
		if v == 0 {
			return 0;
		}
		let sign = self.cabac.decode(RES_SCALE_SIGN_FLAG + c);
		(1 << (v - 1)) * if sign { -1 } else { 1 }
	}

	/// Cross-component prediction of a chroma block with no coded residual:
	/// the residual is `(res_scale * luma residual) >> 3`.
	fn add_cross_component(&mut self, x0: i32, y0: i32, log2: u32, c: usize, res_scale: i32) {
		let n = 1usize << log2;
		for (d, &y) in self.coeffs[..n * n].iter_mut().zip(&self.res_y[..n * n]) {
			*d = i32::from(((res_scale * y) >> 3) as i16);
		}
		self.add_residual(x0, y0, n, c);
	}

	/// Adds the `n`x`n` residual in `coeffs` to the prediction at component
	/// position (`x0`, `y0`).
	fn add_residual(&mut self, x0: i32, y0: i32, n: usize, c: usize) {
		let max_v = (1i32 << self.sps.bit_depth) - 1;
		let coeffs = &self.coeffs;
		let plane = &mut self.pic.planes[c];
		let at = plane.idx(x0 as isize, y0 as isize);
		let s = plane.stride;
		px!(mut plane, d => {
			if crate::simd::enabled() {
				// Rows are padded on the right, so a 4-wide block may read (and
				// rewrite unchanged) 4 samples past its end.
				super::simd::add_residual(&mut d[..], s, at, &coeffs[..], n, max_v);
				return;
			}
			for y in 0..n {
				let row = &mut d[at + y * s..at + y * s + n];
				for (d, &r) in row.iter_mut().zip(&coeffs[y * n..y * n + n]) {
					*d = Pixel::px((d.get() + r).clamp(0, max_v));
				}
			}
		})
	}

	/// Intra prediction of one transform block (component coordinates).
	/// `no_edge_filters`: disableIntraBoundaryFilter (implicit RDPCM with
	/// transquant bypass).
	fn intra_pred(&mut self, x: i32, y: i32, log2: u32, c: usize, mode: u32, no_edge_filters: bool) {
		let n = 1usize << log2;
		let (hs, vs) = (self.sps.hshift[c], self.sps.vshift[c]);
		// Neighbour availability changes at most every 4 luma samples.
		let unit = (4 >> hs).min(4 >> vs);
		let bit_depth = self.sps.bit_depth;
		let (xl, yl) = (x << hs, y << vs);
		let constrained = self.pps.constrained_intra_pred;
		let refs = {
			let this = &*self;
			let plane = &this.pic.planes[c];
			intra::build_refs(plane, x as usize, y as usize, n, unit, bit_depth, |xn, yn| {
				let (xn, yn) = ((xn as i32) << hs, (yn as i32) << vs);
				this.available(xl, yl, xn, yn)
					&& (!constrained || this.pic.mvf[this.i4(xn, yn)].pred == PF_INTRA)
			})
		};
		let mut refs = refs;
		// Reference smoothing: luma, and 4:4:4 chroma (strong smoothing is
		// luma only).
		if !self.sps.intra_smoothing_disabled && (c == 0 || self.sps.chroma_format_idc == 3) {
			let strong = c == 0 && self.sps.strong_intra_smoothing;
			intra::filter_refs(&mut refs, n, mode, strong, bit_depth);
		}
		let plane = &mut self.pic.planes[c];
		let at = plane.idx(x as isize, y as isize);
		intra::predict(plane, at, n, mode, &refs, c == 0 && !no_edge_filters, bit_depth);
	}

	// -----------------------------------------------------------------
	// Residual coding (§7.3.8.11, §9.3.4.2.5-7) and reconstruction
	// -----------------------------------------------------------------

	/// `residual_coding()` of one transform block at component position
	/// (`x0`, `y0`), dequantisation, inverse transform and reconstruction.
	/// `pred_mode`: the block's intra prediction mode (implicit RDPCM);
	/// `res_scale`: cross-component prediction weight of a chroma block (0:
	/// none).
	#[allow(clippy::too_many_arguments)]
	fn residual(
		&mut self,
		cu: &Cu,
		x0: i32,
		y0: i32,
		log2: u32,
		c: usize,
		scan_idx: usize,
		pred_mode: u32,
		res_scale: i32,
	) {
		let sps: &Sps = &self.sps;
		let pps: &Pps = &self.pps;
		let n = 1usize << log2;
		let mut transform_skip = false;
		if pps.transform_skip_enabled && !cu.bypass && log2 <= pps.log2_max_transform_skip_size {
			transform_skip = self.cabac.decode(TRANSFORM_SKIP_FLAG + usize::from(c > 0));
		}
		// Residual DPCM (range extensions): `Some(vertical)`.
		let untransformed = transform_skip || cu.bypass;
		let mut explicit_rdpcm = None;
		if !cu.intra && sps.explicit_rdpcm && untransformed {
			if self.cabac.decode(EXPLICIT_RDPCM_FLAG + usize::from(c > 0)) {
				explicit_rdpcm = Some(self.cabac.decode(EXPLICIT_RDPCM_DIR_FLAG + usize::from(c > 0)));
			}
		}
		let implicit_rdpcm =
			cu.intra && sps.implicit_rdpcm && untransformed && (pred_mode == 10 || pred_mode == 26);
		let rdpcm = explicit_rdpcm.or(implicit_rdpcm.then_some(pred_mode == 26));
		let cabac = &mut self.cabac;

		// Last significant coefficient position: both prefixes, then both
		// suffixes.
		let (ctx_off, ctx_shift) =
			if c == 0 { (3 * (log2 - 2) + ((log2 - 1) >> 2), (log2 + 1) >> 2) } else { (15, log2 - 2) };
		let max = (log2 << 1) - 1;
		let mut px = 0;
		while px < max
			&& cabac.decode(LAST_SIGNIFICANT_COEFF_X_PREFIX + ((px >> ctx_shift) + ctx_off) as usize)
		{
			px += 1;
		}
		let mut py = 0;
		while py < max
			&& cabac.decode(LAST_SIGNIFICANT_COEFF_Y_PREFIX + ((py >> ctx_shift) + ctx_off) as usize)
		{
			py += 1;
		}
		let mut suffix = |p: u32| -> usize {
			if p > 3 {
				let len = (p >> 1) - 1;
				(((2 + (p & 1)) << len) + cabac.bypass_bits(len)) as usize
			} else {
				p as usize
			}
		};
		let mut last_x = suffix(px);
		let mut last_y = suffix(py);
		if scan_idx == SCAN_VERT {
			std::mem::swap(&mut last_x, &mut last_y);
		}
		let tabs = &SCAN_TABLES;
		let scan_idx = scan_idx.min(2);
		let sub = &tabs.sub[scan_idx];
		let size_idx = (log2 - 2) as usize & 3;
		let cg_scan = &tabs.cg[scan_idx][size_idx];
		let last_cg =
			usize::from(tabs.cg_pos[scan_idx][size_idx][((last_y >> 2) & 7) * 8 + ((last_x >> 2) & 7)]);
		let last_pos = usize::from(tabs.sub_pos[scan_idx][((last_y & 3) << 2) | (last_x & 3)]);

		let coeffs = &mut self.coeffs;
		coeffs[..n * n].fill(0);
		// coded_sub_block_flag per sub-block, with a zero border to the right
		// and below (9 x 9).
		let mut csbf = [0u8; 9 * 9];
		let mut greater1_ctx_prev_zero = false; // greater1Ctx == 0 at the end of the previous sub-block
		let mut first_subblock = true;
		let mut max_x = 0usize;
		let mut max_y = 0usize;

		// Dequantisation parameters.
		let bit_depth = sps.bit_depth;
		let (scale, shift, add, matrix): (i64, u32, i64, Option<ScaleMatrix>) = if cu.bypass {
			(0, 0, 0, None)
		} else {
			let qp = if c == 0 {
				self.qp_y + sps.qp_bd_offset
			} else {
				let off = if c == 1 {
					pps.cb_qp_offset + self.sh.cb_qp_offset
				} else {
					pps.cr_qp_offset + self.sh.cr_qp_offset
				} + self.cu_qp_offset_c[c - 1];
				let qp_i = (self.qp_y + off).clamp(-sps.qp_bd_offset, 57);
				chroma_qp_for(sps.chroma_format_idc, qp_i) + sps.qp_bd_offset
			};
			let shift = bit_depth + log2 - 5;
			let scale = i64::from(LEVEL_SCALE[(qp % 6) as usize] << (qp / 6));
			let matrix = sps.scaling_list.as_ref().filter(|_| !(transform_skip && log2 > 2)).map(|sl| {
				let sl = pps.scaling_list.as_ref().unwrap_or(sl);
				let m = 3 * usize::from(!cu.intra) + c;
				let dc = if log2 >= 4 { sl.dc[(log2 - 4) as usize][m] } else { 16 };
				(&sl.sl[(log2 - 2) as usize][m], dc)
			});
			(scale, shift, 1i64 << (shift - 1), matrix)
		};
		// Flat scaling (m = 16) folded into the scale.
		let scale_flat = scale * 16;

		// No sign hiding for lossless or residual DPCM blocks.
		let sign_hiding_allowed = pps.sign_data_hiding
			&& !cu.bypass
			&& !(implicit_rdpcm && transform_skip)
			&& explicit_rdpcm.is_none();
		// transform_skip_context_enabled_flag: one significance context for
		// untransformed blocks.
		let single_sig_ctx =
			(sps.transform_skip_context && untransformed).then_some(if c == 0 { 42 } else { 16 });
		// Persistent Rice adaptation: the statistic of this block's class.
		let persistent_rice = sps.persistent_rice_adaptation;
		let rice_cap = if persistent_rice { MAX_RICE } else { 4 };
		let sb_type = 2 * usize::from(c == 0) + usize::from(untransformed);
		let chroma_off = if c > 0 { 27 } else { 0 };
		let gt1_base = COEFF_ABS_LEVEL_GREATER1_FLAG + if c > 0 { 16 } else { 0 };
		let gt2_base = COEFF_ABS_LEVEL_GREATER2_FLAG + if c > 0 { 4 } else { 0 };
		let csbf_base = SIGNIFICANT_COEFF_GROUP_FLAG + if c > 0 { 2 } else { 0 };
		for i in (0..=last_cg).rev() {
			let (xs, ys) = (usize::from(cg_scan[i] & 15), usize::from(cg_scan[i] >> 4));
			let at = ys * 9 + xs;
			// coded_sub_block_flag of the right and lower neighbours.
			let right = csbf[at + 1];
			let below = csbf[at + 9];
			let prev_csbf = right | below << 1;
			let mut infer_dc = false;
			let coded = if i < last_cg && i > 0 {
				infer_dc = true;
				cabac.decode(csbf_base + usize::from((right | below) != 0))
			} else {
				true
			};
			csbf[at] = u8::from(coded);
			// Significant coefficients, in reverse scan order.
			let mut sig_pos = [0u8; 16];
			let mut nsig = 0usize;
			let start = if i == last_cg {
				sig_pos[0] = last_pos as u8;
				nsig = 1;
				last_pos as isize - 1
			} else {
				15
			};
			if coded {
				// sigCtx (9.3.4.2.5) as a per-scan-position map plus an
				// offset for the whole sub-block (FFmpeg's ctx_idx_map);
				// chroma offsets include its 27 luma contexts.
				let (row, off) = if let Some(ctx) = single_sig_ctx {
					(4, ctx - 2 + chroma_off)
				} else if log2 == 2 {
					(0, chroma_off)
				} else {
					let off = if c == 0 {
						(if xs > 0 || ys > 0 { 3 } else { 0 })
							+ if log2 == 3 { if scan_idx == 0 { 9 } else { 15 } } else { 21 }
					} else {
						27 + if log2 == 3 { 9 } else { 12 }
					};
					(1 + usize::from(prev_csbf), off)
				};
				let ctx_map = &tabs.sig_ctx[scan_idx][row];
				let sig_base = SIGNIFICANT_COEFF_FLAG + off;
				let mut p = start;
				while p > 0 {
					let pu = p as usize & 15;
					if cabac.decode(sig_base + usize::from(ctx_map[pu])) {
						sig_pos[nsig] = pu as u8;
						nsig += 1;
					}
					p -= 1;
				}
				if p == 0 {
					if infer_dc && nsig == 0 {
						sig_pos[nsig] = 0;
						nsig += 1;
					} else {
						// The DC position: 0 in the first sub-block, else 2.
						let inc = if single_sig_ctx.is_some() || log2 == 2 {
							usize::from(ctx_map[0]) + off
						} else if i == 0 {
							chroma_off
						} else {
							2 + off
						};
						if cabac.decode(SIGNIFICANT_COEFF_FLAG + inc) {
							sig_pos[nsig] = 0;
							nsig += 1;
						}
					}
				}
			}
			if nsig == 0 {
				continue;
			}
			// coeff_abs_level_greater1_flag for the first eight, then one
			// greater2 flag for the first coefficient above 1.
			let mut ctx_set = if i == 0 || c > 0 { 0 } else { 2 };
			if !first_subblock && greater1_ctx_prev_zero {
				ctx_set += 1;
			}
			first_subblock = false;
			let g1_ctx = gt1_base + ctx_set * 4;
			let mut greater1_ctx = 1usize;
			// Base level (1 + greater1 + greater2) of the first eight.
			let mut base = [1u8; 16];
			let mut first_g1 = 16usize;
			for (m, b) in base.iter_mut().enumerate().take(nsig.min(8)) {
				if cabac.decode(g1_ctx + greater1_ctx) {
					*b = 2;
					greater1_ctx = 0;
					if first_g1 == 16 {
						first_g1 = m;
					}
				} else if greater1_ctx > 0 && greater1_ctx < 3 {
					greater1_ctx += 1;
				}
			}
			greater1_ctx_prev_zero = greater1_ctx == 0;
			if first_g1 < 16 && cabac.decode(gt2_base + ctx_set) {
				base[first_g1] = 3;
			}
			let first_nz = sig_pos[nsig - 1];
			let last_nz = sig_pos[0];
			let sign_hidden = sign_hiding_allowed && i32::from(last_nz) - i32::from(first_nz) >= 4;
			let nsigns = (nsig - usize::from(sign_hidden)) as u32;
			// Signs MSB-first at the top of the word, in coefficient order.
			let mut signs = cabac.bypass_bits(nsigns).wrapping_shl(32 - nsigns);
			if nsigns == 0 {
				signs = 0;
			}
			let mut rice = if persistent_rice { u32::from(cabac.ctx.stat_coeff[sb_type] / 4) } else { 0 };
			// StatCoeff is updated from the sub-block's first remainder.
			let mut stat_pending = persistent_rice;
			let mut sum_abs = 0i64;
			let (bx, by) = (xs << 2, ys << 2);
			for m in 0..nsig {
				let b = i64::from(base[m]);
				// A remainder follows when the flags were all set: base 3
				// for the first greater1 coefficient, 2 for the other seven,
				// and any level after the eighth.
				let threshold = if m >= 8 {
					1
				} else if m == first_g1 {
					3
				} else {
					2
				};
				let mut level = b;
				if b == threshold {
					let rem = cabac.coeff_abs_level_remaining(rice);
					level = b + i64::from(rem);
					if level > 3i64 << rice {
						// Uncapped with persistent Rice adaptation (HM, FFmpeg);
						// bounded anyway so damaged streams keep shifts in range.
						rice = (rice + 1).min(rice_cap);
					}
					if stat_pending {
						let st = &mut cabac.ctx.stat_coeff[sb_type];
						let init = u32::from(*st / 4).min(32);
						if u64::from(rem) >= 3u64 << init {
							*st = st.saturating_add(1);
						} else if 2 * u64::from(rem) < 1u64 << init && *st > 0 {
							*st -= 1;
						}
						stat_pending = false;
					}
				}
				let p = sig_pos[m];
				if sign_hidden {
					sum_abs += level;
					if p == first_nz {
						if sum_abs & 1 != 0 {
							level = -level;
						}
					} else {
						if signs & 0x8000_0000 != 0 {
							level = -level;
						}
						signs <<= 1;
					}
				} else {
					if signs & 0x8000_0000 != 0 {
						level = -level;
					}
					signs <<= 1;
				}
				let xy = sub[usize::from(p) & 15];
				let (xc, yc) = (bx + usize::from(xy & 15), by + usize::from(xy >> 4));
				// TransCoeffLevel must fit in 16 bits (§7.4.9.11); damaged
				// streams can exceed that. The lossless path keeps the low
				// 16 bits, as FFmpeg's int16_t coefficients do.
				let v = if cu.bypass {
					i64::from(level as i16)
				} else {
					let scaled = match matrix {
						None => level * scale_flat,
						Some((mat, dc)) => {
							let m_scale = if xc == 0 && yc == 0 && log2 >= 4 {
								dc
							} else {
								let pos = match log2 {
									2 => (yc << 2) + xc,
									3 => (yc << 3) + xc,
									4 => ((yc >> 1) << 3) + (xc >> 1),
									_ => ((yc >> 2) << 3) + (xc >> 2),
								};
								mat[pos & 63]
							};
							level * scale * i64::from(m_scale)
						}
					};
					((scaled + add) >> shift).clamp(-32768, 32767)
				};
				coeffs[(yc * n + xc) & 1023] = v as i32;
				max_x = max_x.max(xc);
				max_y = max_y.max(yc);
			}
		}
		let transform_skip_rotation = sps.transform_skip_rotation;
		let cross_component = pps.cross_component_prediction;

		// The common case, an 8x8 or larger DCT block whose residual goes
		// straight into the picture: transform and add in one step.
		if !untransformed
			&& n >= 8
			&& res_scale == 0
			&& !(c == 0 && cross_component)
			&& crate::simd::enabled()
		{
			let max_v = (1i32 << bit_depth) - 1;
			let plane = &mut self.pic.planes[c];
			let at = plane.idx(x0 as isize, y0 as isize);
			let s = plane.stride;
			if (max_x | max_y) == 0 {
				let v = transform::idct_dc_value(coeffs[0], bit_depth);
				px!(mut plane, d => super::simd::dc_add(&mut d[..], s, at, n, v, max_v));
			} else {
				let (a, b) = self.tr16.split_at_mut(32 * 32);
				px!(mut plane, d => super::simd::idct16_add(
					&coeffs[..],
					n,
					max_x,
					max_y,
					bit_depth,
					a,
					b,
					&mut d[..],
					s,
					at,
					max_v,
				));
			}
			return;
		}

		// Inverse transform.
		if untransformed && transform_skip_rotation && n == 4 && cu.intra {
			// Rotated by 180 degrees (range extensions; HM rotates lossless
			// blocks too).
			coeffs[..16].reverse();
		}
		if cu.bypass {
			// Residual is the coefficients.
		} else if transform_skip {
			transform::transform_skip(&mut coeffs[..], log2, bit_depth);
		} else if cu.intra && c == 0 && log2 == 2 {
			transform::idst4(&mut coeffs[..], bit_depth);
		} else {
			transform::idct(
				&mut coeffs[..],
				n,
				max_x,
				max_y,
				bit_depth,
				&mut self.tr_tmp[..],
				&mut self.tr_tmp2[..],
				&mut self.tr16[..],
			);
		}
		if let Some(vertical) = rdpcm {
			transform::rdpcm(&mut coeffs[..], n, vertical);
		}
		if c == 0 && cross_component {
			self.res_y[..n * n].copy_from_slice(&coeffs[..n * n]);
		} else if res_scale != 0 {
			for (d, &y) in coeffs[..n * n].iter_mut().zip(&self.res_y[..n * n]) {
				*d = i32::from((*d + ((res_scale * y) >> 3)) as i16);
			}
		}
		self.add_residual(x0, y0, n, c);
	}

	// -----------------------------------------------------------------
	// Deblocking boundary strengths (§8.7.2.3-4)
	// -----------------------------------------------------------------

	fn mark_cu_edges_and_bs(&mut self, x0: i32, y0: i32, log2: u32, _cu: &Cu) {
		let n = 1 << log2;
		self.edge_bs(x0, y0, n, n, true, true);
	}

	/// bS of the transform block edges (left and top) of a TU, or of a CU
	/// coded without residual.
	fn boundary_strengths(&mut self, x0: i32, y0: i32, log2: u32, _tu: bool) {
		let n = 1 << log2;
		self.edge_bs(x0, y0, n, n, true, true);
	}

	/// bS of the left (`left`) and/or top edge of a `w`x`h` block at
	/// (`x0`, `y0`) (§8.7.2.3-4). `transform`: the edge is a transform block
	/// edge (non-zero coefficients count); otherwise a prediction block edge
	/// inside a coding unit (motion only).
	fn edge_bs(&mut self, x0: i32, y0: i32, w: i32, h: i32, transform: bool, left: bool) {
		if self.sh.deblocking_disabled {
			return;
		}
		let (pw, ph) = (self.sps.width as i32, self.sps.height as i32);
		if y0 > 0 && y0 & 7 == 0 && (left || !transform) && self.edge_ok(x0, y0, x0, y0 - 1) {
			for x in (x0..(x0 + w).min(pw)).step_by(4) {
				let bs = self.bs_between(x, y0, x, y0 - 1, transform);
				let idx = self.i4(x, y0);
				self.pic.bs_h[idx] = bs;
			}
		}
		if x0 > 0 && x0 & 7 == 0 && (left || !transform) && self.edge_ok(x0, y0, x0 - 1, y0) {
			for y in (y0..(y0 + h).min(ph)).step_by(4) {
				let bs = self.bs_between(x0, y, x0 - 1, y, transform);
				let idx = self.i4(x0, y);
				self.pic.bs_v[idx] = bs;
			}
		}
	}

	/// Prediction block edges inside a coding unit (motion-based bS).
	fn pu_edge_bs(&mut self, cu_x: i32, cu_y: i32, x0: i32, y0: i32, w: i32, h: i32) {
		if self.sh.deblocking_disabled {
			return;
		}
		let (pw, ph) = (self.sps.width as i32, self.sps.height as i32);
		if y0 > cu_y && y0 & 7 == 0 {
			for x in (x0..(x0 + w).min(pw)).step_by(4) {
				let bs = self.bs_between(x, y0, x, y0 - 1, false);
				let idx = self.i4(x, y0);
				self.pic.bs_h[idx] = bs;
			}
		}
		if x0 > cu_x && x0 & 7 == 0 {
			for y in (y0..(y0 + h).min(ph)).step_by(4) {
				let bs = self.bs_between(x0, y, x0 - 1, y, false);
				let idx = self.i4(x0, y);
				self.pic.bs_v[idx] = bs;
			}
		}
	}

	/// Slice and tile rules for filtering across the edge between the
	/// block at (`x0`, `y0`) and its neighbour sample (`xn`, `yn`).
	fn edge_ok(&self, x0: i32, y0: i32, xn: i32, yn: i32) -> bool {
		let ctb_c = self.ctb_index(x0, y0);
		let ctb_n = self.ctb_index(xn, yn);
		if ctb_n == ctb_c {
			return true;
		}
		let l = &*self.layout;
		if !self.pps.loop_filter_across_tiles
			&& l.tile_id[l.ctb_addr_rs_to_ts[ctb_n] as usize]
				!= l.tile_id[l.ctb_addr_rs_to_ts[ctb_c] as usize]
		{
			return false;
		}
		!(self.pic.ctb_addr[ctb_n] != self.pic.ctb_addr[ctb_c] && !self.sh.loop_filter_across_slices)
	}

	fn bs_between(&self, xq: i32, yq: i32, xp: i32, yp: i32, transform_edge: bool) -> u8 {
		let q = self.pic.mvf[self.i4(xq, yq)];
		let p = self.pic.mvf[self.i4(xp, yp)];
		if q.pred == PF_INTRA || p.pred == PF_INTRA {
			return 2;
		}
		if transform_edge
			&& (self.pic.cbf_luma[self.i4(xq, yq)] != 0 || self.pic.cbf_luma[self.i4(xp, yp)] != 0)
		{
			return 1;
		}
		let qr = &self.refs.info;
		let pr = &self.pic.slices[self.pic.ctb_slice[self.ctb_index(xp, yp)] as usize].refs;
		u8::from(motion_differs(&q, qr, &p, pr))
	}

	fn ctb_index(&self, x: i32, y: i32) -> usize {
		let l = self.sps.log2_ctb_size;
		((y >> l) * self.sps.ctb_width as i32 + (x >> l)) as usize
	}

	// -----------------------------------------------------------------
	// Inter prediction units
	// -----------------------------------------------------------------

	fn prediction_unit(
		&mut self,
		cu: &mut Cu,
		x0: i32,
		y0: i32,
		w: i32,
		h: i32,
		part_idx: usize,
	) -> Result<(), DecodeError> {
		let skip = self.pic.skip[self.min_cb(x0, y0)] != 0;
		let pb = Pb {
			xcb: cu.x,
			ycb: cu.y,
			ncbs: 1 << cu.log2_size,
			x: x0,
			y: y0,
			w,
			h,
			part_idx,
			part: cu.part,
		};
		let mut mv;
		if !skip {
			cu.merge_flag = self.cabac.decode(MERGE_FLAG);
		} else {
			cu.merge_flag = true;
		}
		if skip || cu.merge_flag {
			let merge_idx = if self.sh.max_num_merge_cand > 1 {
				let mut i = usize::from(self.cabac.decode(MERGE_IDX));
				if i != 0 {
					while i < self.sh.max_num_merge_cand as usize - 1 && self.cabac.bypass() {
						i += 1;
					}
				}
				i
			} else {
				0
			};
			mv = self.merge_mode(pb, merge_idx);
		} else {
			let mut pred_idc = 0; // 0 L0, 1 L1, 2 BI
			if self.sh.slice_type == SliceType::B {
				pred_idc = if w + h == 12 {
					usize::from(self.cabac.decode(INTER_PRED_IDC + 4))
				} else if self.cabac.decode(INTER_PRED_IDC + self.ct_depth as usize) {
					2
				} else {
					usize::from(self.cabac.decode(INTER_PRED_IDC + 4))
				};
			}
			mv = MvField::default();
			let mut mvd = [[0i32; 2]; 2];
			let mut mvp_flag = [false; 2];
			if pred_idc != 1 {
				mv.ref_idx[0] = self.ref_idx(0) as i8;
				mvd[0] = self.mvd();
				mvp_flag[0] = self.cabac.decode(MVP_LX_FLAG);
				mv.pred |= PF_L0;
			}
			if pred_idc != 0 {
				mv.ref_idx[1] = self.ref_idx(1) as i8;
				if self.sh.mvd_l1_zero && pred_idc == 2 {
					mvd[1] = [0, 0];
				} else {
					mvd[1] = self.mvd();
				}
				mvp_flag[1] = self.cabac.decode(MVP_LX_FLAG);
				mv.pred |= PF_L1;
			}
			for l in 0..2 {
				if mv.pred & (1 << l) != 0 {
					let p = self.mvp(pb, l, mv.ref_idx[l] as usize);
					let mp = p[usize::from(mvp_flag[l])];
					mv.mv[l] = [(i32::from(mp[0]) + mvd[l][0]) as i16, (i32::from(mp[1]) + mvd[l][1]) as i16];
				}
			}
		}
		// Canonical form: unused lists carry no motion (candidates compare
		// whole fields).
		for l in 0..2 {
			if mv.pred & (1 << l) == 0 {
				mv.ref_idx[l] = -1;
				mv.mv[l] = [0, 0];
			}
		}
		self.fill_4x4(x0, y0, w, h, |p, i| p.mvf[i] = mv);
		self.pu_edge_bs(cu.x, cu.y, x0, y0, w, h);
		self.motion_compensate(x0, y0, w, h, &mv);
		Ok(())
	}

	fn ref_idx(&mut self, list: usize) -> usize {
		let n = self.sh.num_ref_idx[list] as usize;
		if n <= 1 {
			return 0;
		}
		let max = n - 1;
		let max_ctx = max.min(2);
		let mut i = 0;
		while i < max_ctx && self.cabac.decode(REF_IDX_L0 + i) {
			i += 1;
		}
		if i == 2 {
			while i < max && self.cabac.bypass() {
				i += 1;
			}
		}
		i
	}

	fn mvd(&mut self) -> [i32; 2] {
		let gx = self.cabac.decode(ABS_MVD_GREATER0_FLAG);
		let gy = self.cabac.decode(ABS_MVD_GREATER0_FLAG);
		let g1x = gx && self.cabac.decode(ABS_MVD_GREATER1_FLAG + 1);
		let g1y = gy && self.cabac.decode(ABS_MVD_GREATER1_FLAG + 1);
		let mut comp = |g0: bool, g1: bool| -> i32 {
			if !g0 {
				return 0;
			}
			let mut v = 1i32;
			if g1 {
				// abs_mvd_minus2: EG1.
				let mut k = 1u32;
				let mut val = 0i32;
				while k < 31 && self.cabac.bypass() {
					val += 1 << k;
					k += 1;
				}
				val += self.cabac.bypass_bits(k) as i32;
				v = 2 + val;
			}
			if self.cabac.bypass() { -v } else { v }
		};
		let x = comp(gx, g1x);
		let y = comp(gy, g1y);
		[x, y]
	}

	fn motion_compensate(&mut self, x0: i32, y0: i32, w: i32, h: i32, mv: &MvField) {
		let bit_depth = self.sps.bit_depth;
		let weights = self.sh.weights.as_ref();
		let (w, h) = (w as usize, h as usize);
		let (x0, y0) = (x0 as usize, y0 as usize);
		let mut lists = [0usize; 2];
		let mut nl = 0;
		for l in 0..2 {
			if mv.pred & (1 << l) != 0 {
				lists[nl] = l;
				nl += 1;
			}
		}
		let lists = &lists[..nl];
		for &l in lists {
			if self.refs.list[l].get(mv.ref_idx[l] as usize).is_none_or(|f| f.is_none()) {
				return;
			}
		}
		for c in 0..self.sps.num_comps() {
			let (hs, vs) = (self.sps.hshift[c], self.sps.vshift[c]);
			let (cx, cy, cw, ch) = (x0 >> hs, y0 >> vs, w >> hs, h >> vs);
			for (k, &l) in lists.iter().enumerate() {
				let f = self.refs.list[l][mv.ref_idx[l] as usize].as_ref().expect("checked above");
				let m = mv.mv[l];
				// Luma: quarter samples. Chroma: 1/(4 << shift) samples,
				// given to the filter in eighths.
				let (ix, iy, fx, fy) = if c == 0 {
					(
						cx as isize + (m[0] >> 2) as isize,
						cy as isize + (m[1] >> 2) as isize,
						(m[0] & 3) as usize,
						(m[1] & 3) as usize,
					)
				} else {
					(
						cx as isize + (m[0] >> (2 + hs)) as isize,
						cy as isize + (m[1] >> (2 + vs)) as isize,
						((m[0] & ((4 << hs) - 1)) << (1 - hs)) as usize,
						((m[1] & ((4 << vs) - 1)) << (1 - vs)) as usize,
					)
				};
				// Reference rows the 8-tap luma / 4-tap chroma filter reads,
				// in luma rows (a frame thread may still be decoding the
				// reference).
				let (lo, hi) = if c == 0 {
					(iy - 3, iy + ch as isize + 4)
				} else {
					((iy - 1) << vs, ((iy + ch as isize + 2) << vs) + (1 << vs) - 1)
				};
				let pred = &mut self.pred[k][..cw * ch];
				let tmp = &mut self.mc_tmp[..];
				f.with_rows(lo, hi, |fr| {
					mc::interpolate(&fr.planes[c], ix, iy, fx, fy, cw, ch, c > 0, bit_depth, pred, tmp)
				});
			}
			let wp_of = |l: usize| -> mc::Wp {
				let wt = &weights.expect("weights").l[l][mv.ref_idx[l] as usize];
				if c == 0 {
					mc::Wp { weight: wt.luma_weight, offset: wt.luma_offset }
				} else {
					mc::Wp { weight: wt.chroma_weight[c - 1], offset: wt.chroma_offset[c - 1] }
				}
			};
			let denom =
				weights.map_or(0, |wt| if c == 0 { wt.luma_log2_denom } else { wt.chroma_log2_denom });
			// Explicit weights of 1 << denom with offset 0 give exactly the
			// default prediction (the rounding terms cancel), which has a
			// vector path. Encoders signal such tables for most P slices.
			let weights = weights.filter(|_| {
				lists.iter().any(|&l| {
					let w = wp_of(l);
					w.weight != 1 << denom || w.offset != 0
				})
			});
			let plane = &mut self.pic.planes[c];
			let at = plane.idx(cx as isize, cy as isize);
			let (p0, p1) = self.pred.split_at(1);
			if lists.len() == 2 {
				let wp = weights.map(|_| (wp_of(0), wp_of(1), denom));
				mc::put_bi(plane, at, &p0[0][..], &p1[0][..], cw, ch, bit_depth, wp);
			} else {
				let wp = weights.map(|_| (wp_of(lists[0]), denom));
				mc::put_uni(plane, at, &p0[0][..], cw, ch, bit_depth, wp);
			}
		}
	}
}

/// First CTB column of the tile column containing CTB column `cx`.
fn tile_col_start(layout: &Layout, cx: usize) -> usize {
	layout.col_bd.iter().rev().map(|&b| b as usize).find(|&b| b <= cx).unwrap_or(0)
}

/// Motion-based bS: 1 when the blocks use different reference pictures or
/// a different number of MVs, or MVs differ by one integer sample or more.
pub fn motion_differs(q: &MvField, qr: &RefInfo, p: &MvField, pr: &RefInfo) -> bool {
	let poc = |m: &MvField, r: &RefInfo, l: usize| r.poc[l][(m.ref_idx[l].max(0) as usize).min(15)];
	let far = |a: [i16; 2], b: [i16; 2]| {
		(i32::from(a[0]) - i32::from(b[0])).abs() >= 4 || (i32::from(a[1]) - i32::from(b[1])).abs() >= 4
	};
	if q.pred == PF_BI && p.pred == PF_BI {
		let (q0, q1, p0, p1) = (poc(q, qr, 0), poc(q, qr, 1), poc(p, pr, 0), poc(p, pr, 1));
		if p0 == q0 && q0 == q1 && p0 == p1 {
			(far(p.mv[0], q.mv[0]) || far(p.mv[1], q.mv[1]))
				&& (far(p.mv[1], q.mv[0]) || far(p.mv[0], q.mv[1]))
		} else if p0 == q0 && p1 == q1 {
			far(p.mv[0], q.mv[0]) || far(p.mv[1], q.mv[1])
		} else if p1 == q0 && p0 == q1 {
			far(p.mv[1], q.mv[0]) || far(p.mv[0], q.mv[1])
		} else {
			true
		}
	} else if q.pred != PF_BI && p.pred != PF_BI {
		let lq = if q.pred & PF_L0 != 0 { 0 } else { 1 };
		let lp = if p.pred & PF_L0 != 0 { 0 } else { 1 };
		if poc(q, qr, lq) == poc(p, pr, lp) { far(q.mv[lq], p.mv[lp]) } else { true }
	} else {
		true
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::codecs::hevc::ps::diag_scan;

	/// The compile-time scan tables match the scan definitions (6.5.3-6.5.5)
	/// and their inverses.
	#[test]
	fn scan_tables_match_definitions() {
		let t = &SCAN_TABLES;
		for (l, n) in [1usize, 2, 4, 8].into_iter().enumerate() {
			let horiz: Vec<(u8, u8)> = (0..n * n).map(|i| ((i % n) as u8, (i / n) as u8)).collect();
			let vert: Vec<(u8, u8)> = (0..n * n).map(|i| ((i / n) as u8, (i % n) as u8)).collect();
			for (scan, want) in [(SCAN_DIAG, diag_scan(n)), (SCAN_HORIZ, horiz), (SCAN_VERT, vert)] {
				for (i, &(x, y)) in want.iter().enumerate() {
					assert_eq!(t.cg[scan][l][i], x | y << 4, "scan {scan} n {n} i {i}");
					assert_eq!(usize::from(t.cg_pos[scan][l][usize::from(y) * 8 + usize::from(x)]), i);
					if n == 4 {
						assert_eq!(t.sub[scan][i], x | y << 4);
						assert_eq!(usize::from(t.sub_pos[scan][usize::from(y) * 4 + usize::from(x)]), i);
						for row in 0..5 {
							assert_eq!(
								t.sig_ctx[scan][row][i],
								SIG_CTX_MAP[row][usize::from(y) * 4 + usize::from(x)]
							);
						}
					}
				}
			}
		}
	}
}
