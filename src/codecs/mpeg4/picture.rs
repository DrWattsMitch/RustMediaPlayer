//! MPEG-4 Part 2 macroblock layer: one video object plane (VOP) decoded
//! into a frame. Follows FFmpeg's `mpeg4_decode_mb`, `mpeg4_decode_block`,
//! `ff_h263_pred_motion`, `ff_mpeg4_pred_dc`/`pred_ac`,
//! `ff_mpeg4_set_direct_mv`, `ff_mpv_motion` and `ff_mpv_reconstruct_mb`
//! step by step, so pictures match FFmpeg's bit for bit (with
//! `-idct simple`, or Xvid's IDCT for Xvid streams, as FFmpeg picks).
//!
//! Layouts follow FFmpeg's so the prediction rules carry over directly:
//!
//! * DC/AC prediction values per 8×8 block, with a one-block border
//!   (luma rows `2 * mb_height + 1` of `b8_stride = 2 * mb_width + 1`;
//!   chroma rows `mb_height + 1` of `mb_stride = mb_width + 1`).
//! * Motion vectors per 8×8 luma block, rows `b8_stride` apart: the extra
//!   column is never written, so it reads as zero for the left/top-right
//!   neighbours outside the picture.
//!
//! Not supported: data partitioning / reversible VLCs (error-resilient
//! streams from some cameras and phones; they are rejected per picture),
//! binary shapes, studio profile, and the "STD_QPEL" bug of 2002-era
//! libavcodec builds.

use std::sync::OnceLock;

use super::gmc::{self, Sprite};
use super::idct::Idct;
use super::mc::{self, Dst, FETCH, Op, Plane};
use super::tables as t;
use crate::codecs::bitstream::{BitReader, Code, Vlc};

/// VOP coding type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VopType {
	I,
	P,
	B,
	/// Sprite (S) VOP: a P VOP that may use global motion compensation.
	S,
}

/// Encoder bugs FFmpeg works around (its `FF_BUG_*` flags that matter for
/// decoding).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Bugs {
	pub qpel_chroma: bool,
	pub qpel_chroma2: bool,
	pub edge: bool,
	pub dc_clip: bool,
	pub direct_blocksize: bool,
	pub hpel_chroma: bool,
	pub iedge: bool,
	pub xvid_ilace: bool,
	pub ump4: bool,
	pub amv: bool,
}

/// A decoded picture's planes (macroblock-aligned).
#[derive(Debug, Clone)]
pub struct Frame {
	pub planes: [Vec<u8>; 3],
	pub stride: [usize; 3],
	pub rows: [usize; 3],
}

impl Frame {
	pub fn new(mb_w: usize, mb_h: usize, fill: u8) -> Self {
		let (w, h) = (mb_w * 16, mb_h * 16);
		Self {
			planes: [vec![fill; w * h], vec![fill; w * h / 4], vec![fill; w * h / 4]],
			stride: [w, w / 2, w / 2],
			rows: [h, h / 2, h / 2],
		}
	}

	pub fn fits(&self, mb_w: usize, mb_h: usize) -> bool {
		self.stride[0] == mb_w * 16 && self.rows[0] == mb_h * 16
	}
}

/// How a reference picture's macroblock was coded, as B pictures need
/// it for direct mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MbKind {
	#[default]
	Intra,
	/// One vector (16×16, skipped or global motion).
	One,
	/// Four vectors.
	Four,
	/// Two field vectors.
	Field,
}

/// Motion side information of a reference picture.
#[derive(Debug, Clone, Default)]
pub struct MotionInfo {
	/// Per 8×8 luma block; rows `b8_stride` apart (FFmpeg `motion_val`).
	pub mv: Vec<[i16; 2]>,
	/// Per macroblock, `mb_width` per row.
	pub kind: Vec<MbKind>,
	/// Skipped (not coded, no global motion): B pictures skip them too.
	pub skip: Vec<bool>,
	pub field_mv: Vec<[[i16; 2]; 2]>,
	pub field_sel: Vec<[u8; 2]>,
}

impl MotionInfo {
	fn reset(&mut self, mb_w: usize, mb_h: usize) {
		let b8s = 2 * mb_w + 1;
		let n = mb_w * mb_h;
		self.mv.clear();
		self.mv.resize(b8s * 2 * mb_h, [0; 2]);
		self.kind.clear();
		self.kind.resize(n, MbKind::Intra);
		self.skip.clear();
		self.skip.resize(n, false);
		self.field_mv.clear();
		self.field_mv.resize(n, [[0; 2]; 2]);
		self.field_sel.clear();
		self.field_sel.resize(n, [0; 2]);
	}
}

/// A reference picture.
#[derive(Debug)]
pub struct RefPicture {
	pub frame: Frame,
	pub info: MotionInfo,
}

/// Everything a VOP's macroblocks depend on.
#[derive(Debug, Clone)]
pub struct VopParams {
	pub kind: VopType,
	pub mb_w: usize,
	pub mb_h: usize,
	pub width: i32,
	pub height: i32,
	/// FFmpeg `h_edge_pos` / `v_edge_pos`.
	pub edge_w: i32,
	pub edge_h: i32,
	pub qscale: u32,
	pub quant_precision: u32,
	pub f_code: u32,
	pub b_code: u32,
	pub no_rounding: bool,
	pub intra_dc_threshold: u32,
	pub progressive: bool,
	pub alternate_scan: bool,
	pub top_field_first: bool,
	pub quarter_sample: bool,
	pub mpeg_quant: bool,
	pub intra_matrix: [u16; 64],
	pub inter_matrix: [u16; 64],
	pub resync_marker: bool,
	pub time_increment_bits: u32,
	/// GMC sprite (S VOPs of `GMC_SPRITE` streams).
	pub sprite: Option<Sprite>,
	pub bugs: Bugs,
	pub idct: Idct,
	pub pp_time: i32,
	pub pb_time: i32,
	pub pp_field_time: i32,
	pub pb_field_time: i32,
}

/// Damage found while decoding a VOP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Damage {
	pub macroblocks: usize,
	pub first_error: Option<&'static str>,
}

struct Rl {
	vlc: Vlc,
	run: &'static [u8],
	level: &'static [u8],
	last: usize,
	max_level: [[u8; 65]; 2],
	max_run: [[u8; 65]; 2],
}

impl Rl {
	fn new(codes: &[(u16, u8)], run: &'static [u8], level: &'static [u8], last: usize) -> Self {
		let mut max_level = [[0u8; 65]; 2];
		let mut max_run = [[0u8; 65]; 2];
		for i in 0..run.len() {
			let l = usize::from(i >= last);
			let (r, lv) = (usize::from(run[i]), usize::from(level[i]));
			max_level[l][r] = max_level[l][r].max(level[i]);
			max_run[l][lv] = max_run[l][lv].max(run[i]);
		}
		Self { vlc: vlc(codes, 9), run, level, last, max_level, max_run }
	}
}

struct Tables {
	dc_lum: Vlc,
	dc_chrom: Vlc,
	intra: Rl,
	inter: Rl,
	intra_mcbpc: Vlc,
	inter_mcbpc: Vlc,
	cbpy: Vlc,
	mv: Vlc,
	mb_type_b: Vlc,
}

fn vlc(codes: &[(u16, u8)], root: u32) -> Vlc {
	let list: Vec<Code> = codes
		.iter()
		.enumerate()
		.filter(|(_, (_, len))| *len > 0)
		.map(|(i, &(code, len))| Code { code: u32::from(code), len, symbol: i as u32 })
		.collect();
	Vlc::new(&list, root).unwrap_or_else(Vlc::empty)
}

fn tables() -> &'static Tables {
	static TABLES: OnceLock<Tables> = OnceLock::new();
	TABLES.get_or_init(|| {
		let pairs = |codes: &[u8], bits: &[u8]| -> Vec<(u16, u8)> {
			codes.iter().zip(bits).map(|(&c, &b)| (u16::from(c), b)).collect()
		};
		Tables {
			dc_lum: vlc(&t::DC_LUM, 9),
			dc_chrom: vlc(&t::DC_CHROM, 9),
			intra: Rl::new(&t::INTRA_VLC, &t::INTRA_RUN, &t::INTRA_LEVEL, t::INTRA_LAST),
			inter: Rl::new(&t::INTER_VLC, &t::INTER_RUN, &t::INTER_LEVEL, t::INTER_LAST),
			intra_mcbpc: vlc(&pairs(&t::INTRA_MCBPC_CODE, &t::INTRA_MCBPC_BITS), 6),
			inter_mcbpc: vlc(&pairs(&t::INTER_MCBPC_CODE, &t::INTER_MCBPC_BITS), 7),
			cbpy: vlc(&t::CBPY, 6),
			mv: vlc(&t::MV, 9),
			mb_type_b: vlc(&[(1, 1), (1, 2), (1, 3), (1, 4)], 4),
		}
	})
}

type DecodeResult<T> = Result<T, &'static str>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MvType {
	One,
	Four,
	Field,
}

const MV_FWD: u8 = 1;
const MV_BWD: u8 = 2;

/// One macroblock's decoded syntax.
struct Mb {
	intra: bool,
	ac_pred: bool,
	skipped: bool,
	mcsel: bool,
	interlaced_dct: bool,
	mv_type: MvType,
	mv_dir: u8,
	mv: [[[i32; 2]; 4]; 2],
	field_select: [[u8; 2]; 2],
	kind: MbKind,
	blocks: [[i16; 64]; 6],
	last_index: [i32; 6],
}

impl Mb {
	fn new() -> Self {
		Self {
			intra: false,
			ac_pred: false,
			skipped: false,
			mcsel: false,
			interlaced_dct: false,
			mv_type: MvType::One,
			mv_dir: MV_FWD,
			mv: [[[0; 2]; 4]; 2],
			field_select: [[0; 2]; 2],
			kind: MbKind::One,
			blocks: [[0; 64]; 6],
			last_index: [-1; 6],
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MbEnd {
	Continue,
	SliceEnd,
}

/// State kept between VOPs: prediction buffers sized for the picture.
#[derive(Debug, Clone, Default)]
pub struct MbLayer {
	mb_w: usize,
	mb_h: usize,
	dc: [Vec<i16>; 3],
	ac: [Vec<[i16; 16]>; 3],
	qscale_table: Vec<u8>,
	done: Vec<bool>,
}

/// Per-VOP decoding context.
struct Ctx<'a> {
	p: &'a VopParams,
	fwd: Option<&'a Frame>,
	bwd: Option<&'a RefPicture>,
	b8s: usize,
	ms: usize,
	mb_x: usize,
	mb_y: usize,
	qscale: u32,
	first_slice_line: bool,
	resync_x: usize,
	resync_y: usize,
	last_mv: [[[i32; 2]; 2]; 2],
	direct_scale: [[i32; 64]; 2],
}

impl<'a> Ctx<'a> {
	fn y_dc_scale(&self) -> i32 {
		i32::from(t::Y_DC_SCALE[self.qscale as usize & 31])
	}

	fn c_dc_scale(&self) -> i32 {
		i32::from(t::C_DC_SCALE[self.qscale as usize & 31])
	}

	fn set_qscale(&mut self, q: i32) {
		self.qscale = q.clamp(1, 31) as u32;
	}

	/// Index of block `n` of the current macroblock in its prediction
	/// array (`n < 4`: luma) and that array's row stride.
	fn block_index(&self, n: usize) -> (usize, usize) {
		if n < 4 {
			let bx = 2 * self.mb_x + (n & 1);
			let by = 2 * self.mb_y + (n >> 1);
			((by + 1) * self.b8s + bx + 1, self.b8s)
		} else {
			((self.mb_y + 1) * self.ms + self.mb_x + 1, self.ms)
		}
	}

	/// Index of luma block `n` of the current macroblock in `motion_val`.
	fn mv_index(&self, n: usize) -> usize {
		(2 * self.mb_y + (n >> 1)) * self.b8s + 2 * self.mb_x + (n & 1)
	}

	fn mb_index(&self) -> usize {
		self.mb_y * self.p.mb_w + self.mb_x
	}
}

impl MbLayer {
	fn prepare(&mut self, mb_w: usize, mb_h: usize) {
		let b8s = 2 * mb_w + 1;
		let ms = mb_w + 1;
		let sizes = [b8s * (2 * mb_h + 1), ms * (mb_h + 1), ms * (mb_h + 1)];
		for ((dc, ac), size) in self.dc.iter_mut().zip(&mut self.ac).zip(sizes) {
			dc.clear();
			dc.resize(size, 1024);
			ac.clear();
			ac.resize(size, [0; 16]);
		}
		self.qscale_table.clear();
		self.qscale_table.resize(mb_w * mb_h, 0);
		self.done.clear();
		self.done.resize(mb_w * mb_h, false);
		self.mb_w = mb_w;
		self.mb_h = mb_h;
	}

	/// Decodes one VOP whose header ended at `gb`'s position into `cur`
	/// (and its motion information into `info`). `fwd`: the past
	/// reference (P/S/B), `bwd`: the future reference (B).
	pub fn decode(
		&mut self,
		gb: &mut BitReader,
		p: &VopParams,
		cur: &mut Frame,
		info: &mut MotionInfo,
		fwd: Option<&Frame>,
		bwd: Option<&RefPicture>,
	) -> Damage {
		self.prepare(p.mb_w, p.mb_h);
		if p.kind != VopType::B {
			info.reset(p.mb_w, p.mb_h);
		}
		let mut direct_scale = [[0i32; 64]; 2];
		if p.kind == VopType::B && p.pp_time != 0 {
			let [fwd_scale, bwd_scale] = &mut direct_scale;
			for (i, (f, b)) in fwd_scale.iter_mut().zip(bwd_scale.iter_mut()).enumerate() {
				let v = i as i32 - 32;
				*f = v * p.pb_time / p.pp_time;
				*b = v * (p.pb_time - p.pp_time) / p.pp_time;
			}
		}
		let mut ctx = Ctx {
			p,
			fwd,
			bwd,
			b8s: 2 * p.mb_w + 1,
			ms: p.mb_w + 1,
			mb_x: 0,
			mb_y: 0,
			qscale: p.qscale,
			first_slice_line: true,
			resync_x: 0,
			resync_y: 0,
			last_mv: [[[0; 2]; 2]; 2],
			direct_scale,
		};
		let mut first_error = None;
		let mut mb = Mb::new();
		loop {
			let slice_start = gb.pos();
			if let Err(e) = self.decode_slice(gb, &mut ctx, cur, info, &mut mb) {
				first_error.get_or_insert(e);
			}
			if ctx.mb_y >= p.mb_h {
				break;
			}
			if !resync(gb, &mut ctx, slice_start) {
				break;
			}
			self.clean_buffers(&mut ctx);
		}
		let missing = self.done.iter().filter(|d| !**d).count();
		if missing > 0 {
			self.conceal(p, cur, info, fwd);
			first_error.get_or_insert("mpeg4: macroblocks missing");
		}
		Damage { macroblocks: missing, first_error }
	}

	/// FFmpeg `ff_mpeg4_clean_buffers`, at the start of a video packet.
	fn clean_buffers(&mut self, ctx: &mut Ctx) {
		let (b8s, ms) = (ctx.b8s, ctx.ms);
		let l = 2 * ctx.mb_y * b8s + 2 * ctx.mb_x;
		let end = (l + 2 * b8s + 1).min(self.ac[0].len());
		if let Some(s) = self.ac[0].get_mut(l..end) {
			s.fill([0; 16]);
		}
		let c = ctx.mb_y * ms + ctx.mb_x;
		for comp in 1..3 {
			let end = (c + ms + 1).min(self.ac[comp].len());
			if let Some(s) = self.ac[comp].get_mut(c..end) {
				s.fill([0; 16]);
			}
		}
		ctx.last_mv[0][0] = [0; 2];
		ctx.last_mv[1][0] = [0; 2];
	}

	/// Copies macroblocks that were not decoded from the forward reference
	/// (mid-grey without one).
	fn conceal(
		&mut self,
		p: &VopParams,
		cur: &mut Frame,
		info: &mut MotionInfo,
		fwd: Option<&Frame>,
	) {
		for my in 0..p.mb_h {
			for mx in 0..p.mb_w {
				let i = my * p.mb_w + mx;
				if self.done[i] {
					continue;
				}
				for c in 0..3 {
					let size = if c == 0 { 16 } else { 8 };
					let stride = cur.stride[c];
					for y in 0..size {
						let at = (my * size + y) * stride + mx * size;
						let dst = &mut cur.planes[c][at..at + size];
						match fwd.and_then(|f| f.planes[c].get(at..at + size)) {
							Some(src) => dst.copy_from_slice(src),
							None => dst.fill(128),
						}
					}
				}
				if p.kind != VopType::B {
					info.kind[i] = MbKind::One;
					let b8s = 2 * p.mb_w + 1;
					for n in 0..4 {
						if let Some(v) = info.mv.get_mut((2 * my + (n >> 1)) * b8s + 2 * mx + (n & 1)) {
							*v = [0; 2];
						}
					}
				}
			}
		}
	}

	/// FFmpeg `decode_slice`: macroblocks from the current position to
	/// the end of the video packet.
	fn decode_slice(
		&mut self,
		gb: &mut BitReader,
		ctx: &mut Ctx,
		cur: &mut Frame,
		info: &mut MotionInfo,
		mb: &mut Mb,
	) -> DecodeResult<()> {
		ctx.first_slice_line = true;
		ctx.resync_x = ctx.mb_x;
		ctx.resync_y = ctx.mb_y;
		let p = ctx.p;
		while ctx.mb_y < p.mb_h {
			while ctx.mb_x < p.mb_w {
				if ctx.resync_x == ctx.mb_x && ctx.resync_y + 1 == ctx.mb_y {
					ctx.first_slice_line = false;
				}
				let result = self.decode_mb(gb, ctx, info, mb);
				if p.kind != VopType::B {
					update_motion_val(ctx, info, mb);
				}
				let end = result?;
				if gb.overrun() {
					return Err("mpeg4: truncated picture");
				}
				self.reconstruct(ctx, cur, mb);
				let i = ctx.mb_index();
				self.done[i] = true;
				ctx.mb_x += 1;
				if end == MbEnd::SliceEnd {
					if ctx.mb_x >= p.mb_w {
						ctx.mb_x = 0;
						ctx.mb_y += 1;
					}
					return Ok(());
				}
			}
			ctx.mb_x = 0;
			ctx.mb_y += 1;
		}
		Ok(())
	}

	fn decode_mb(
		&mut self,
		gb: &mut BitReader,
		ctx: &mut Ctx,
		info: &mut MotionInfo,
		mb: &mut Mb,
	) -> DecodeResult<MbEnd> {
		let tb = tables();
		let p = ctx.p;
		const QUANT_TAB: [i32; 4] = [-1, -2, 1, 2];
		mb.mv_dir = MV_FWD;
		mb.mv_type = MvType::One;
		mb.skipped = false;
		mb.mcsel = false;
		mb.ac_pred = false;
		mb.last_index = [-1; 6];
		mb.kind = MbKind::One;
		let xy = ctx.mb_index();
		let gmc = p.kind == VopType::S && p.sprite.is_some();
		let cbpc;
		let mut cbp;
		let intra_dquant;
		match p.kind {
			VopType::P | VopType::S => {
				let code = loop {
					if gb.bit() {
						mb.intra = false;
						if gmc {
							mb.mcsel = true;
							mb.mv[0][0] = [get_amv(ctx, 0), get_amv(ctx, 1)];
						} else {
							mb.skipped = true;
							mb.mv[0][0] = [0; 2];
						}
						return Ok(self.mb_end(gb, ctx, mb));
					}
					let c = tb.inter_mcbpc.decode(gb).ok_or("mpeg4: bad mcbpc")?;
					if c != 20 {
						break c;
					}
				};
				cbpc = code as i32;
				mb.intra = cbpc & 4 != 0;
				if mb.intra {
					intra_dquant = cbpc & 8 != 0;
				} else {
					mb.mcsel = gmc && cbpc & 16 == 0 && gb.bit();
					let cbpy = tb.cbpy.decode(gb).ok_or("mpeg4: bad cbpy")? as i32 ^ 0xF;
					cbp = (cbpc & 3) | (cbpy << 2);
					if cbpc & 8 != 0 {
						ctx.set_qscale(ctx.qscale as i32 + QUANT_TAB[gb.bits(2) as usize]);
					}
					if !p.progressive && (cbp != 0 || p.bugs.xvid_ilace) {
						mb.interlaced_dct = gb.bit();
					}
					if cbpc & 16 == 0 {
						if mb.mcsel {
							mb.mv[0][0] = [get_amv(ctx, 0), get_amv(ctx, 1)];
						} else if !p.progressive && gb.bit() {
							mb.mv_type = MvType::Field;
							mb.kind = MbKind::Field;
							mb.field_select[0] = [gb.bit() as u8, gb.bit() as u8];
							let (px, py) = pred_motion(ctx, info, 0);
							for i in 0..2 {
								let mx = decode_motion(gb, px, p.f_code)?;
								let my = decode_motion(gb, py / 2, p.f_code)?;
								mb.mv[0][i] = [mx, my];
							}
						} else {
							let (px, py) = pred_motion(ctx, info, 0);
							let mx = decode_motion(gb, px, p.f_code)?;
							let my = decode_motion(gb, py, p.f_code)?;
							mb.mv[0][0] = [mx, my];
						}
					} else {
						mb.mv_type = MvType::Four;
						mb.kind = MbKind::Four;
						for i in 0..4 {
							let (px, py) = pred_motion(ctx, info, i);
							let mx = decode_motion(gb, px, p.f_code)?;
							let my = decode_motion(gb, py, p.f_code)?;
							mb.mv[0][i] = [mx, my];
							if let Some(v) = info.mv.get_mut(ctx.mv_index(i)) {
								*v = [mx as i16, my as i16];
							}
						}
					}
					mb.blocks = [[0; 64]; 6];
					for i in 0..6 {
						self.decode_block(gb, ctx, mb, i, cbp & 32 != 0, false, false)?;
						cbp += cbp;
					}
					return Ok(self.mb_end(gb, ctx, mb));
				}
			}
			VopType::B => {
				mb.intra = false;
				if ctx.mb_x == 0 {
					ctx.last_mv = [[[0; 2]; 2]; 2];
				}
				let next = ctx.bwd.ok_or("mpeg4: B picture without references")?;
				if next.info.skip.get(xy).copied().unwrap_or(false) {
					mb.skipped = true;
					mb.mv[0][0] = [0; 2];
					mb.mv[1][0] = [0; 2];
					return Ok(self.mb_end(gb, ctx, mb));
				}
				// 0: direct, 1: bidirectional, 2: backward, 3: forward.
				let (mb_type, direct_skip);
				if gb.bit() {
					mb_type = 0;
					direct_skip = true;
					cbp = 0;
				} else {
					direct_skip = false;
					let modb2 = gb.bit();
					mb_type = tb.mb_type_b.decode(gb).ok_or("mpeg4: bad B macroblock type")?;
					if modb2 {
						cbp = 0;
					} else {
						cbp = gb.bits(6) as i32;
					}
					if mb_type != 0 && cbp != 0 && gb.bit() {
						ctx.set_qscale(ctx.qscale as i32 + gb.bits(1) as i32 * 4 - 2);
					}
				}
				let uses_fwd = mb_type == 1 || mb_type == 3;
				let uses_bwd = mb_type == 1 || mb_type == 2;
				let mut field = false;
				if !direct_skip && !p.progressive {
					if cbp != 0 {
						mb.interlaced_dct = gb.bit();
					}
					if mb_type != 0 && gb.bit() {
						field = true;
						if uses_fwd {
							mb.field_select[0] = [gb.bit() as u8, gb.bit() as u8];
						}
						if uses_bwd {
							mb.field_select[1] = [gb.bit() as u8, gb.bit() as u8];
						}
					}
				}
				if mb_type != 0 {
					mb.mv_dir = 0;
					let codes = [p.f_code, p.b_code];
					for (dir, used) in [(0usize, uses_fwd), (1, uses_bwd)] {
						if !used {
							continue;
						}
						mb.mv_dir |= if dir == 0 { MV_FWD } else { MV_BWD };
						if field {
							mb.mv_type = MvType::Field;
							for i in 0..2 {
								let lm = ctx.last_mv[dir][i];
								let mx = decode_motion_b(gb, lm[0], codes[dir]);
								let my = decode_motion_b(gb, lm[1] / 2, codes[dir]);
								mb.mv[dir][i] = [mx, my];
								ctx.last_mv[dir][i] = [mx, my * 2];
							}
						} else {
							mb.mv_type = MvType::One;
							let lm = ctx.last_mv[dir][0];
							let mx = decode_motion_b(gb, lm[0], codes[dir]);
							let my = decode_motion_b(gb, lm[1], codes[dir]);
							mb.mv[dir][0] = [mx, my];
							ctx.last_mv[dir] = [[mx, my]; 2];
						}
					}
				} else {
					let (mx, my) = if direct_skip {
						(0, 0)
					} else {
						(decode_motion_b(gb, 0, 1), decode_motion_b(gb, 0, 1))
					};
					mb.mv_dir = MV_FWD | MV_BWD;
					set_direct_mv(ctx, mb, next, mx, my);
				}
				if cbp != 0 {
					mb.blocks = [[0; 64]; 6];
				}
				for i in 0..6 {
					self.decode_block(gb, ctx, mb, i, cbp & 32 != 0, false, false)?;
					cbp += cbp;
				}
				return Ok(self.mb_end(gb, ctx, mb));
			}
			VopType::I => {
				let code = loop {
					let c = tb.intra_mcbpc.decode(gb).ok_or("mpeg4: bad intra mcbpc")?;
					if c != 8 {
						break c;
					}
				};
				cbpc = code as i32;
				mb.intra = true;
				intra_dquant = cbpc & 4 != 0;
			}
		}
		// Intra macroblock (I, or intra in P/S).
		mb.kind = MbKind::Intra;
		mb.ac_pred = gb.bit();
		let cbpy = tb.cbpy.decode(gb).ok_or("mpeg4: bad intra cbpy")? as i32;
		cbp = (cbpc & 3) | (cbpy << 2);
		let use_intra_dc_vlc = ctx.qscale < p.intra_dc_threshold;
		if intra_dquant {
			ctx.set_qscale(ctx.qscale as i32 + QUANT_TAB[gb.bits(2) as usize]);
		}
		if !p.progressive {
			mb.interlaced_dct = gb.bit();
		}
		mb.blocks = [[0; 64]; 6];
		for i in 0..6 {
			self.decode_block(gb, ctx, mb, i, cbp & 32 != 0, true, use_intra_dc_vlc)?;
			cbp += cbp;
		}
		Ok(self.mb_end(gb, ctx, mb))
	}

	/// The end-of-video-packet check after each macroblock.
	fn mb_end(&self, gb: &mut BitReader, ctx: &Ctx, _mb: &Mb) -> MbEnd {
		let p = ctx.p;
		let Some(next) = is_resync(gb, ctx) else { return MbEnd::Continue };
		if ctx.mb_x + ctx.mb_y * p.mb_w + 1 >= next {
			return MbEnd::SliceEnd;
		}
		if p.kind == VopType::B {
			let at = ctx.mb_index() + 1;
			if ctx.bwd.and_then(|b| b.info.skip.get(at).copied()).unwrap_or(false) {
				return MbEnd::Continue;
			}
		}
		MbEnd::SliceEnd
	}

	/// FFmpeg `mpeg4_decode_block`.
	#[allow(clippy::too_many_arguments)]
	fn decode_block(
		&mut self,
		gb: &mut BitReader,
		ctx: &Ctx,
		mb: &mut Mb,
		n: usize,
		coded: bool,
		intra: bool,
		use_intra_dc_vlc: bool,
	) -> DecodeResult<()> {
		let tb = tables();
		let p = ctx.p;
		let block = &mut mb.blocks[n];
		let mut i: i32;
		let mut dc_dir = 0;
		let (rl, scan, qmul, qadd);
		if intra {
			if use_intra_dc_vlc {
				let vlc = if n < 4 { &tb.dc_lum } else { &tb.dc_chrom };
				let code = vlc.decode(gb).ok_or("mpeg4: bad dc")?;
				let level = if code == 0 {
					0
				} else {
					let v = gb.bits(code);
					// get_xbits: the top bit set means positive.
					let level = if v >> (code - 1) != 0 { v as i32 } else { v as i32 - ((1 << code) - 1) };
					if code > 8 {
						gb.skip(1); // marker
					}
					level
				};
				let (lv, dir) = self.pred_dc(ctx, n, level);
				dc_dir = dir;
				block[0] = lv as i16;
				i = 0;
			} else {
				i = -1;
				dc_dir = self.pred_dc_dir(ctx, n);
			}
			rl = &tb.intra;
			scan = if mb.ac_pred {
				if dc_dir == 0 { &t::ALT_VERTICAL } else { &t::ALT_HORIZONTAL }
			} else if p.alternate_scan {
				&t::ALT_VERTICAL
			} else {
				&t::ZIGZAG
			};
			qmul = 1;
			qadd = 0;
		} else {
			if !coded {
				mb.last_index[n] = -1;
				return Ok(());
			}
			i = -1;
			rl = &tb.inter;
			scan = if p.alternate_scan { &t::ALT_VERTICAL } else { &t::ZIGZAG };
			if p.mpeg_quant {
				qmul = 1;
				qadd = 0;
			} else {
				qmul = ctx.qscale as i32 * 2;
				qadd = (ctx.qscale as i32 - 1) | 1;
			}
		}
		if coded {
			loop {
				let sym = rl.vlc.decode(gb).ok_or("mpeg4: bad ac vlc")? as usize;
				let (level, run, last);
				if sym >= rl.run.len() {
					// Escape.
					if gb.peek(1) == 0 {
						// First escape: level offset.
						gb.skip(1);
						let s = rl.vlc.decode(gb).ok_or("mpeg4: bad ac vlc")? as usize;
						if s >= rl.run.len() {
							return Err("mpeg4: bad escape");
						}
						last = usize::from(s >= rl.last);
						run = i32::from(rl.run[s]);
						let base = i32::from(rl.level[s]) * qmul + qadd;
						level = base + i32::from(rl.max_level[last][run as usize]) * qmul;
					} else if gb.peek(2) == 2 {
						// Second escape: run offset.
						gb.skip(2);
						let s = rl.vlc.decode(gb).ok_or("mpeg4: bad ac vlc")? as usize;
						if s >= rl.run.len() {
							return Err("mpeg4: bad escape");
						}
						last = usize::from(s >= rl.last);
						let l = rl.level[s];
						run = i32::from(rl.run[s]) + i32::from(rl.max_run[last][usize::from(l)]) + 1;
						level = i32::from(l) * qmul + qadd;
					} else {
						// Third escape: fixed-length.
						gb.skip(2);
						last = gb.bits(1) as usize;
						run = gb.bits(6) as i32;
						if !gb.bit() {
							return Err("mpeg4: marker missing in escape");
						}
						let mut l = gb.signed(12);
						if !gb.bit() {
							return Err("mpeg4: marker missing in escape");
						}
						l = if l > 0 { l * qmul + qadd } else { l * qmul - qadd };
						if !(-2048..=2047).contains(&l) {
							l = if l < 0 { -2048 } else { 2047 };
						}
						i += run + 1;
						if last == 0 && i > 62 || i > 63 {
							return Err("mpeg4: ac coefficients overflow");
						}
						block[usize::from(scan[i as usize])] = l as i16;
						if last != 0 {
							break;
						}
						continue;
					}
				} else {
					last = usize::from(sym >= rl.last);
					run = i32::from(rl.run[sym]);
					level = i32::from(rl.level[sym]) * qmul + qadd;
				}
				let level = if gb.bit() { -level } else { level };
				i += run + 1;
				if last == 0 && i > 62 || i > 63 {
					return Err("mpeg4: ac coefficients overflow");
				}
				block[usize::from(scan[i as usize])] = level as i16;
				if last != 0 {
					break;
				}
			}
		}
		if intra {
			if !use_intra_dc_vlc {
				let (lv, _) = self.pred_dc(ctx, n, i32::from(block[0]));
				block[0] = lv as i16;
				if i < 0 {
					i = 0;
				}
			}
			self.pred_ac(ctx, mb.ac_pred, n, dc_dir, &mut mb.blocks[n]);
			if mb.ac_pred {
				i = 63;
			}
		}
		mb.last_index[n] = i;
		Ok(())
	}

	/// The prediction direction of block `n` (0: left, 1: top) and the
	/// predicted DC (FFmpeg `ff_mpeg4_pred_dc` without the update).
	fn dc_pred(&self, ctx: &Ctx, n: usize) -> (i32, i32, usize, usize) {
		let (idx, wrap) = ctx.block_index(n);
		let comp = if n < 4 { 0 } else { n - 3 };
		let dc = &self.dc[comp];
		let get = |i: usize| i32::from(dc.get(i).copied().unwrap_or(1024));
		let mut a = get(idx - 1);
		let mut b = get(idx - 1 - wrap);
		let mut c = get(idx - wrap);
		if ctx.first_slice_line && n != 3 {
			if n != 2 {
				b = 1024;
				c = 1024;
			}
			if n != 1 && ctx.mb_x == ctx.resync_x {
				b = 1024;
				a = 1024;
			}
		}
		if ctx.mb_x == ctx.resync_x && ctx.mb_y == ctx.resync_y + 1 && (n == 0 || n == 4 || n == 5) {
			b = 1024;
		}
		let (pred, dir) = if (a - b).abs() < (b - c).abs() { (c, 1) } else { (a, 0) };
		(pred, dir, idx, comp)
	}

	fn pred_dc_dir(&self, ctx: &Ctx, n: usize) -> i32 {
		self.dc_pred(ctx, n).1
	}

	/// Adds the DC prediction to `level` and stores the reconstructed DC;
	/// returns the level and the prediction direction.
	fn pred_dc(&mut self, ctx: &Ctx, n: usize, level: i32) -> (i32, i32) {
		let (pred, dir, idx, comp) = self.dc_pred(ctx, n);
		let scale = if n < 4 { ctx.y_dc_scale() } else { ctx.c_dc_scale() };
		let pred = (pred + (scale >> 1)) / scale;
		let level = level + pred;
		let mut stored = level.wrapping_mul(scale);
		if stored & !2047 != 0 {
			if stored < 0 {
				stored = 0;
			} else if !ctx.p.bugs.dc_clip {
				stored = 2047;
			}
		}
		if let Some(d) = self.dc[comp].get_mut(idx) {
			*d = stored as i16;
		}
		(level, dir)
	}

	/// FFmpeg `ff_mpeg4_pred_ac`.
	fn pred_ac(&mut self, ctx: &Ctx, ac_pred: bool, n: usize, dir: i32, block: &mut [i16; 64]) {
		let (idx, wrap) = ctx.block_index(n);
		let comp = if n < 4 { 0 } else { n - 3 };
		let ac = &mut self.ac[comp];
		let q = ctx.qscale as i32;
		if ac_pred {
			let mw = ctx.p.mb_w;
			if dir == 0 {
				let src = ac[idx - 1];
				let left_q =
					if ctx.mb_x > 0 { i32::from(self.qscale_table[ctx.mb_y * mw + ctx.mb_x - 1]) } else { q };
				let same = ctx.mb_x == 0 || q == left_q || n == 1 || n == 3;
				for i in 1..8 {
					let v = i32::from(src[i]);
					let add = if same { v } else { rounded_div(v * left_q, q) };
					block[i << 3] = (i32::from(block[i << 3]) + add) as i16;
				}
			} else {
				let src = ac[idx - wrap];
				let top_q = if ctx.mb_y > 0 {
					i32::from(self.qscale_table[(ctx.mb_y - 1) * mw + ctx.mb_x])
				} else {
					q
				};
				let same = ctx.mb_y == 0 || q == top_q || n == 2 || n == 3;
				for i in 1..8 {
					let v = i32::from(src[i + 8]);
					let add = if same { v } else { rounded_div(v * top_q, q) };
					block[i] = (i32::from(block[i]) + add) as i16;
				}
			}
		}
		let dst = &mut ac[idx];
		for i in 1..8 {
			dst[i] = block[i << 3];
			dst[8 + i] = block[i];
		}
	}

	/// FFmpeg `ff_mpv_reconstruct_mb` for MPEG-4: prediction, then the
	/// residual.
	fn reconstruct(&mut self, ctx: &Ctx, cur: &mut Frame, mb: &mut Mb) {
		let p = ctx.p;
		let xy = ctx.mb_index();
		self.qscale_table[xy] = ctx.qscale as u8;
		if !mb.intra {
			// FFmpeg clears the intra prediction entries of inter
			// macroblocks (`ff_clean_intra_table_entries`).
			let (l, b8s) = ctx.block_index(0);
			for i in [l, l + 1, l + b8s, l + b8s + 1] {
				self.dc[0][i] = 1024;
				self.ac[0][i] = [0; 16];
			}
			let (c, _) = ctx.block_index(4);
			for comp in 1..3 {
				self.dc[comp][c] = 1024;
				self.ac[comp][c] = [0; 16];
			}
		}
		let (ls, cs) = (cur.stride[0], cur.stride[1]);
		let dest = [
			ctx.mb_y * 16 * ls + ctx.mb_x * 16,
			ctx.mb_y * 8 * cs + ctx.mb_x * 8,
			ctx.mb_y * 8 * cs + ctx.mb_x * 8,
		];
		let (dct_ls, dct_off) = if mb.interlaced_dct { (2 * ls, ls) } else { (ls, 8 * ls) };
		let block_dst = |i: usize| -> (usize, usize, usize) {
			match i {
				0 => (0, dest[0], dct_ls),
				1 => (0, dest[0] + 8, dct_ls),
				2 => (0, dest[0] + dct_off, dct_ls),
				3 => (0, dest[0] + dct_off + 8, dct_ls),
				4 => (1, dest[1], cs),
				_ => (2, dest[2], cs),
			}
		};
		if mb.intra {
			let q = ctx.qscale as i32;
			for i in 0..6 {
				let dc_scale = if i < 4 { ctx.y_dc_scale() } else { ctx.c_dc_scale() };
				let block = &mut mb.blocks[i];
				if p.mpeg_quant {
					dequant_mpeg_intra(block, q, dc_scale, &p.intra_matrix);
				} else {
					dequant_h263_intra(block, q, dc_scale);
				}
				let (c, at, stride) = block_dst(i);
				p.idct.put(block, &mut cur.planes[c], at, stride);
			}
			return;
		}
		self.motion(ctx, cur, mb);
		for i in 0..6 {
			if mb.last_index[i] < 0 {
				continue;
			}
			let block = &mut mb.blocks[i];
			if p.mpeg_quant {
				dequant_mpeg_inter(block, ctx.qscale as i32, &p.inter_matrix);
			}
			let (c, at, stride) = block_dst(i);
			p.idct.add(block, &mut cur.planes[c], at, stride);
		}
	}

	/// Motion-compensated prediction of an inter macroblock.
	fn motion(&self, ctx: &Ctx, cur: &mut Frame, mb: &Mb) {
		let p = ctx.p;
		let mut op = if p.no_rounding && p.kind != VopType::B { Op::PutNoRnd } else { Op::Put };
		if mb.mcsel {
			if let (Some(fwd), Some(sprite)) = (ctx.fwd, p.sprite.as_ref()) {
				gmc::motion(sprite, p, ctx.mb_x, ctx.mb_y, fwd, cur, op == Op::PutNoRnd);
			}
			return;
		}
		if mb.mv_dir & MV_FWD != 0 {
			if let Some(fwd) = ctx.fwd {
				mv_motion(ctx, cur, fwd, mb, 0, op);
			}
			op = Op::Avg;
		}
		if mb.mv_dir & MV_BWD != 0 {
			if let Some(bwd) = ctx.bwd {
				mv_motion(ctx, cur, &bwd.frame, mb, 1, op);
			}
		}
	}
}

fn rounded_div(a: i32, b: i32) -> i32 {
	if a >= 0 { (a + (b >> 1)) / b } else { -((-a + (b >> 1)) / b) }
}

fn dequant_h263_intra(block: &mut [i16; 64], q: i32, dc_scale: i32) {
	block[0] = (i32::from(block[0]) * dc_scale) as i16;
	let qmul = q << 1;
	let qadd = (q - 1) | 1;
	for v in &mut block[1..] {
		let l = i32::from(*v);
		if l != 0 {
			*v = if l < 0 { l * qmul - qadd } else { l * qmul + qadd } as i16;
		}
	}
}

/// FFmpeg `dct_unquantize_mpeg2_intra_c` (the default, not bit-exact
/// variant: no mismatch control).
fn dequant_mpeg_intra(block: &mut [i16; 64], q: i32, dc_scale: i32, matrix: &[u16; 64]) {
	block[0] = (i32::from(block[0]) * dc_scale) as i16;
	let q2 = q << 1;
	for j in 1..64 {
		let l = i32::from(block[j]);
		if l != 0 {
			let m = (l.abs() * q2 * i32::from(matrix[j])) >> 4;
			block[j] = if l < 0 { -m } else { m } as i16;
		}
	}
}

/// FFmpeg `dct_unquantize_mpeg2_inter_c` (with mismatch control).
fn dequant_mpeg_inter(block: &mut [i16; 64], q: i32, matrix: &[u16; 64]) {
	let q2 = q << 1;
	let mut sum: i32 = -1;
	for j in 0..64 {
		let l = i32::from(block[j]);
		if l != 0 {
			let m = (((l.abs() << 1) + 1) * q2 * i32::from(matrix[j])) >> 5;
			let v = if l < 0 { -m } else { m };
			block[j] = v as i16;
			sum = sum.wrapping_add(v);
		}
	}
	block[63] ^= (sum & 1) as i16;
}

/// FFmpeg `ff_h263_decode_motion` (MPEG-4: no long vectors). `Err` on an
/// invalid code (P pictures stop the slice there).
fn decode_motion(gb: &mut BitReader, pred: i32, f_code: u32) -> DecodeResult<i32> {
	let code = tables().mv.decode(gb).ok_or("mpeg4: bad motion vector")? as i32;
	Ok(motion_value(gb, code, pred, f_code))
}

/// B pictures use the invalid-code value 0xffff as a vector, as FFmpeg
/// does.
fn decode_motion_b(gb: &mut BitReader, pred: i32, f_code: u32) -> i32 {
	match tables().mv.decode(gb) {
		Some(code) => motion_value(gb, code as i32, pred, f_code),
		None => 0xffff,
	}
}

fn motion_value(gb: &mut BitReader, code: i32, pred: i32, f_code: u32) -> i32 {
	if code == 0 {
		return pred;
	}
	let sign = gb.bit();
	let shift = f_code.saturating_sub(1);
	let mut val = code;
	if shift > 0 {
		val = ((val - 1) << shift) | gb.bits(shift) as i32;
		val += 1;
	}
	if sign {
		val = -val;
	}
	val += pred;
	let bits = 5 + f_code;
	(val << (32 - bits)) >> (32 - bits)
}

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
	a.max(b).min(a.min(b).max(c))
}

/// FFmpeg `ff_h263_pred_motion` for luma block `block` of the current
/// macroblock.
fn pred_motion(ctx: &Ctx, info: &mut MotionInfo, block: usize) -> (i32, i32) {
	const OFF: [isize; 4] = [2, 1, 1, -1];
	let wrap = ctx.b8s as isize;
	let at = ctx.mv_index(block) as isize;
	let get = |info: &MotionInfo, d: isize| -> [i32; 2] {
		let v = usize::try_from(at + d).ok().and_then(|i| info.mv.get(i)).copied().unwrap_or([0; 2]);
		[i32::from(v[0]), i32::from(v[1])]
	};
	let a = get(info, -1);
	if ctx.first_slice_line && block < 3 {
		match block {
			0 => {
				if ctx.mb_x == ctx.resync_x {
					(0, 0)
				} else if ctx.mb_x + 1 == ctx.resync_x {
					let c = get(info, OFF[0] - wrap);
					if ctx.mb_x == 0 {
						(c[0], c[1])
					} else {
						(mid_pred(a[0], 0, c[0]), mid_pred(a[1], 0, c[1]))
					}
				} else {
					(a[0], a[1])
				}
			}
			1 => {
				if ctx.mb_x + 1 == ctx.resync_x {
					let c = get(info, OFF[1] - wrap);
					(mid_pred(a[0], 0, c[0]), mid_pred(a[1], 0, c[1]))
				} else {
					(a[0], a[1])
				}
			}
			_ => {
				let b = get(info, -wrap);
				let c = get(info, OFF[2] - wrap);
				let mut a = a;
				if ctx.mb_x == ctx.resync_x {
					// FFmpeg zeroes the stored left vector here.
					a = [0; 2];
					if let Some(v) = usize::try_from(at - 1).ok().and_then(|i| info.mv.get_mut(i)) {
						*v = [0; 2];
					}
				}
				(mid_pred(a[0], b[0], c[0]), mid_pred(a[1], b[1], c[1]))
			}
		}
	} else {
		let b = get(info, -wrap);
		let c = get(info, OFF[block] - wrap);
		(mid_pred(a[0], b[0], c[0]), mid_pred(a[1], b[1], c[1]))
	}
}

/// FFmpeg `ff_h263_update_motion_val` (P/S/I pictures).
fn update_motion_val(ctx: &Ctx, info: &mut MotionInfo, mb: &Mb) {
	let xy = ctx.mb_index();
	if let Some(s) = info.skip.get_mut(xy) {
		*s = mb.skipped;
	}
	if let Some(k) = info.kind.get_mut(xy) {
		*k = if mb.intra { MbKind::Intra } else { mb.kind };
	}
	if mb.mv_type == MvType::Four && !mb.intra {
		return;
	}
	let (mx, my) = if mb.intra {
		(0, 0)
	} else if mb.mv_type == MvType::One {
		(mb.mv[0][0][0], mb.mv[0][0][1])
	} else {
		let sx = mb.mv[0][0][0] + mb.mv[0][1][0];
		let sy = mb.mv[0][0][1] + mb.mv[0][1][1];
		if let Some(f) = info.field_mv.get_mut(xy) {
			for (dst, mv) in f.iter_mut().zip(&mb.mv[0]) {
				*dst = [mv[0] as i16, mv[1] as i16];
			}
		}
		if let Some(f) = info.field_sel.get_mut(xy) {
			*f = mb.field_select[0];
		}
		((sx >> 1) | (sx & 1), sy)
	};
	for n in 0..4 {
		if let Some(v) = info.mv.get_mut(ctx.mv_index(n)) {
			*v = [mx as i16, my as i16];
		}
	}
}

/// FFmpeg `ff_mpeg4_set_direct_mv`.
fn set_direct_mv(ctx: &Ctx, mb: &mut Mb, next: &RefPicture, mx: i32, my: i32) {
	let p = ctx.p;
	let xy = ctx.mb_index();
	let colocated = next.info.kind.get(xy).copied().unwrap_or(MbKind::Intra);
	let one = |mb: &mut Mb, i: usize, b: usize| {
		let pv = next.info.mv.get(ctx.mv_index(b)).copied().unwrap_or([0; 2]);
		for (c, d) in [(0usize, mx), (1, my)] {
			let pm = i32::from(pv[c]);
			let (f, bk) = if ((pm + 32) as u32) < 64 {
				let f = ctx.direct_scale[0][(pm + 32) as usize] + d;
				(f, if d != 0 { f - pm } else { ctx.direct_scale[1][(pm + 32) as usize] })
			} else {
				let pp = p.pp_time as u16 as i32;
				let pb = p.pb_time as u16 as i32;
				let f = if pp != 0 { pm * pb / pp + d } else { d };
				(
					f,
					if d != 0 {
						f - pm
					} else if pp != 0 {
						pm * (pb - pp) / pp
					} else {
						0
					},
				)
			};
			mb.mv[0][i][c] = f;
			mb.mv[1][i][c] = bk;
		}
	};
	match colocated {
		MbKind::Four => {
			mb.mv_type = MvType::Four;
			for i in 0..4 {
				one(mb, i, i);
			}
		}
		MbKind::Field => {
			mb.mv_type = MvType::Field;
			let fmv = next.info.field_mv.get(xy).copied().unwrap_or_default();
			let fsel = next.info.field_sel.get(xy).copied().unwrap_or_default();
			for i in 0..2 {
				let fs = i32::from(fsel[i]);
				mb.field_select[0][i] = fsel[i];
				mb.field_select[1][i] = i as u8;
				let ii = i as i32;
				let (pp, pb) = if p.top_field_first {
					(p.pp_field_time - fs + ii, p.pb_field_time - fs + ii)
				} else {
					(p.pp_field_time + fs - ii, p.pb_field_time + fs - ii)
				};
				// FFmpeg keeps these in uint16_t.
				let (pp, pb) = (pp as u16 as i32, pb as u16 as i32);
				let pp = pp.max(1);
				for (c, d) in [(0usize, mx), (1, my)] {
					let pm = i32::from(fmv[i][c]);
					let f = pm * pb / pp + d;
					mb.mv[0][i][c] = f;
					mb.mv[1][i][c] = if d != 0 { f - pm } else { pm * (pb - pp) / pp };
				}
			}
		}
		_ => {
			one(mb, 0, 0);
			for i in 1..4 {
				mb.mv[0][i] = mb.mv[0][0];
				mb.mv[1][i] = mb.mv[1][0];
			}
			mb.mv_type =
				if p.bugs.direct_blocksize || !p.quarter_sample { MvType::One } else { MvType::Four };
		}
	}
}

/// FFmpeg `mpeg4_is_resync`: `Some(mb_num)` if a video packet (or the
/// end of the VOP) follows.
fn is_resync(gb: &mut BitReader, ctx: &Ctx) -> Option<usize> {
	let p = ctx.p;
	let mut bits_count = gb.pos();
	let size = gb.limit();
	let mut v = gb.peek(16);
	let pict = match p.kind {
		VopType::I => 1,
		VopType::P => 2,
		VopType::B => 3,
		VopType::S => 4,
	};
	while v <= 0xFF {
		if p.kind == VopType::B || v >> (8 - pict) != 1 {
			break;
		}
		gb.skip(8 + pict as usize);
		bits_count += 8 + pict as usize;
		v = gb.peek(16);
	}
	let mb_num = p.mb_w * p.mb_h;
	if bits_count + 8 >= size {
		let v = (v >> 8) | (0x7F >> (7 - (bits_count & 7)));
		if v == 0x7F {
			return Some(mb_num);
		}
	} else {
		const PREFIX: [u32; 8] = [0x7F00, 0x7E00, 0x7C00, 0x7800, 0x7000, 0x6000, 0x4000, 0x0000];
		if v == PREFIX[bits_count & 7] {
			let mut probe = gb.clone();
			probe.skip(1);
			probe.align();
			let mut len = 0;
			while len < 32 && !probe.bit() {
				len += 1;
			}
			let mb_num_bits = mb_num_bits(mb_num);
			let n = probe.bits(mb_num_bits) as usize;
			let n = if n == 0 || n > mb_num || probe.pos() + 6 > size { usize::MAX } else { n };
			if len >= prefix_length(p) {
				return Some(n);
			}
		}
	}
	None
}

fn mb_num_bits(mb_num: usize) -> u32 {
	let v = mb_num.saturating_sub(1).max(1);
	usize::BITS - v.leading_zeros()
}

fn prefix_length(p: &VopParams) -> u32 {
	match p.kind {
		VopType::I => 16,
		VopType::P | VopType::S => p.f_code + 15,
		VopType::B => p.f_code.max(p.b_code).max(2) + 15,
	}
}

/// FFmpeg `ff_mpeg4_decode_video_packet_header`.
fn video_packet_header(gb: &mut BitReader, ctx: &mut Ctx) -> bool {
	let p = ctx.p;
	if gb.pos() + 20 > gb.limit() {
		return false;
	}
	let mut len = 0;
	while len < 32 && !gb.bit() {
		len += 1;
	}
	if len != prefix_length(p) {
		return false;
	}
	let mb_num = p.mb_w * p.mb_h;
	let n = gb.bits(mb_num_bits(mb_num)) as usize;
	if n >= mb_num || n == 0 {
		return false;
	}
	ctx.mb_x = n % p.mb_w;
	ctx.mb_y = n / p.mb_w;
	let q = gb.bits(p.quant_precision);
	if q != 0 {
		ctx.qscale = q;
	}
	if gb.bit() {
		// Header extension: a copy of the VOP header fields.
		while gb.bit() {
			if gb.overrun() {
				return false;
			}
		}
		gb.skip(1);
		gb.skip(p.time_increment_bits as usize);
		gb.skip(1);
		gb.skip(2);
		gb.skip(3);
		if p.kind == VopType::S {
			if let Some(sprite) = &p.sprite {
				gmc::skip_trajectory(gb, sprite.warping_points);
			}
		}
		if p.kind != VopType::I {
			gb.skip(3);
		}
		if p.kind == VopType::B {
			gb.skip(3);
		}
	}
	!gb.overrun()
}

/// FFmpeg `ff_h263_resync` for MPEG-4: finds the next video packet.
fn resync(gb: &mut BitReader, ctx: &mut Ctx, slice_start: usize) -> bool {
	gb.skip(1);
	gb.align();
	if gb.peek(16) == 0 {
		let mut probe = gb.clone();
		if video_packet_header(&mut probe, ctx) {
			*gb = probe;
			return true;
		}
	}
	// Not where it should be: search from the start of the damaged
	// packet.
	let mut pos = (slice_start + 7) & !7;
	while gb.limit() > pos + 16 + 1 + 5 + 5 {
		let mut probe = BitReader::new(gb.data());
		probe.skip(pos);
		if probe.peek(16) == 0 && video_packet_header(&mut probe, ctx) {
			*gb = probe;
			return true;
		}
		pos += 8;
	}
	false
}

/// FFmpeg `get_amv`: the average global motion vector of the current
/// macroblock.
fn get_amv(ctx: &Ctx, n: usize) -> i32 {
	match &ctx.p.sprite {
		Some(s) => gmc::average_mv(s, ctx.p, ctx.mb_x, ctx.mb_y, n),
		None => 0,
	}
}

/// Motion compensation of one direction (FFmpeg `mpv_motion_internal`).
fn mv_motion(ctx: &Ctx, cur: &mut Frame, refp: &Frame, mb: &Mb, dir: usize, op: Op) {
	let p = ctx.p;
	match mb.mv_type {
		MvType::One => {
			let [mx, my] = mb.mv[dir][0];
			if p.quarter_sample {
				qpel_motion(ctx, cur, refp, false, false, false, mx, my, 16, op);
			} else {
				hpel_mb_motion(ctx, cur, refp, false, false, false, mx, my, 16, op);
			}
		}
		MvType::Four => apply_8x8(ctx, cur, refp, mb, dir, op),
		MvType::Field => {
			for i in 0..2 {
				let [mx, my] = mb.mv[dir][i];
				let sel = mb.field_select[dir][i] != 0;
				if p.quarter_sample {
					qpel_motion(ctx, cur, refp, true, i == 1, sel, mx, my, 8, op);
				} else {
					hpel_mb_motion(ctx, cur, refp, true, i == 1, sel, mx, my, 8, op);
				}
			}
		}
	}
}

fn plane<'f>(f: &'f Frame, c: usize, p: &VopParams) -> Plane<'f> {
	let (ew, eh) = if c == 0 { (p.edge_w, p.edge_h) } else { (p.edge_w >> 1, p.edge_h >> 1) };
	Plane { data: &f.planes[c], stride: f.stride[c], edge_w: ew, edge_h: eh }
}

/// Fetches chroma for field/frame prediction, with FFmpeg's IEDGE quirk:
/// with edge emulation of field prediction, that encoder's last fetched
/// Cb row is the first Cr row.
#[allow(clippy::too_many_arguments)]
fn fetch_chroma(
	ctx: &Ctx,
	refp: &Frame,
	x: i32,
	y: i32,
	step: i32,
	rows: usize,
	emu: bool,
	field: bool,
	cb: &mut [u8; FETCH * FETCH],
	cr: &mut [u8; FETCH * FETCH],
) {
	let p = ctx.p;
	plane(refp, 1, p).fetch(x, y, step, 9, rows, cb);
	plane(refp, 2, p).fetch(x, y, step, 9, rows, cr);
	if emu && field && p.bugs.iedge && rows >= 1 {
		// Emulated rows are laid out frame-wise in FFmpeg's buffer: the
		// Cr buffer starts one row early, over Cb's last row (frame row 9
		// of the 10 emulated). Only odd-parity reads (`y` odd) see it.
		if y & 1 == 1 && rows == 5 {
			let base = y - 1;
			let mut first_cr = [0u8; FETCH * FETCH];
			plane(refp, 2, p).fetch(x, base, 1, 9, 1, &mut first_cr);
			cb[4 * FETCH..4 * FETCH + 9].copy_from_slice(&first_cr[..9]);
		}
	}
}

/// FFmpeg `mpeg_motion_internal` for H.263-style chroma (16×16 or one
/// field of a frame macroblock, half-sample vectors).
#[allow(clippy::too_many_arguments)]
fn hpel_mb_motion(
	ctx: &Ctx,
	cur: &mut Frame,
	refp: &Frame,
	field: bool,
	bottom: bool,
	select: bool,
	mx: i32,
	my: i32,
	h: usize,
	op: Op,
) {
	let p = ctx.p;
	let fb = i32::from(field);
	let (mbx, mby) = (ctx.mb_x as i32, ctx.mb_y as i32);
	let dxy = (((my & 1) << 1) | (mx & 1)) as u32;
	let src_x = mbx * 16 + (mx >> 1);
	let src_y = (mby << (4 - fb)) + (my >> 1);
	let (uvdxy, uvsrc_x, uvsrc_y) = if p.bugs.hpel_chroma && field {
		let cmx = (mx >> 1) | (mx & 1);
		let cmy = my >> 1;
		((((cmy & 1) << 1) | (cmx & 1)) as u32, mbx * 8 + (cmx >> 1), (mby << (3 - fb)) + (cmy >> 1))
	} else {
		(dxy | (my & 2) as u32 | ((mx & 2) >> 1) as u32, src_x >> 1, src_y >> 1)
	};
	let v_edge = p.edge_h >> fb;
	let emu = (src_x as u32) >= (p.edge_w - (mx & 1) - 15).max(0) as u32
		|| (src_y as u32) >= (v_edge - (my & 1) - h as i32 + 1).max(0) as u32;
	let step = 1 << fb;
	let sel = i32::from(select);
	let mut buf = [0u8; FETCH * FETCH];
	plane(refp, 0, p).fetch(src_x, (src_y << fb) + sel, step, 17, h + 1, &mut buf);
	let (ls, cs) = (cur.stride[0], cur.stride[1]);
	let b = usize::from(bottom);
	let at = (ctx.mb_y * 16 + b) * ls + ctx.mb_x * 16;
	mc::hpel(&mut Dst { data: &mut cur.planes[0], at, stride: ls << fb }, &buf, 16, h, dxy, op);
	let ch = h >> 1;
	let mut cb = [0u8; FETCH * FETCH];
	let mut cr = [0u8; FETCH * FETCH];
	fetch_chroma(
		ctx,
		refp,
		uvsrc_x,
		(uvsrc_y << fb) + sel,
		step,
		ch + 1,
		emu,
		field,
		&mut cb,
		&mut cr,
	);
	let at = (ctx.mb_y * 8 + b) * cs + ctx.mb_x * 8;
	mc::hpel(&mut Dst { data: &mut cur.planes[1], at, stride: cs << fb }, &cb, 8, ch, uvdxy, op);
	mc::hpel(&mut Dst { data: &mut cur.planes[2], at, stride: cs << fb }, &cr, 8, ch, uvdxy, op);
}

/// FFmpeg `qpel_motion`.
#[allow(clippy::too_many_arguments)]
fn qpel_motion(
	ctx: &Ctx,
	cur: &mut Frame,
	refp: &Frame,
	field: bool,
	bottom: bool,
	select: bool,
	mx: i32,
	my: i32,
	h: usize,
	op: Op,
) {
	let p = ctx.p;
	let fb = i32::from(field);
	let (mbx, mby) = (ctx.mb_x as i32, ctx.mb_y as i32);
	let dxy = (((my & 3) << 2) | (mx & 3)) as u32;
	let src_x = mbx * 16 + (mx >> 2);
	let src_y = mby * (16 >> fb) + (my >> 2);
	let (mut cmx, mut cmy) = if field {
		(mx / 2, my >> 1)
	} else if p.bugs.qpel_chroma2 {
		const RTAB: [i32; 8] = [0, 0, 1, 1, 0, 0, 0, 1];
		((mx >> 1) + RTAB[(mx & 7) as usize], (my >> 1) + RTAB[(my & 7) as usize])
	} else if p.bugs.qpel_chroma {
		((mx >> 1) | (mx & 1), (my >> 1) | (my & 1))
	} else {
		(mx / 2, my / 2)
	};
	cmx = (cmx >> 1) | (cmx & 1);
	cmy = (cmy >> 1) | (cmy & 1);
	let uvdxy = ((cmx & 1) | ((cmy & 1) << 1)) as u32;
	cmx >>= 1;
	cmy >>= 1;
	let uvsrc_x = mbx * 8 + cmx;
	let uvsrc_y = mby * (8 >> fb) + cmy;
	let v_edge = p.edge_h >> fb;
	let emu = (src_x as u32) >= (p.edge_w - (mx & 3) - 15).max(0) as u32
		|| (src_y as u32) >= (v_edge - (my & 3) - h as i32 + 1).max(0) as u32;
	let (ls, cs) = (cur.stride[0], cur.stride[1]);
	let b = usize::from(bottom);
	let sel = i32::from(select);
	let step = 1 << fb;
	let mut buf = [0u8; FETCH * FETCH];
	if !field {
		plane(refp, 0, p).fetch(src_x, src_y, 1, 17, 17, &mut buf);
		let at = ctx.mb_y * 16 * ls + ctx.mb_x * 16;
		mc::qpel(&mut Dst { data: &mut cur.planes[0], at, stride: ls }, &buf, 16, dxy, op);
	} else {
		for half in 0..2 {
			plane(refp, 0, p).fetch(src_x + 8 * half, (src_y << 1) + sel, 2, 9, 9, &mut buf);
			let at = (ctx.mb_y * 16 + b) * ls + ctx.mb_x * 16 + 8 * half as usize;
			mc::qpel(&mut Dst { data: &mut cur.planes[0], at, stride: ls << 1 }, &buf, 8, dxy, op);
		}
	}
	let ch = h >> 1;
	let mut cb = [0u8; FETCH * FETCH];
	let mut cr = [0u8; FETCH * FETCH];
	fetch_chroma(
		ctx,
		refp,
		uvsrc_x,
		(uvsrc_y << fb) + sel,
		step,
		ch + 1,
		emu,
		field,
		&mut cb,
		&mut cr,
	);
	let at = (ctx.mb_y * 8 + b) * cs + ctx.mb_x * 8;
	mc::hpel(&mut Dst { data: &mut cur.planes[2], at, stride: cs << fb }, &cr, 8, ch, uvdxy, op);
	mc::hpel(&mut Dst { data: &mut cur.planes[1], at, stride: cs << fb }, &cb, 8, ch, uvdxy, op);
}

/// FFmpeg `ff_h263_round_chroma`.
fn round_chroma(x: i32) -> i32 {
	const TAB: [i32; 16] = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1];
	TAB[(x & 0xF) as usize] + (x >> 3)
}

/// FFmpeg `apply_8x8` + `chroma_4mv_motion`.
fn apply_8x8(ctx: &Ctx, cur: &mut Frame, refp: &Frame, mb: &Mb, dir: usize, op: Op) {
	let p = ctx.p;
	let (mbx, mby) = (ctx.mb_x as i32, ctx.mb_y as i32);
	let (ls, cs) = (cur.stride[0], cur.stride[1]);
	let mut buf = [0u8; FETCH * FETCH];
	let (mut sx, mut sy) = (0, 0);
	for i in 0..4 {
		let [mx, my] = mb.mv[dir][i];
		let (bx, by) = ((i & 1) as i32 * 8, (i >> 1) as i32 * 8);
		let at = (ctx.mb_y * 16 + by as usize) * ls + ctx.mb_x * 16 + bx as usize;
		let mut dst = Dst { data: &mut cur.planes[0], at, stride: ls };
		if p.quarter_sample {
			let mut dxy = (((my & 3) << 2) | (mx & 3)) as u32;
			let mut src_x = mbx * 16 + (mx >> 2) + bx;
			let mut src_y = mby * 16 + (my >> 2) + by;
			src_x = src_x.clamp(-16, p.width);
			if src_x == p.width {
				dxy &= !3;
			}
			src_y = src_y.clamp(-16, p.height);
			if src_y == p.height {
				dxy &= !12;
			}
			plane(refp, 0, p).fetch(src_x, src_y, 1, 9, 9, &mut buf);
			mc::qpel(&mut dst, &buf, 8, dxy, op);
			sx += mx / 2;
			sy += my / 2;
		} else {
			let mut dxy = 0;
			let src_x = (mbx * 16 + bx + (mx >> 1)).clamp(-16, p.width);
			if src_x != p.width {
				dxy |= (mx & 1) as u32;
			}
			let src_y = (mby * 16 + by + (my >> 1)).clamp(-16, p.height);
			if src_y != p.height {
				dxy |= ((my & 1) << 1) as u32;
			}
			plane(refp, 0, p).fetch(src_x, src_y, 1, 9, 9, &mut buf);
			mc::hpel(&mut dst, &buf, 8, 8, dxy, op);
			sx += mx;
			sy += my;
		}
	}
	let mx = round_chroma(sx);
	let my = round_chroma(sy);
	let mut dxy = (((my & 1) << 1) | (mx & 1)) as u32;
	let src_x = (mbx * 8 + (mx >> 1)).clamp(-8, p.width >> 1);
	if src_x == p.width >> 1 {
		dxy &= !1;
	}
	let src_y = (mby * 8 + (my >> 1)).clamp(-8, p.height >> 1);
	if src_y == p.height >> 1 {
		dxy &= !2;
	}
	let at = ctx.mb_y * 8 * cs + ctx.mb_x * 8;
	for c in 1..3 {
		plane(refp, c, p).fetch(src_x, src_y, 1, 9, 9, &mut buf);
		mc::hpel(&mut Dst { data: &mut cur.planes[c], at, stride: cs }, &buf, 8, 8, dxy, op);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn round_chroma_matches_ffmpeg() {
		assert_eq!(round_chroma(0), 0);
		assert_eq!(round_chroma(3), 1);
		assert_eq!(round_chroma(8), 1);
		assert_eq!(round_chroma(-1), 0);
		assert_eq!(round_chroma(-8), -1);
	}

	#[test]
	fn mb_num_bits_matches_av_log2() {
		// av_log2(mb_num - 1) + 1
		assert_eq!(mb_num_bits(99), 7);
		assert_eq!(mb_num_bits(396), 9);
		assert_eq!(mb_num_bits(2), 1);
	}

	#[test]
	fn rl_tables_have_maxima() {
		let tb = tables();
		assert_eq!(tb.intra.max_level[0][0], 27);
		assert_eq!(tb.inter.max_level[0][0], 12);
	}
}
