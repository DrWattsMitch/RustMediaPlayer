//! Slice and macroblock decoding (ISO/IEC 13818-2 §6.2.4–6.2.6, §7.2–7.6;
//! 11172-2 §2.4.2.7 for MPEG-1): macroblock modes, motion vectors with
//! their predictors, coded block pattern, DCT coefficients, inverse
//! quantisation with mismatch control, motion-compensated prediction and
//! reconstruction.
//!
//! Every syntax decision follows FFmpeg's `mpeg12dec.c` / `mpegvideo_motion.c`
//! (and the standard), so in-range streams reconstruct bit-exactly like
//! FFmpeg with its C IDCT.

use std::sync::OnceLock;

use super::header::{ChromaFormat, Picture, PictureType, Sequence, Structure};
use super::idct;
use super::mc::{self, RefPlane, Target};
use super::tables::*;
use crate::codecs::bitstream::{BitReader, Code, Vlc};

/// A decoded (or in-progress) frame: three planes at the coded size
/// (macroblock-aligned).
#[derive(Debug, Clone)]
pub struct Frame {
	pub planes: [Vec<u8>; 3],
	pub stride: [usize; 3],
	pub rows: [usize; 3],
}

impl Frame {
	pub fn new(seq: &Sequence) -> Self {
		let (sx, sy) = seq.chroma_format.shift();
		let w = seq.mb_width() * 16;
		let h = seq.mb_height() * 16;
		let (cw, ch) = (w >> sx, h >> sy);
		// Every macroblock is written (decoded or concealed) before the
		// frame is used, so the initial contents don't matter.
		Self {
			planes: [vec![0; w * h], vec![0; cw * ch], vec![0; cw * ch]],
			stride: [w, cw, cw],
			rows: [h, ch, ch],
		}
	}

	/// The strides and row counts of `seq`'s frames, without planes.
	pub fn new_layout(seq: &Sequence) -> Self {
		let (sx, sy) = seq.chroma_format.shift();
		let w = seq.mb_width() * 16;
		let h = seq.mb_height() * 16;
		Self { planes: Default::default(), stride: [w, w >> sx, w >> sx], rows: [h, h >> sy, h >> sy] }
	}

	/// A placeholder for a picture that is being dropped.
	pub fn empty() -> Self {
		Self { planes: Default::default(), stride: [0; 3], rows: [0; 3] }
	}

	pub fn plane(&self, i: usize) -> RefPlane<'_> {
		RefPlane {
			data: &self.planes[i],
			stride: self.stride[i],
			width: self.stride[i],
			height: self.rows[i],
		}
	}
}

// Macroblock type flags (FFmpeg's MB_TYPE_* reduced to what MPEG-1/2 use).
const QUANT: u8 = 1;
const FWD: u8 = 2;
const BWD: u8 = 4;
const PATTERN: u8 = 8;
const INTRA: u8 = 16;

struct Tables {
	dct: [Vlc; 2],
	mb_incr: Vlc,
	cbp: Vlc,
	motion: Vlc,
	dc: [Vlc; 2],
	mb_type_p: Vlc,
	mb_type_b: Vlc,
}

/// `macroblock_type` for P pictures (Table B.3): `(code, length, flags)`.
const MB_TYPE_P: [(u16, u8, u8); 7] = [
	(3, 5, INTRA),
	(1, 2, PATTERN),
	(1, 3, FWD),
	(1, 1, FWD | PATTERN),
	(1, 6, QUANT | INTRA),
	(1, 5, QUANT | PATTERN),
	(2, 5, QUANT | FWD | PATTERN),
];

/// `macroblock_type` for B pictures (Table B.4).
const MB_TYPE_B: [(u16, u8, u8); 11] = [
	(3, 5, INTRA),
	(2, 3, BWD),
	(3, 3, BWD | PATTERN),
	(2, 4, FWD),
	(3, 4, FWD | PATTERN),
	(2, 2, FWD | BWD),
	(3, 2, FWD | BWD | PATTERN),
	(1, 6, QUANT | INTRA),
	(2, 6, QUANT | BWD | PATTERN),
	(3, 6, QUANT | FWD | PATTERN),
	(2, 5, QUANT | FWD | BWD | PATTERN),
];

/// Symbols of the address increment VLC past the 33 increments.
const INCR_ESCAPE: u32 = 33;
const INCR_STUFFING: u32 = 34;

fn vlc(codes: impl Iterator<Item = (u32, u8, u32)>, root: u32) -> Vlc {
	let list: Vec<Code> = codes.map(|(code, len, symbol)| Code { code, len, symbol }).collect();
	Vlc::new(&list, root).expect("valid mpeg-1/2 vlc table")
}

fn tables() -> &'static Tables {
	static T: OnceLock<Tables> = OnceLock::new();
	T.get_or_init(|| {
		let dct = |t: &[(u16, u8, u8, u8); 113]| {
			vlc(t.iter().enumerate().map(|(i, &(c, l, _, _))| (u32::from(c), l, i as u32)), 9)
		};
		Tables {
			dct: [dct(&DCT_TABLE_ZERO), dct(&DCT_TABLE_ONE)],
			// The 36th entry (`0000 0000`) is the start-code prefix: a slice
			// that ends without one is malformed anyway.
			mb_incr: vlc(
				MB_ADDR_INCR[..35].iter().enumerate().map(|(i, &(c, l))| (u32::from(c), l, i as u32)),
				8,
			),
			cbp: vlc(MB_PATTERN.iter().enumerate().map(|(i, &(c, l))| (u32::from(c), l, i as u32)), 9),
			motion: vlc(
				MOTION_CODE.iter().enumerate().map(|(i, &(c, l))| (u32::from(c), l, i as u32)),
				8,
			),
			dc: [
				vlc(DC_SIZE_LUMA.iter().enumerate().map(|(i, &(c, l))| (u32::from(c), l, i as u32)), 9),
				vlc(DC_SIZE_CHROMA.iter().enumerate().map(|(i, &(c, l))| (u32::from(c), l, i as u32)), 10),
			],
			mb_type_p: vlc(MB_TYPE_P.iter().map(|&(c, l, f)| (u32::from(c), l, u32::from(f))), 6),
			mb_type_b: vlc(MB_TYPE_B.iter().map(|&(c, l, f)| (u32::from(c), l, u32::from(f))), 6),
		}
	})
}

/// Why a slice stopped early.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceError {
	/// An invalid code or a value out of range.
	Invalid(&'static str),
	/// The slice ran past its data.
	Truncated,
}

/// How a macroblock is predicted (`frame_motion_type` /
/// `field_motion_type`, Tables 6-17/6-18).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum MvKind {
	/// One vector for the 16×16 block (frame pictures).
	#[default]
	Frame,
	/// Frame pictures: one vector per field; field pictures: one vector
	/// for the whole macroblock from one field.
	Field,
	/// Field pictures: upper and lower 16×8 halves.
	Sixteen8,
	DualPrime,
}

/// Motion of one macroblock. B pictures' skipped macroblocks reuse the
/// previous one.
#[derive(Debug, Clone, Copy, Default)]
struct Motion {
	/// Bit 0 forward, bit 1 backward.
	dir: u8,
	kind: MvKind,
	/// `mv[s][i]`: s 0 forward / 1 backward; i as described on [`MvKind`]
	/// (dual prime: 0 the same-parity vector, 2 and 3 the derived ones).
	mv: [[[i32; 2]; 4]; 2],
	field_select: [[usize; 2]; 2],
}

/// Per-picture constants.
pub struct PicCtx<'a> {
	pub seq: &'a Sequence,
	pub pic: &'a Picture,
	pub mb_width: usize,
	/// Macroblock rows of this picture (a field has half the frame's).
	pub mb_rows: usize,
	pub fwd: Option<&'a Frame>,
	pub bwd: Option<&'a Frame>,
	/// This is the second field of a frame (the first is in the current
	/// frame and may be referenced).
	pub second_field: bool,
}

impl PicCtx<'_> {
	fn parity(&self) -> usize {
		self.pic.structure.parity()
	}

	fn is_field(&self) -> bool {
		self.pic.structure != Structure::Frame
	}

	fn scan(&self) -> &'static [u8; 64] {
		if self.pic.alternate_scan { &ALTERNATE_SCAN } else { &ZIGZAG }
	}

	/// Address of picture row `row` of plane `c` (field pictures address
	/// their own field's rows).
	fn row_addr(&self, cur: &Frame, c: usize, row: usize) -> usize {
		let stride = cur.stride[c];
		if self.is_field() { (row * 2 + self.parity()) * stride } else { row * stride }
	}

	/// Distance between consecutive rows of this picture in plane `c`.
	fn row_stride(&self, cur: &Frame, c: usize) -> usize {
		cur.stride[c] << usize::from(self.is_field())
	}
}

/// Decoder state carried through one slice.
struct SliceState {
	qscale: i32,
	last_dc: [i32; 3],
	/// `PMV[r][s][t]` (§7.6.3.1).
	pmv: [[[i32; 2]; 2]; 2],
	motion: Motion,
	/// The previous macroblock was intra (B skipped macroblocks need a
	/// predicted one before them).
	prev_intra: bool,
}

impl SliceState {
	fn reset_dc(&mut self, pic: &Picture) {
		self.last_dc = [1 << (7 + pic.intra_dc_precision); 3];
	}
}

/// Prediction of one macroblock: luma 16×16, chroma up to 16×16.
struct Pred {
	y: [u8; 256],
	c: [[u8; 256]; 2],
}

/// Decodes one slice into `cur`. `row` is the slice's first macroblock row
/// (in this picture's rows) from the start code, extended by the slice's
/// first three bits when `position_extension`; `done` (one flag per
/// macroblock of the picture) records what was reconstructed, for
/// concealment.
pub fn decode_slice(
	ctx: &PicCtx,
	cur: &mut Frame,
	done: &mut [bool],
	mut row: usize,
	position_extension: bool,
	data: &[u8],
) -> Result<(), SliceError> {
	let t = tables();
	let mut bs = BitReader::new(data);
	if position_extension {
		row += (bs.bits(3) as usize) << 7;
	}
	if row >= ctx.mb_rows {
		return Err(SliceError::Invalid("slice below the picture"));
	}
	let mut st = SliceState {
		qscale: 0,
		last_dc: [0; 3],
		pmv: [[[0; 2]; 2]; 2],
		motion: Motion::default(),
		prev_intra: true,
	};
	st.reset_dc(ctx.pic);
	st.qscale = qscale(ctx, bs.bits(5));
	if st.qscale == 0 {
		return Err(SliceError::Invalid("quantiser scale 0"));
	}
	// intra_slice_flag, intra_slice, reserved bits, extra_information_slice.
	while bs.bit() {
		bs.skip(8);
	}

	let mut x = 0usize;
	let mut y = row;
	let mut skip = read_increment(t, &mut bs)?;
	x += skip;
	if x >= ctx.mb_width {
		return Err(SliceError::Invalid("slice starts past the row end"));
	}
	skip = 0;
	// Coefficients; every block is all zero between macroblocks (the
	// reconstruction clears what it used).
	let mut blocks = [[0i16; 64]; 12];
	loop {
		// Skipped macroblocks before this one.
		for _ in 0..skip {
			if ctx.pic.kind == PictureType::I {
				return Err(SliceError::Invalid("skipped macroblock in an I picture"));
			}
			if ctx.pic.kind == PictureType::B && st.prev_intra {
				return Err(SliceError::Invalid("skipped macroblock after an intra one"));
			}
			skipped_mb(ctx, &mut st);
			reconstruct_inter(ctx, cur, &st.motion, x, y, None);
			done[y * ctx.mb_width + x] = true;
			(x, y) = advance(ctx, x, y)?;
		}

		let coded = decode_mb(ctx, t, &mut bs, &mut st, &mut blocks)?;
		if bs.overrun() {
			return Err(SliceError::Truncated);
		}
		match coded {
			Coded::Intra { field_dct } => reconstruct_intra(ctx, cur, x, y, field_dct, &mut blocks),
			Coded::Inter { cbp, field_dct } => {
				reconstruct_inter(ctx, cur, &st.motion, x, y, Some((cbp, field_dct, &mut blocks)))
			}
		}
		done[y * ctx.mb_width + x] = true;

		// End of slice: the next 23 bits are zero (start code or stuffing).
		if bs.bits_left() == 0 || bs.peek(23) == 0 {
			return Ok(());
		}
		match advance(ctx, x, y) {
			Ok(next) => (x, y) = next,
			// The picture is full: trailing bits are padding.
			Err(_) => return Ok(()),
		}
		skip = read_increment(t, &mut bs)?;
	}
}

/// Next macroblock position; slices may wrap rows in MPEG-1.
fn advance(ctx: &PicCtx, x: usize, y: usize) -> Result<(usize, usize), SliceError> {
	let (mut x, mut y) = (x + 1, y);
	if x == ctx.mb_width {
		x = 0;
		y += 1;
		if y >= ctx.mb_rows {
			return Err(SliceError::Invalid("macroblock past the picture"));
		}
	}
	Ok((x, y))
}

/// `macroblock_address_increment` - 1 (escapes and stuffing included).
fn read_increment(t: &Tables, bs: &mut BitReader) -> Result<usize, SliceError> {
	let mut skip = 0usize;
	loop {
		match t.mb_incr.decode(bs) {
			Some(INCR_ESCAPE) => skip += 33,
			Some(INCR_STUFFING) => {}
			Some(n) => return Ok(skip + n as usize),
			None => {
				return Err(if bs.overrun() {
					SliceError::Truncated
				} else {
					SliceError::Invalid("bad address increment")
				});
			}
		}
		if bs.overrun() || skip > 4096 {
			return Err(SliceError::Truncated);
		}
	}
}

fn qscale(ctx: &PicCtx, code: u32) -> i32 {
	if ctx.pic.q_scale_type {
		i32::from(NON_LINEAR_QSCALE[code as usize & 31])
	} else {
		(code as i32) << 1
	}
}

/// A skipped macroblock (§7.6.6): zero motion from the same-parity field
/// in P pictures, the previous macroblock's prediction in B pictures.
fn skipped_mb(ctx: &PicCtx, st: &mut SliceState) {
	st.reset_dc(ctx.pic);
	let parity = ctx.parity();
	if ctx.pic.kind == PictureType::P {
		st.pmv = [[[0; 2]; 2]; 2];
		st.motion = Motion {
			dir: 1,
			kind: if ctx.is_field() { MvKind::Field } else { MvKind::Frame },
			mv: [[[0; 2]; 4]; 2],
			field_select: [[parity; 2]; 2],
		};
	} else {
		let mut m = Motion {
			dir: st.motion.dir,
			kind: if ctx.is_field() { MvKind::Field } else { MvKind::Frame },
			mv: [[[0; 2]; 4]; 2],
			field_select: [[parity; 2]; 2],
		};
		for s in 0..2 {
			let scale = if ctx.pic.full_pel[s] { 2 } else { 1 };
			m.mv[s][0] = [st.pmv[0][s][0] * scale, st.pmv[0][s][1] * scale];
		}
		st.motion = m;
	}
}

enum Coded {
	Intra { field_dct: bool },
	Inter { cbp: u32, field_dct: bool },
}

fn decode_mb(
	ctx: &PicCtx,
	t: &Tables,
	bs: &mut BitReader,
	st: &mut SliceState,
	blocks: &mut [[i16; 64]; 12],
) -> Result<Coded, SliceError> {
	let pic = ctx.pic;
	let mpeg2 = ctx.seq.mpeg2;
	let nblocks = ctx.seq.chroma_format.blocks();
	let flags = match pic.kind {
		PictureType::I | PictureType::D => {
			if bs.bit() {
				INTRA
			} else if bs.bit() {
				INTRA | QUANT
			} else {
				return Err(SliceError::Invalid("bad macroblock type in an I picture"));
			}
		}
		PictureType::P => {
			t.mb_type_p.decode(bs).ok_or(SliceError::Invalid("bad macroblock type"))? as u8
		}
		PictureType::B => {
			t.mb_type_b.decode(bs).ok_or(SliceError::Invalid("bad macroblock type"))? as u8
		}
	};
	let frame_pic = !ctx.is_field();
	let parity = ctx.parity();

	if flags & INTRA != 0 {
		let field_dct = frame_pic && !pic.frame_pred_frame_dct && bs.bit();
		if flags & QUANT != 0 {
			st.qscale = qscale(ctx, bs.bits(5));
		}
		if pic.concealment_motion_vectors {
			if !frame_pic {
				bs.skip(1); // field select
			}
			let x = motion(t, bs, pic.f_code[0][0], st.pmv[0][0][0]);
			let y = motion(t, bs, pic.f_code[0][1], st.pmv[0][0][1]);
			st.pmv[0][0] = [x, y];
			st.pmv[1][0] = [x, y];
			bs.skip(1); // marker
		} else {
			st.pmv = [[[0; 2]; 2]; 2];
		}
		st.prev_intra = true;
		let scan = ctx.scan();
		for (n, block) in blocks.iter_mut().enumerate().take(nblocks) {
			if mpeg2 {
				intra_block_mpeg2(ctx, t, bs, st, block, n, scan)?;
			} else {
				intra_block_mpeg1(ctx, t, bs, st, block, n, scan)?;
			}
		}
		return Ok(Coded::Intra { field_dct });
	}

	st.prev_intra = false;
	st.reset_dc(pic);
	let mut field_dct = false;
	if pic.kind == PictureType::P && flags & FWD == 0 {
		// "No MC, coded": zero vector from the same-parity field.
		if frame_pic && !pic.frame_pred_frame_dct {
			field_dct = bs.bit();
		}
		if flags & QUANT != 0 {
			st.qscale = qscale(ctx, bs.bits(5));
		}
		st.pmv = [[[0; 2]; 2]; 2];
		st.motion = Motion {
			dir: 1,
			kind: if frame_pic { MvKind::Frame } else { MvKind::Field },
			mv: [[[0; 2]; 4]; 2],
			field_select: [[parity; 2]; 2],
		};
	} else {
		let motion_type = if frame_pic && pic.frame_pred_frame_dct {
			2
		} else {
			let mt = bs.bits(2);
			if frame_pic && flags & PATTERN != 0 {
				field_dct = bs.bit();
			}
			mt
		};
		if flags & QUANT != 0 {
			st.qscale = qscale(ctx, bs.bits(5));
		}
		let mut m = Motion { dir: (flags >> 1) & 3, ..Motion::default() };
		match (motion_type, frame_pic) {
			(2, true) => {
				m.kind = MvKind::Frame;
				for s in 0..2 {
					if m.dir & (1 << s) == 0 {
						continue;
					}
					let x = motion(t, bs, pic.f_code[s][0], st.pmv[0][s][0]);
					let y = motion(t, bs, pic.f_code[s][1], st.pmv[0][s][1]);
					st.pmv[0][s] = [x, y];
					st.pmv[1][s] = [x, y];
					let scale = if pic.full_pel[s] { 2 } else { 1 };
					m.mv[s][0] = [x * scale, y * scale];
				}
			}
			(2, false) => {
				m.kind = MvKind::Sixteen8;
				for s in 0..2 {
					if m.dir & (1 << s) == 0 {
						continue;
					}
					for r in 0..2 {
						m.field_select[s][r] = usize::from(bs.bit());
						let x = motion(t, bs, pic.f_code[s][0], st.pmv[r][s][0]);
						let y = motion(t, bs, pic.f_code[s][1], st.pmv[r][s][1]);
						st.pmv[r][s] = [x, y];
						m.mv[s][r] = [x, y];
					}
				}
			}
			(1, true) => {
				m.kind = MvKind::Field;
				for s in 0..2 {
					if m.dir & (1 << s) == 0 {
						continue;
					}
					for r in 0..2 {
						m.field_select[s][r] = usize::from(bs.bit());
						let x = motion(t, bs, pic.f_code[s][0], st.pmv[r][s][0]);
						// Field vectors are predicted in field units.
						let y = motion(t, bs, pic.f_code[s][1], st.pmv[r][s][1] >> 1);
						st.pmv[r][s] = [x, y * 2];
						m.mv[s][r] = [x, y];
					}
				}
			}
			(1, false) => {
				m.kind = MvKind::Field;
				for s in 0..2 {
					if m.dir & (1 << s) == 0 {
						continue;
					}
					m.field_select[s][0] = usize::from(bs.bit());
					let x = motion(t, bs, pic.f_code[s][0], st.pmv[0][s][0]);
					let y = motion(t, bs, pic.f_code[s][1], st.pmv[0][s][1]);
					st.pmv[0][s] = [x, y];
					st.pmv[1][s] = [x, y];
					m.mv[s][0] = [x, y];
				}
			}
			(3, _) => {
				if ctx.seq.progressive_sequence || pic.kind != PictureType::P {
					return Err(SliceError::Invalid("dual prime outside interlaced P pictures"));
				}
				m.kind = MvKind::DualPrime;
				let shift = u32::from(frame_pic);
				let x = motion(t, bs, pic.f_code[0][0], st.pmv[0][0][0]);
				let dmx = dmv(bs);
				let y = motion(t, bs, pic.f_code[0][1], st.pmv[0][0][1] >> shift);
				let dmy = dmv(bs);
				st.pmv[0][0] = [x, y << shift];
				st.pmv[1][0] = [x, y << shift];
				m.mv[0][0] = [x, y];
				m.mv[0][1] = [x, y];
				let half = |v: i32, m: i32| (v * m + i32::from(v > 0)) >> 1;
				if frame_pic {
					let mt = if pic.top_field_first { 1 } else { 3 };
					m.mv[0][2] = [half(x, mt) + dmx, half(y, mt) + dmy - 1];
					m.mv[0][3] = [half(x, 4 - mt) + dmx, half(y, 4 - mt) + dmy + 1];
				} else {
					let dy = if pic.structure == Structure::TopField { -1 } else { 1 };
					m.mv[0][2] = [half(x, 1) + dmx, half(y, 1) + dmy + dy];
				}
			}
			_ => return Err(SliceError::Invalid("reserved motion type")),
		}
		st.motion = m;
	}

	let mut cbp = 0u32;
	if flags & PATTERN != 0 {
		cbp = t.cbp.decode(bs).ok_or(SliceError::Invalid("bad coded block pattern"))?;
		if nblocks > 6 {
			cbp = (cbp << (nblocks - 6)) | bs.bits((nblocks - 6) as u32);
		}
		let scan = ctx.scan();
		for (n, block) in blocks.iter_mut().enumerate().take(nblocks) {
			if cbp & (1 << (nblocks - 1 - n)) != 0 {
				if mpeg2 {
					inter_block_mpeg2(ctx, t, bs, st, block, n, scan)?;
				} else {
					inter_block_mpeg1(t, bs, st, block, ctx, scan)?;
				}
			}
		}
	}
	Ok(Coded::Inter { cbp, field_dct })
}

/// `dmvector` (Table B.11): 0, +1 (`10`) or -1 (`11`).
fn dmv(bs: &mut BitReader) -> i32 {
	if bs.bit() { 1 - 2 * i32::from(bs.bit()) } else { 0 }
}

/// One motion vector component (§7.6.3.1): `motion_code`,
/// `motion_residual`, added to the predictor modulo the f_code range.
fn motion(t: &Tables, bs: &mut BitReader, f_code: u8, pred: i32) -> i32 {
	let Some(code) = t.motion.decode(bs) else { return pred };
	if code == 0 {
		return pred;
	}
	let negative = bs.bit();
	let shift = u32::from(f_code.clamp(1, 15)) - 1;
	let mut val = code as i32;
	if shift > 0 {
		val = ((val - 1) << shift) | bs.bits(shift) as i32;
		val += 1;
	}
	if negative {
		val = -val;
	}
	val += pred;
	// Sign-extend from 5 + shift bits (wrap into [-16 << shift, 16 << shift)).
	let bits = 5 + shift;
	(val << (32 - bits)) >> (32 - bits)
}

/// DC differential (§7.2.1).
fn dc_diff(t: &Tables, bs: &mut BitReader, chroma: bool) -> Result<i32, SliceError> {
	let size = t.dc[usize::from(chroma)].decode(bs).ok_or(SliceError::Invalid("bad dc size"))?;
	if size == 0 {
		return Ok(0);
	}
	let v = bs.bits(size) as i32;
	Ok(if v & (1 << (size - 1)) == 0 { v - (1 << size) + 1 } else { v })
}

/// One run/level pair: `None` at end of block.
enum Coeff {
	End,
	Pair { run: usize, level: i32 },
}

fn read_coeff(
	t: &Tables,
	bs: &mut BitReader,
	table: usize,
	mpeg2: bool,
) -> Result<Coeff, SliceError> {
	let idx = t.dct[table].decode(bs).ok_or(SliceError::Invalid("bad dct coefficient"))? as usize;
	let entries = if table == 0 { &DCT_TABLE_ZERO } else { &DCT_TABLE_ONE };
	let (_, _, run, level) = entries[idx];
	match level {
		127 => Ok(Coeff::End),
		0 => {
			let run = bs.bits(6) as usize;
			let level = if mpeg2 {
				bs.signed(12)
			} else {
				match bs.signed(8) {
					-128 => bs.bits(8) as i32 - 256,
					0 => bs.bits(8) as i32,
					l => l,
				}
			};
			Ok(Coeff::Pair { run, level })
		}
		l => {
			let level = if bs.bit() { -i32::from(l) } else { i32::from(l) };
			Ok(Coeff::Pair { run: usize::from(run), level })
		}
	}
}

fn chroma_matrices(seq: &Sequence, n: usize) -> (&[u8; 64], &[u8; 64]) {
	if n < 4 {
		(&seq.intra_matrix, &seq.non_intra_matrix)
	} else {
		(&seq.chroma_intra_matrix, &seq.chroma_non_intra_matrix)
	}
}

#[inline]
fn saturate(v: i32) -> i32 {
	v.clamp(-2048, 2047)
}

fn intra_block_mpeg2(
	ctx: &PicCtx,
	t: &Tables,
	bs: &mut BitReader,
	st: &mut SliceState,
	block: &mut [i16; 64],
	n: usize,
	scan: &[u8; 64],
) -> Result<(), SliceError> {
	let component = if n < 4 { 0 } else { 1 + (n & 1) };
	let diff = dc_diff(t, bs, component != 0)?;
	st.last_dc[component] += diff;
	let dc = st.last_dc[component] << (3 - ctx.pic.intra_dc_precision);
	let mut sum = dc;
	block[0] = saturate(dc) as i16;
	let (matrix, _) = chroma_matrices(ctx.seq, n);
	let table = usize::from(ctx.pic.intra_vlc_format);
	let mut i = 0usize;
	loop {
		match read_coeff(t, bs, table, true)? {
			Coeff::End => break,
			Coeff::Pair { run, level } => {
				i += run + 1;
				if i > 63 {
					return Err(SliceError::Invalid("coefficient index past 63"));
				}
				let j = usize::from(scan[i]);
				let v = saturate((level * st.qscale * i32::from(matrix[j])) / 16);
				sum ^= v;
				block[j] = v as i16;
			}
		}
		if bs.overrun() {
			return Err(SliceError::Truncated);
		}
	}
	// Mismatch control (§7.4.4): toggle the last coefficient's LSB if the
	// sum is even.
	if sum & 1 == 0 {
		block[63] ^= 1;
	}
	Ok(())
}

fn inter_block_mpeg2(
	ctx: &PicCtx,
	t: &Tables,
	bs: &mut BitReader,
	st: &SliceState,
	block: &mut [i16; 64],
	n: usize,
	scan: &[u8; 64],
) -> Result<(), SliceError> {
	let (_, matrix) = chroma_matrices(ctx.seq, n);
	let mut sum = 0i32;
	let mut i: isize = -1;
	let mut first = true;
	loop {
		let coeff = if first && bs.peek(1) == 1 {
			// First coefficient: `1s` is run 0, level ±1.
			bs.skip(1);
			Coeff::Pair { run: 0, level: if bs.bit() { -1 } else { 1 } }
		} else {
			read_coeff(t, bs, 0, true)?
		};
		first = false;
		match coeff {
			Coeff::End => break,
			Coeff::Pair { run, level } => {
				i += run as isize + 1;
				if i > 63 {
					return Err(SliceError::Invalid("coefficient index past 63"));
				}
				let j = usize::from(scan[i as usize]);
				let mag = ((2 * level.abs() + 1) * st.qscale * i32::from(matrix[j])) / 32;
				let v = saturate(if level < 0 { -mag } else { mag });
				sum ^= v;
				block[j] = v as i16;
			}
		}
		if bs.overrun() {
			return Err(SliceError::Truncated);
		}
	}
	if sum & 1 == 0 {
		block[63] ^= 1;
	}
	Ok(())
}

fn intra_block_mpeg1(
	ctx: &PicCtx,
	t: &Tables,
	bs: &mut BitReader,
	st: &mut SliceState,
	block: &mut [i16; 64],
	n: usize,
	scan: &[u8; 64],
) -> Result<(), SliceError> {
	let component = if n < 4 { 0 } else { n - 3 };
	let diff = dc_diff(t, bs, component != 0)?;
	st.last_dc[component] += diff;
	block[0] = saturate(st.last_dc[component] * 8) as i16;
	let matrix = &ctx.seq.intra_matrix;
	let mut i = 0usize;
	loop {
		match read_coeff(t, bs, 0, false)? {
			Coeff::End => break,
			Coeff::Pair { run, level } => {
				i += run + 1;
				if i > 63 {
					return Err(SliceError::Invalid("coefficient index past 63"));
				}
				let j = usize::from(scan[i]);
				// Oddification (11172-2 §2.4.4.1).
				let mag = (((level.abs() * st.qscale * i32::from(matrix[j])) >> 4) - 1) | 1;
				block[j] = saturate(if level < 0 { -mag } else { mag }) as i16;
			}
		}
		if bs.overrun() {
			return Err(SliceError::Truncated);
		}
	}
	Ok(())
}

fn inter_block_mpeg1(
	t: &Tables,
	bs: &mut BitReader,
	st: &SliceState,
	block: &mut [i16; 64],
	ctx: &PicCtx,
	scan: &[u8; 64],
) -> Result<(), SliceError> {
	let matrix = &ctx.seq.non_intra_matrix;
	let mut i: isize = -1;
	let mut first = true;
	loop {
		let coeff = if first && bs.peek(1) == 1 {
			bs.skip(1);
			Coeff::Pair { run: 0, level: if bs.bit() { -1 } else { 1 } }
		} else {
			read_coeff(t, bs, 0, false)?
		};
		first = false;
		match coeff {
			Coeff::End => break,
			Coeff::Pair { run, level } => {
				i += run as isize + 1;
				if i > 63 {
					return Err(SliceError::Invalid("coefficient index past 63"));
				}
				let j = usize::from(scan[i as usize]);
				let mag = ((((2 * level.abs() + 1) * st.qscale * i32::from(matrix[j])) >> 5) - 1) | 1;
				block[j] = saturate(if level < 0 { -mag } else { mag }) as i16;
			}
		}
		if bs.overrun() {
			return Err(SliceError::Truncated);
		}
	}
	Ok(())
}

/// Picture address and line stride of block `n` of macroblock (`x`, `y`).
fn block_addr(
	ctx: &PicCtx,
	cur: &Frame,
	x: usize,
	y: usize,
	n: usize,
	field_dct: bool,
) -> (usize, usize, usize) {
	let cf = ctx.seq.chroma_format;
	if n < 4 {
		let rs = ctx.row_stride(cur, 0);
		let (row, stride) =
			if field_dct { (y * 16 + (n >> 1), rs * 2) } else { (y * 16 + (n >> 1) * 8, rs) };
		return (0, ctx.row_addr(cur, 0, row) + x * 16 + (n & 1) * 8, stride);
	}
	let c = 1 + (n & 1);
	let idx = (n - 4) >> 1;
	let rs = ctx.row_stride(cur, c);
	match cf {
		ChromaFormat::Yuv420 => (c, ctx.row_addr(cur, c, y * 8) + x * 8, rs),
		ChromaFormat::Yuv422 | ChromaFormat::Yuv444 => {
			let (cw, k) = if cf == ChromaFormat::Yuv422 { (8, idx) } else { (16, idx & 1) };
			let xoff = if cf == ChromaFormat::Yuv444 { (idx >> 1) * 8 } else { 0 };
			let (row, stride) = if field_dct { (y * 16 + k, rs * 2) } else { (y * 16 + k * 8, rs) };
			(c, ctx.row_addr(cur, c, row) + x * cw + xoff, stride)
		}
	}
}

fn reconstruct_intra(
	ctx: &PicCtx,
	cur: &mut Frame,
	x: usize,
	y: usize,
	field_dct: bool,
	blocks: &mut [[i16; 64]; 12],
) {
	for (n, block) in blocks.iter_mut().enumerate().take(ctx.seq.chroma_format.blocks()) {
		let (c, at, stride) = block_addr(ctx, cur, x, y, n, field_dct);
		idct::put(block, &mut cur.planes[c], at, stride);
		*block = [0; 64];
	}
}

fn reconstruct_inter(
	ctx: &PicCtx,
	cur: &mut Frame,
	m: &Motion,
	x: usize,
	y: usize,
	residual: Option<(u32, bool, &mut [[i16; 64]; 12])>,
) {
	let (sx, sy) = ctx.seq.chroma_format.shift();
	let dims = [(16usize, 16usize), (16 >> sx, 16 >> sy), (16 >> sx, 16 >> sy)];
	if needs_own_frame(ctx, m) {
		// The current frame is also a source: predict into a buffer first.
		let mut pred = Pred { y: [0; 256], c: [[0; 256]; 2] };
		{
			let [pb, pr] = &mut pred.c;
			let mut dst = [
				Dst { buf: &mut pred.y[..], at: 0, stride: 16 },
				Dst { buf: &mut pb[..], at: 0, stride: dims[1].0 },
				Dst { buf: &mut pr[..], at: 0, stride: dims[2].0 },
			];
			predict_mb(ctx, Some(&*cur), m, x, y, &mut dst);
		}
		for (c, &(w, h)) in dims.iter().enumerate() {
			let src: &[u8] = if c == 0 { &pred.y } else { &pred.c[c - 1] };
			for r in 0..h {
				let at = ctx.row_addr(cur, c, y * h + r) + x * w;
				cur.planes[c][at..at + w].copy_from_slice(&src[r * w..r * w + w]);
			}
		}
	} else {
		// Predict straight into the frame.
		let at: [usize; 3] =
			std::array::from_fn(|c| ctx.row_addr(cur, c, y * dims[c].1) + x * dims[c].0);
		let stride: [usize; 3] = std::array::from_fn(|c| ctx.row_stride(cur, c));
		let [p0, p1, p2] = &mut cur.planes;
		let mut dst = [
			Dst { buf: &mut p0[..], at: at[0], stride: stride[0] },
			Dst { buf: &mut p1[..], at: at[1], stride: stride[1] },
			Dst { buf: &mut p2[..], at: at[2], stride: stride[2] },
		];
		predict_mb(ctx, None, m, x, y, &mut dst);
	}

	if let Some((cbp, field_dct, blocks)) = residual {
		let nblocks = ctx.seq.chroma_format.blocks();
		for (n, block) in blocks.iter_mut().enumerate().take(nblocks) {
			if cbp & (1 << (nblocks - 1 - n)) != 0 {
				let (c, at, stride) = block_addr(ctx, cur, x, y, n, field_dct);
				idct::add(block, &mut cur.planes[c], at, stride);
				*block = [0; 64];
			}
		}
	}
}

/// Where one plane of a macroblock's prediction goes: its top-left sample
/// at `buf[at]`, rows `stride` apart.
struct Dst<'a> {
	buf: &'a mut [u8],
	at: usize,
	stride: usize,
}

/// `true` when some prediction of `m` reads the frame being decoded: a
/// missing reference, or a P picture's second field taking the opposite
/// parity from its first field.
fn needs_own_frame(ctx: &PicCtx, m: &Motion) -> bool {
	let parity = ctx.parity();
	(0..2).filter(|&s| m.dir & (1 << s) != 0).any(|s| {
		let anchor = if s == 0 { ctx.fwd } else { ctx.bwd };
		if anchor.is_none() {
			return true;
		}
		if !ctx.second_field || ctx.pic.kind == PictureType::B || !ctx.is_field() {
			return false;
		}
		match m.kind {
			MvKind::Field => m.field_select[s][0] != parity,
			MvKind::Sixteen8 => m.field_select[s].iter().any(|&f| f != parity),
			MvKind::DualPrime => true,
			MvKind::Frame => false,
		}
	})
}

/// Rows of the 16-row macroblock one prediction fills: `rows` rows from
/// `row0`, every `step`-th.
#[derive(Clone, Copy)]
struct Part {
	row0: usize,
	step: usize,
	rows: usize,
}

const WHOLE: Part = Part { row0: 0, step: 1, rows: 16 };

/// Predicts the macroblock at (`x`, `y`) into `dst` (§7.6.4–7.6.7).
/// `cur` is the frame being decoded when it is also a source (see
/// [`needs_own_frame`]).
fn predict_mb(
	ctx: &PicCtx,
	cur: Option<&Frame>,
	m: &Motion,
	x: usize,
	y: usize,
	dst: &mut [Dst; 3],
) {
	let frame_pic = !ctx.is_field();
	let parity = ctx.parity();
	let mut avg = false;
	for s in 0..2 {
		if m.dir & (1 << s) == 0 {
			continue;
		}
		let anchor = if s == 0 { ctx.fwd } else { ctx.bwd };
		// Without the reference (a stream that starts on a field pair, say),
		// predict from what there is of the current frame, as FFmpeg does.
		let Some(r) = anchor.or(cur) else { continue };
		// Field pictures: a P picture's second field takes the opposite
		// parity from the first field of its own frame.
		let own_frame =
			|sel: usize| ctx.second_field && ctx.pic.kind != PictureType::B && sel != parity;
		let mv = &m.mv[s];
		match (m.kind, frame_pic) {
			(MvKind::Frame, _) => mc_part(ctx, r, None, mv[0], x, y as i32 * 16, WHOLE, avg, dst),
			(MvKind::Field, true) => {
				for (f, &v) in mv.iter().enumerate().take(2) {
					let part = Part { row0: f, step: 2, rows: 8 };
					mc_part(ctx, r, Some(m.field_select[s][f]), v, x, y as i32 * 8, part, avg, dst);
				}
			}
			(MvKind::Field, false) => {
				let sel = m.field_select[s][0];
				let from = if own_frame(sel) { cur.unwrap_or(r) } else { r };
				mc_part(ctx, from, Some(sel), mv[0], x, y as i32 * 16, WHOLE, avg, dst);
			}
			(MvKind::Sixteen8, _) => {
				for (i, &v) in mv.iter().enumerate().take(2) {
					let sel = m.field_select[s][i];
					let part = Part { row0: 8 * i, step: 1, rows: 8 };
					let from = if own_frame(sel) { cur.unwrap_or(r) } else { r };
					mc_part(ctx, from, Some(sel), v, x, y as i32 * 16 + 8 * i as i32, part, avg, dst);
				}
			}
			(MvKind::DualPrime, true) => {
				for i in 0..2 {
					for j in 0..2 {
						let part = Part { row0: j, step: 2, rows: 8 };
						mc_part(ctx, r, Some(j ^ i), mv[2 * i + j], x, y as i32 * 8, part, i == 1, dst);
					}
				}
			}
			(MvKind::DualPrime, false) => {
				mc_part(ctx, r, Some(parity), mv[0], x, y as i32 * 16, WHOLE, false, dst);
				let other = if ctx.second_field { cur.unwrap_or(r) } else { r };
				mc_part(ctx, other, Some(1 - parity), mv[2], x, y as i32 * 16, WHOLE, true, dst);
			}
		}
		avg = true;
	}
}

/// One motion-compensated prediction of luma and both chroma planes.
#[allow(clippy::too_many_arguments)]
fn mc_part(
	ctx: &PicCtx,
	src: &Frame,
	field: Option<usize>,
	mv: [i32; 2],
	x: usize,
	luma_y: i32,
	part: Part,
	avg: bool,
	dst: &mut [Dst; 3],
) {
	let view = |c: usize| {
		let p = src.plane(c);
		match field {
			Some(parity) => p.field(parity),
			None => p,
		}
	};
	let [mx, my] = mv;
	mc::predict(
		&view(0),
		x as i32 * 16 + (mx >> 1),
		luma_y + (my >> 1),
		mx & 1 != 0,
		my & 1 != 0,
		Target {
			dst: dst[0].buf,
			at: dst[0].at + part.row0 * dst[0].stride,
			stride: part.step * dst[0].stride,
			w: 16,
			h: part.rows,
			avg,
		},
	);

	let cf = ctx.seq.chroma_format;
	let (sx, sy) = cf.shift();
	let cw = 16 >> sx;
	let (cx, cy, hx, hy) = match cf {
		ChromaFormat::Yuv420 => {
			let (cmx, cmy) = (mx / 2, my / 2);
			(x as i32 * 8 + (cmx >> 1), luma_y / 2 + (cmy >> 1), cmx & 1 != 0, cmy & 1 != 0)
		}
		ChromaFormat::Yuv422 => {
			let cmx = mx / 2;
			(x as i32 * 8 + (cmx >> 1), luma_y + (my >> 1), cmx & 1 != 0, my & 1 != 0)
		}
		ChromaFormat::Yuv444 => {
			(x as i32 * 16 + (mx >> 1), luma_y + (my >> 1), mx & 1 != 0, my & 1 != 0)
		}
	};
	let row0 = if part.step == 2 { part.row0 } else { part.row0 >> sy };
	for (c, d) in dst.iter_mut().enumerate().skip(1) {
		mc::predict(
			&view(c),
			cx,
			cy,
			hx,
			hy,
			Target {
				dst: d.buf,
				at: d.at + row0 * d.stride,
				stride: part.step * d.stride,
				w: cw,
				h: part.rows >> sy,
				avg,
			},
		);
	}
}

/// Fills macroblocks a damaged slice left undecoded with the co-located
/// samples of `from` (or mid-grey without a reference).
/// Copies the macroblocks marked in `done` from `src`, a frame of the same
/// geometry, into `dst` (merging the work of slice threads). Each run of
/// consecutive marked macroblocks in a row is copied as one span per
/// sample row.
pub fn copy_macroblocks(ctx: &PicCtx, dst: &mut Frame, src: &Frame, done: &[bool]) {
	let (sx, sy) = ctx.seq.chroma_format.shift();
	for (y, row) in done.chunks(ctx.mb_width).enumerate() {
		let mut x = 0;
		while x < row.len() {
			if !row[x] {
				x += 1;
				continue;
			}
			let x0 = x;
			while x < row.len() && row[x] {
				x += 1;
			}
			for c in 0..3 {
				let (w, h) = if c == 0 { (16, 16) } else { (16 >> sx, 16 >> sy) };
				let len = (x - x0) * w;
				for r in 0..h {
					let at = ctx.row_addr(dst, c, y * h + r) + x0 * w;
					dst.planes[c][at..at + len].copy_from_slice(&src.planes[c][at..at + len]);
				}
			}
		}
	}
}

pub fn conceal(ctx: &PicCtx, cur: &mut Frame, done: &[bool], from: Option<&Frame>) -> usize {
	let (sx, sy) = ctx.seq.chroma_format.shift();
	let mut count = 0;
	for (i, _) in done.iter().enumerate().filter(|(_, d)| !**d) {
		count += 1;
		let (x, y) = (i % ctx.mb_width, i / ctx.mb_width);
		for c in 0..3 {
			let (w, h) = if c == 0 { (16, 16) } else { (16 >> sx, 16 >> sy) };
			for r in 0..h {
				let at = ctx.row_addr(cur, c, y * h + r) + x * w;
				match from {
					Some(f) if f.planes[c].len() == cur.planes[c].len() => {
						let (src, dst) = (&f.planes[c][at..at + w], &mut cur.planes[c][at..at + w]);
						dst.copy_from_slice(src);
					}
					_ => cur.planes[c][at..at + w].fill(128),
				}
			}
		}
	}
	count
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn vlc_tables_build() {
		let t = tables();
		// `1` is increment 1, `0000 0001 000` the escape.
		let mut bs = BitReader::new(&[0b1000_0000]);
		assert_eq!(t.mb_incr.decode(&mut bs), Some(0));
		let mut bs = BitReader::new(&[0b0000_0001, 0b0000_0000]);
		assert_eq!(t.mb_incr.decode(&mut bs), Some(INCR_ESCAPE));
		// cbp 60 is `111`.
		let mut bs = BitReader::new(&[0b1110_0000]);
		assert_eq!(t.cbp.decode(&mut bs), Some(60));
	}

	#[test]
	fn motion_vectors_wrap_into_range() {
		let t = tables();
		// motion_code +1 (`01`, sign 0) with f_code 1 from predictor 15
		// wraps to -16.
		let mut bs = BitReader::new(&[0b0100_0000]);
		assert_eq!(motion(t, &mut bs, 1, 15), -16);
		// motion_code -2 (`001`, sign 1) with f_code 2: residual bit 1
		// gives -((2 - 1) << 1 | 1) - 1 = -4.
		let mut bs = BitReader::new(&[0b0011_1000]);
		assert_eq!(motion(t, &mut bs, 2, 0), -4);
	}

	#[test]
	fn dc_differentials_are_signed_by_their_top_bit() {
		let t = tables();
		// Luma size 2 (`01`), value `01` → -2; size 2, `10` → 2.
		let mut bs = BitReader::new(&[0b0101_0110]);
		assert_eq!(dc_diff(t, &mut bs, false), Ok(-2));
		assert_eq!(dc_diff(t, &mut bs, false), Ok(2));
	}
}
