//! Global motion compensation (GMC) of MPEG-4 Advanced Simple Profile
//! S-VOPs, as Xvid and DivX write them: the sprite trajectory in the VOP
//! header, the warp it defines (FFmpeg `mpeg4_decode_sprite_trajectory`),
//! the per-macroblock average vector (`get_amv`) and the prediction
//! itself (`gmc1_motion` for pure translation, `gmc_motion` with
//! `ff_gmc_c` otherwise). Arithmetic follows FFmpeg's, including where it
//! wraps.

use std::sync::OnceLock;

use super::mc::{self, Dst, FETCH, Op, Plane};
use super::picture::{Frame, VopParams};
use super::tables::SPRITE_TRAJECTORY_LENS;
use crate::codecs::bitstream::{BitReader, Code, Vlc};

/// The warp of one S-VOP.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sprite {
	/// Points coded in the trajectory (`num_sprite_warping_points`).
	pub warping_points: u32,
	pub accuracy: u32,
	/// Points the warp really needs (1: a translation).
	pub real_points: u32,
	pub offset: [[i32; 2]; 2],
	pub delta: [[i32; 2]; 2],
	pub shift: [u32; 2],
	/// DivX 5.00 build 413 coded trajectories differently.
	pub divx500_413: bool,
}

fn trajectory_vlc() -> &'static Vlc {
	static VLC: OnceLock<Vlc> = OnceLock::new();
	VLC.get_or_init(|| {
		// Canonical codes assigned in table order (FFmpeg
		// `VLC_INIT_STATIC_TABLE_FROM_LENGTHS`).
		let mut codes = Vec::new();
		let mut next: u32 = 0;
		let mut prev_len = 0u8;
		for (i, &len) in SPRITE_TRAJECTORY_LENS.iter().enumerate() {
			if prev_len != 0 {
				next = (next + 1) << (len - prev_len);
			}
			codes.push(Code { code: next, len, symbol: i as u32 });
			prev_len = len;
		}
		Vlc::new(&codes, 9).unwrap_or_else(Vlc::empty)
	})
}

fn read_xbits(gb: &mut BitReader, n: u32) -> i32 {
	let v = gb.bits(n);
	if v >> (n - 1) != 0 { v as i32 } else { v as i32 - ((1 << n) - 1) }
}

fn read_point(gb: &mut BitReader, divx500_413: bool) -> Option<(i32, i32)> {
	let vlc = trajectory_vlc();
	let len = vlc.decode(gb)?;
	let x = if len > 0 { read_xbits(gb, len) } else { 0 };
	if !divx500_413 {
		gb.skip(1); // marker
	}
	let len = vlc.decode(gb)?;
	let y = if len > 0 { read_xbits(gb, len) } else { 0 };
	gb.skip(1); // marker
	Some((x, y))
}

/// Skips a trajectory (the copy in a video packet header).
pub fn skip_trajectory(gb: &mut BitReader, points: u32) {
	for _ in 0..points {
		if read_point(gb, false).is_none() {
			return;
		}
	}
}

fn rounded_div(a: i64, b: i64) -> i64 {
	if a >= 0 { (a + (b >> 1)) / b } else { (a - (b >> 1)) / b }
}

/// Parses the sprite trajectory and derives the warp. `None` if the
/// trajectory is damaged or the warp overflows (FFmpeg then predicts
/// from a zero warp; so do we).
pub fn parse(
	gb: &mut BitReader,
	points: u32,
	accuracy: u32,
	width: i32,
	height: i32,
	divx500_413: bool,
) -> Option<Sprite> {
	let a: i64 = 2 << accuracy;
	let rho = 3 - accuracy as i64;
	let r: i64 = 16 / a;
	let (w, h) = (i64::from(width), i64::from(height));
	if w <= 0 || h <= 0 {
		return None;
	}
	let mut d = [[0i64; 2]; 4];
	for p in d.iter_mut().take(points.min(4) as usize) {
		let (x, y) = read_point(gb, divx500_413)?;
		*p = [i64::from(x), i64::from(y)];
	}
	let vop_ref = [[0, 0], [w, 0], [0, h], [w, h]];
	let mut alpha = 1;
	while (1i64 << alpha) < w {
		alpha += 1;
	}
	let mut beta = 0;
	while (1i64 << beta) < h {
		beta += 1;
	}
	let (w2, h2) = (1i64 << alpha, 1i64 << beta);
	let mut sref = [[0i64; 2]; 3];
	if divx500_413 {
		for c in 0..2 {
			sref[0][c] = a * vop_ref[0][c] + d[0][c];
			sref[1][c] = a * vop_ref[1][c] + d[0][c] + d[1][c];
			sref[2][c] = a * vop_ref[2][c] + d[0][c] + d[2][c];
		}
	} else {
		for c in 0..2 {
			sref[0][c] = (a >> 1) * (2 * vop_ref[0][c] + d[0][c]);
			sref[1][c] = (a >> 1) * (2 * vop_ref[1][c] + d[0][c] + d[1][c]);
			sref[2][c] = (a >> 1) * (2 * vop_ref[2][c] + d[0][c] + d[2][c]);
		}
	}
	// FFmpeg keeps sprite_ref in int.
	for s in sref.iter_mut() {
		for v in s.iter_mut() {
			*v = i64::from(*v as i32);
		}
	}
	let vr = [
		[
			16 * (vop_ref[0][0] + w2)
				+ rounded_div(
					(w - w2) * (r * sref[0][0] - 16 * vop_ref[0][0])
						+ w2 * (r * sref[1][0] - 16 * vop_ref[1][0]),
					w,
				),
			16 * vop_ref[0][1]
				+ rounded_div(
					(w - w2) * (r * sref[0][1] - 16 * vop_ref[0][1])
						+ w2 * (r * sref[1][1] - 16 * vop_ref[1][1]),
					w,
				),
		],
		[
			16 * vop_ref[0][0]
				+ rounded_div(
					(h - h2) * (r * sref[0][0] - 16 * vop_ref[0][0])
						+ h2 * (r * sref[2][0] - 16 * vop_ref[2][0]),
					h,
				),
			16 * (vop_ref[0][1] + h2)
				+ rounded_div(
					(h - h2) * (r * sref[0][1] - 16 * vop_ref[0][1])
						+ h2 * (r * sref[2][1] - 16 * vop_ref[2][1]),
					h,
				),
		],
	];
	// virtual_ref is int in FFmpeg.
	let vr = vr.map(|row| row.map(|v| i64::from(v as i32)));
	let (mut off, mut del, mut shift): ([[i64; 2]; 2], [[i64; 2]; 2], [i64; 2]);
	match points {
		0 => {
			off = [[0; 2]; 2];
			del = [[a, 0], [0, a]];
			shift = [0, 0];
		}
		1 => {
			off = [
				[sref[0][0] - a * vop_ref[0][0], sref[0][1] - a * vop_ref[0][1]],
				[
					((sref[0][0] >> 1) | (sref[0][0] & 1)) - a * (vop_ref[0][0] / 2),
					((sref[0][1] >> 1) | (sref[0][1] & 1)) - a * (vop_ref[0][1] / 2),
				],
			];
			del = [[a, 0], [0, a]];
			shift = [0, 0];
		}
		2 => {
			let ar = alpha + rho;
			off = [
				[
					sref[0][0] * (1 << ar)
						+ (-r * sref[0][0] + vr[0][0]) * (-vop_ref[0][0])
						+ (r * sref[0][1] - vr[0][1]) * (-vop_ref[0][1])
						+ (1 << (ar - 1)),
					sref[0][1] * (1 << ar)
						+ (-r * sref[0][1] + vr[0][1]) * (-vop_ref[0][0])
						+ (-r * sref[0][0] + vr[0][0]) * (-vop_ref[0][1])
						+ (1 << (ar - 1)),
				],
				[
					(-r * sref[0][0] + vr[0][0]) * (-2 * vop_ref[0][0] + 1)
						+ (r * sref[0][1] - vr[0][1]) * (-2 * vop_ref[0][1] + 1)
						+ 2 * w2 * r * sref[0][0]
						- 16 * w2
						+ (1 << (ar + 1)),
					(-r * sref[0][1] + vr[0][1]) * (-2 * vop_ref[0][0] + 1)
						+ (-r * sref[0][0] + vr[0][0]) * (-2 * vop_ref[0][1] + 1)
						+ 2 * w2 * r * sref[0][1]
						- 16 * w2
						+ (1 << (ar + 1)),
				],
			];
			// FFmpeg computes these in int.
			let i = |v: i64| i64::from(v as i32);
			del = [
				[i(-r * sref[0][0] + vr[0][0]), i(r * sref[0][1] - vr[0][1])],
				[i(-r * sref[0][1] + vr[0][1]), i(-r * sref[0][0] + vr[0][0])],
			];
			shift = [ar, ar + 2];
		}
		_ => {
			let min_ab = alpha.min(beta);
			let (w3, h3) = (w2 >> min_ab, h2 >> min_ab);
			let s0 = alpha + beta + rho - min_ab;
			off = [
				[
					sref[0][0] * (1 << s0)
						+ (-r * sref[0][0] + vr[0][0]) * h3 * (-vop_ref[0][0])
						+ (-r * sref[0][0] + vr[1][0]) * w3 * (-vop_ref[0][1])
						+ (1 << (s0 - 1)),
					sref[0][1] * (1 << s0)
						+ (-r * sref[0][1] + vr[0][1]) * h3 * (-vop_ref[0][0])
						+ (-r * sref[0][1] + vr[1][1]) * w3 * (-vop_ref[0][1])
						+ (1 << (s0 - 1)),
				],
				[
					(-r * sref[0][0] + vr[0][0]) * h3 * (-2 * vop_ref[0][0] + 1)
						+ (-r * sref[0][0] + vr[1][0]) * w3 * (-2 * vop_ref[0][1] + 1)
						+ 2 * w2 * h3 * r * sref[0][0]
						- 16 * w2 * h3
						+ (1 << (s0 + 1)),
					(-r * sref[0][1] + vr[0][1]) * h3 * (-2 * vop_ref[0][0] + 1)
						+ (-r * sref[0][1] + vr[1][1]) * w3 * (-2 * vop_ref[0][1] + 1)
						+ 2 * w2 * h3 * r * sref[0][1]
						- 16 * w2 * h3
						+ (1 << (s0 + 1)),
				],
			];
			del = [
				[(-r * sref[0][0] + vr[0][0]) * h3, (-r * sref[0][0] + vr[1][0]) * w3],
				[(-r * sref[0][1] + vr[0][1]) * h3, (-r * sref[0][1] + vr[1][1]) * w3],
			];
			shift = [s0, s0 + 2];
		}
	}
	let mut sprite = Sprite { warping_points: points, accuracy, divx500_413, ..Sprite::default() };
	if del[0][0] == a << shift[0] && del[0][1] == 0 && del[1][0] == 0 && del[1][1] == a << shift[0] {
		off[0][0] >>= shift[0];
		off[0][1] >>= shift[0];
		off[1][0] >>= shift[1];
		off[1][1] >>= shift[1];
		del = [[a, 0], [0, a]];
		shift = [0, 0];
		sprite.real_points = 1;
	} else {
		let shift_y = 16 - shift[0];
		let shift_c = 16 - shift[1];
		let max = i64::from(i32::MAX);
		for i in 0..2 {
			if shift_c < 0
				|| shift_y < 0
				|| off[0][i].abs() >= max >> shift_y
				|| off[1][i].abs() >= max >> shift_c
				|| del[0][i].abs() >= max >> shift_y
				|| del[1][i].abs() >= max >> shift_y
			{
				return None;
			}
		}
		for i in 0..2 {
			off[0][i] *= 1 << shift_y;
			off[1][i] *= 1 << shift_c;
			del[0][i] *= 1 << shift_y;
			del[1][i] *= 1 << shift_y;
		}
		shift = [16, 16];
		for i in 0..2 {
			let sd = [del[i][0] - a * (1 << 16), del[i][1] - a * (1 << 16)];
			let checks = [
				off[0][i] + del[i][0] * (w + 16),
				off[0][i] + del[i][1] * (h + 16),
				off[0][i] + del[i][0] * (w + 16) + del[i][1] * (h + 16),
				del[i][0] * (w + 16),
				del[i][1] * (h + 16),
				sd[0],
				sd[1],
				off[0][i] + sd[0] * (w + 16),
				off[0][i] + sd[1] * (h + 16),
				off[0][i] + sd[0] * (w + 16) + sd[1] * (h + 16),
			];
			if checks.iter().any(|v| v.abs() >= max) {
				return None;
			}
		}
		sprite.real_points = points;
	}
	sprite.offset = off.map(|r| r.map(|v| v as i32));
	sprite.delta = del.map(|r| r.map(|v| v as i32));
	sprite.shift = shift.map(|v| v as u32);
	Some(sprite)
}

fn rshift(a: i32, b: u32) -> i32 {
	let half = (1i32 << b) >> 1;
	if a > 0 { a.wrapping_add(half) >> b } else { a.wrapping_add(half).wrapping_sub(1) >> b }
}

/// FFmpeg `get_amv`: the average vector of macroblock (`mb_x`, `mb_y`),
/// component `n` (0: x, 1: y), in the picture's vector units.
pub fn average_mv(s: &Sprite, p: &VopParams, mb_x: usize, mb_y: usize, n: usize) -> i32 {
	let len = 1i32 << (p.f_code + 4);
	let a = s.accuracy;
	let qs = u32::from(p.quarter_sample);
	let sum = if s.real_points == 1 {
		if s.divx500_413 && a >= qs {
			s.offset[0][n] / (1 << (a - qs))
		} else {
			rshift(s.offset[0][n].wrapping_mul(1 << qs), a)
		}
	} else {
		let mut dx = s.delta[n][0];
		let mut dy = s.delta[n][1];
		let shift = s.shift[0];
		if n != 0 {
			dy = dy.wrapping_sub(1 << (shift + a + 1));
		} else {
			dx = dx.wrapping_sub(1 << (shift + a + 1));
		}
		let mb_v = (s.offset[0][n] as u32)
			.wrapping_add((dx as u32).wrapping_mul(mb_x as u32 * 16))
			.wrapping_add((dy as u32).wrapping_mul(mb_y as u32 * 16)) as i32;
		let mut sum: i32 = 0;
		for y in 0..16u32 {
			let mut v = (mb_v as u32).wrapping_add((dy as u32).wrapping_mul(y)) as i32;
			for _ in 0..16 {
				sum = sum.wrapping_add(v >> shift);
				v = v.wrapping_add(dx);
			}
		}
		rshift(sum, a + 8 - qs)
	};
	sum.clamp(-len, len - 1)
}

/// FFmpeg `gmc1_c`: bilinear interpolation in 1/16 sample steps.
fn gmc1(
	dst: &mut Dst,
	src: &[u8; FETCH * FETCH],
	w: usize,
	h: usize,
	x16: i32,
	y16: i32,
	rounder: i32,
) {
	let a = (16 - x16) * (16 - y16);
	let b = x16 * (16 - y16);
	let c = (16 - x16) * y16;
	let d = x16 * y16;
	for y in 0..h {
		for x in 0..w {
			let s = |dx: usize, dy: usize| i32::from(src[(y + dy) * FETCH + x + dx]);
			let v = (a * s(0, 0) + b * s(1, 0) + c * s(0, 1) + d * s(1, 1) + rounder) >> 8;
			if let Some(o) = dst.data.get_mut(dst.at + y * dst.stride + x) {
				*o = v as u8;
			}
		}
	}
}

/// FFmpeg `ff_gmc_c`: an 8-wide column of `h` rows warped from `src`.
#[allow(clippy::too_many_arguments)]
fn gmc_block(
	dst: &mut [u8],
	at: usize,
	stride: usize,
	src: &Plane,
	h: usize,
	mut ox: i32,
	mut oy: i32,
	delta: [[i32; 2]; 2],
	shift: u32,
	r: i32,
	width: i32,
	height: i32,
) {
	let s = 1i32 << shift;
	let (width, height) = (width - 1, height - 1);
	let px = |x: i32, y: i32| -> i32 {
		i32::from(src.data.get(y as usize * src.stride + x as usize).copied().unwrap_or(0))
	};
	for y in 0..h {
		let mut vx = ox;
		let mut vy = oy;
		for x in 0..8 {
			let mut sx = vx >> 16;
			let mut sy = vy >> 16;
			let fx = sx & (s - 1);
			let fy = sy & (s - 1);
			sx >>= shift;
			sy >>= shift;
			let v = if (sx as u32) < width as u32 {
				if (sy as u32) < height as u32 {
					((px(sx, sy) * (s - fx) + px(sx + 1, sy) * fx) * (s - fy)
						+ (px(sx, sy + 1) * (s - fx) + px(sx + 1, sy + 1) * fx) * fy
						+ r) >> (shift * 2)
				} else {
					let cy = sy.clamp(0, height);
					((px(sx, cy) * (s - fx) + px(sx + 1, cy) * fx) * s + r) >> (shift * 2)
				}
			} else if (sy as u32) < height as u32 {
				let cx = sx.clamp(0, width);
				((px(cx, sy) * (s - fy) + px(cx, sy + 1) * fy) * s + r) >> (shift * 2)
			} else {
				px(sx.clamp(0, width), sy.clamp(0, height))
			};
			if let Some(o) = dst.get_mut(at + y * stride + x) {
				*o = v as u8;
			}
			vx = vx.wrapping_add(delta[0][0]);
			vy = vy.wrapping_add(delta[1][0]);
		}
		ox = ox.wrapping_add(delta[0][1]);
		oy = oy.wrapping_add(delta[1][1]);
	}
}

/// Global motion prediction of macroblock (`mb_x`, `mb_y`) of `cur` from
/// `refp` (FFmpeg `ff_mpeg4_mcsel_motion`).
pub fn motion(
	s: &Sprite,
	p: &VopParams,
	mb_x: usize,
	mb_y: usize,
	refp: &Frame,
	cur: &mut Frame,
	no_rounding: bool,
) {
	let (ls, cs) = (cur.stride[0], cur.stride[1]);
	let nr = i32::from(no_rounding);
	let a = s.accuracy;
	let (mx, my) = (mb_x as i32, mb_y as i32);
	if s.real_points == 1 {
		let mut buf = [0u8; FETCH * FETCH];
		let luma =
			Plane { data: &refp.planes[0], stride: refp.stride[0], edge_w: p.edge_w, edge_h: p.edge_h };
		let mut mvx = s.offset[0][0];
		let mut mvy = s.offset[0][1];
		let mut src_x = mx * 16 + (mvx >> (a + 1));
		let mut src_y = my * 16 + (mvy >> (a + 1));
		mvx = mvx.wrapping_mul(1 << (3 - a));
		mvy = mvy.wrapping_mul(1 << (3 - a));
		src_x = src_x.clamp(-16, p.width);
		if src_x == p.width {
			mvx = 0;
		}
		src_y = src_y.clamp(-16, p.height);
		if src_y == p.height {
			mvy = 0;
		}
		luma.fetch(src_x, src_y, 1, 17, 17, &mut buf);
		let at = mb_y * 16 * ls + mb_x * 16;
		let mut dst = Dst { data: &mut cur.planes[0], at, stride: ls };
		if (mvx | mvy) & 7 != 0 {
			gmc1(&mut dst, &buf, 16, 16, mvx & 15, mvy & 15, 128 - nr);
		} else {
			let dxy = (((mvx >> 3) & 1) | ((mvy >> 2) & 2)) as u32;
			let op = if no_rounding { Op::PutNoRnd } else { Op::Put };
			mc::hpel(&mut dst, &buf, 16, 16, dxy, op);
		}
		let mut mvx = s.offset[1][0];
		let mut mvy = s.offset[1][1];
		let mut src_x = mx * 8 + (mvx >> (a + 1));
		let mut src_y = my * 8 + (mvy >> (a + 1));
		mvx = mvx.wrapping_mul(1 << (3 - a));
		mvy = mvy.wrapping_mul(1 << (3 - a));
		src_x = src_x.clamp(-8, p.width >> 1);
		if src_x == p.width >> 1 {
			mvx = 0;
		}
		src_y = src_y.clamp(-8, p.height >> 1);
		if src_y == p.height >> 1 {
			mvy = 0;
		}
		let at = mb_y * 8 * cs + mb_x * 8;
		for c in 1..3 {
			let plane = Plane {
				data: &refp.planes[c],
				stride: refp.stride[c],
				edge_w: p.edge_w >> 1,
				edge_h: p.edge_h >> 1,
			};
			plane.fetch(src_x, src_y, 1, 9, 9, &mut buf);
			gmc1(
				&mut Dst { data: &mut cur.planes[c], at, stride: cs },
				&buf,
				8,
				8,
				mvx & 15,
				mvy & 15,
				128 - nr,
			);
		}
		return;
	}
	let d = s.delta;
	let r = (1 << (2 * a + 1)) - nr;
	let ox = s.offset[0][0]
		.wrapping_add(d[0][0].wrapping_mul(mx * 16))
		.wrapping_add(d[0][1].wrapping_mul(my * 16));
	let oy = s.offset[0][1]
		.wrapping_add(d[1][0].wrapping_mul(mx * 16))
		.wrapping_add(d[1][1].wrapping_mul(my * 16));
	let luma =
		Plane { data: &refp.planes[0], stride: refp.stride[0], edge_w: p.edge_w, edge_h: p.edge_h };
	let at = mb_y * 16 * ls + mb_x * 16;
	gmc_block(&mut cur.planes[0], at, ls, &luma, 16, ox, oy, d, a + 1, r, p.edge_w, p.edge_h);
	gmc_block(
		&mut cur.planes[0],
		at + 8,
		ls,
		&luma,
		16,
		ox.wrapping_add(d[0][0].wrapping_mul(8)),
		oy.wrapping_add(d[1][0].wrapping_mul(8)),
		d,
		a + 1,
		r,
		p.edge_w,
		p.edge_h,
	);
	let ox = s.offset[1][0]
		.wrapping_add(d[0][0].wrapping_mul(mx * 8))
		.wrapping_add(d[0][1].wrapping_mul(my * 8));
	let oy = s.offset[1][1]
		.wrapping_add(d[1][0].wrapping_mul(mx * 8))
		.wrapping_add(d[1][1].wrapping_mul(my * 8));
	let at = mb_y * 8 * cs + mb_x * 8;
	let (cw, ch) = ((p.edge_w + 1) >> 1, (p.edge_h + 1) >> 1);
	for c in 1..3 {
		let plane = Plane { data: &refp.planes[c], stride: refp.stride[c], edge_w: cw, edge_h: ch };
		gmc_block(&mut cur.planes[c], at, cs, &plane, 8, ox, oy, d, a + 1, r, cw, ch);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn trajectory_codes_are_canonical() {
		// 00 -> 0, 010 -> 1, 110 -> 5, 1110 -> 6.
		for (bits, sym) in [(0b0000_0000u8, 0u32), (0b0100_0000, 1), (0b1100_0000, 5), (0b1110_0000, 6)]
		{
			let data = [bits, 0, 0, 0];
			let mut gb = BitReader::new(&data);
			assert_eq!(trajectory_vlc().decode(&mut gb), Some(sym));
		}
	}

	#[test]
	fn rshift_rounds_like_ffmpeg() {
		assert_eq!(rshift(5, 1), 3);
		assert_eq!(rshift(-5, 1), -3);
		assert_eq!(rshift(4, 2), 1);
	}
}
