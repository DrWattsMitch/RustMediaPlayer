//! Coding tree units: mode decision and the coding of each coding unit
//! of one slice.
//!
//! Each CTU goes through two passes:
//!
//! 1. **Analysis** picks the coding quadtree (32x32 down to 8x8) and, per
//!    coding unit, intra or inter and a motion vector. It compares SATD
//!    plus λ·bits estimates, with intra predicted from source samples
//!    (the reconstruction of the CTU doesn't exist yet), like x265's
//!    fast analysis modes.
//! 2. **Coding** walks the chosen tree in z-order with the real
//!    reconstruction: it picks the intra mode from reconstructed
//!    neighbours, chooses between merge / skip and an explicit motion
//!    vector with the actual candidate lists, transforms and quantises,
//!    writes the syntax and reconstructs exactly as a decoder does.
//!
//! Neighbour availability is tracked per 4x4 block of the slice (coded
//! already, inside the picture); since every slice starts from an empty
//! map, nothing is predicted across slices, which lets the slices of a
//! picture be coded on different threads.
//!
//! x265 / HM counterparts: `analysis.cpp` (`compressInterCU_rd0_4`,
//! `checkIntraInInter`), `search.cpp` (`motionEstimate`, `predInterSearch`),
//! `motion.cpp` (hexagon search, sub-pel refinement), HM `TEncCu.cpp`.

use super::pred::{self, IntraScratch, Plane8, SearchPlanes};
use super::syntax::{self, Bins, States, Writer};
use crate::codecs::hevc::tables::NUM_CTX;

/// log2 of the CTB size.
pub const LOG2_CTB: u32 = 5;
/// CTB size in luma samples.
pub const CTB: usize = 1 << LOG2_CTB;
/// log2 of the smallest coding block.
pub const LOG2_MIN_CB: u32 = 3;
/// Largest motion vector component searched, in full samples.
const SEARCH_RANGE: i32 = 64;
/// Intra modes tried first (planar, DC and every fourth angle); the best
/// is then refined by ±1 and ±2.
const COARSE_MODES: [u32; 11] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34];

/// A picture in 8-bit 4:2:0 at the coded size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
	pub y: Plane8,
	pub cb: Plane8,
	pub cr: Plane8,
}

impl Frame {
	pub fn new(width: usize, height: usize) -> Self {
		Self {
			y: Plane8::new(width, height),
			cb: Plane8::new(width / 2, height / 2),
			cr: Plane8::new(width / 2, height / 2),
		}
	}

	/// Copies luma rows `rows` (and the chroma rows under them) from
	/// `from`.
	pub fn copy_rows(&mut self, from: &Frame, rows: std::ops::Range<usize>) {
		let w = self.y.width;
		self.y.data[rows.start * w..rows.end * w]
			.copy_from_slice(&from.y.data[rows.start * w..rows.end * w]);
		let (cw, c0, c1) = (w / 2, rows.start / 2, rows.end / 2);
		self.cb.data[c0 * cw..c1 * cw].copy_from_slice(&from.cb.data[c0 * cw..c1 * cw]);
		self.cr.data[c0 * cw..c1 * cw].copy_from_slice(&from.cr.data[c0 * cw..c1 * cw]);
	}
}

/// A reconstructed picture used for inter prediction.
#[derive(Debug, Clone)]
pub struct Reference {
	pub pic: Frame,
	pub search: SearchPlanes,
}

impl Reference {
	/// `workers`: threads that build the search planes.
	pub fn new(pic: Frame, workers: usize) -> Self {
		let search = SearchPlanes::new(&pic.y, workers);
		Self { pic, search }
	}
}

/// What one picture is coded with.
#[derive(Debug, Clone, Copy)]
pub struct PicParams<'a> {
	pub src: &'a Frame,
	/// The reference picture of a P picture (`None`: I picture).
	pub reference: Option<&'a Reference>,
	pub qp: i32,
}

/// Coding unit counts, in 8x8 units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CuStats {
	pub intra: u64,
	pub skip: u64,
	pub merge: u64,
	pub inter: u64,
}

impl CuStats {
	pub fn add(&mut self, o: &CuStats) {
		self.intra += o.intra;
		self.skip += o.skip;
		self.merge += o.merge;
		self.inter += o.inter;
	}
}

/// What the slice knows about each coded 4x4 block.
#[derive(Debug, Clone, Copy, Default)]
struct Info {
	coded: bool,
	intra: bool,
	skip: bool,
	/// Coding quadtree depth (for split_cu_flag contexts).
	depth: u8,
	/// Intra mode (DC for inter blocks, as the decoder records it).
	mode: u8,
	mv: [i16; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Choice {
	/// Intra with the mode analysis found best.
	Intra(u32),
	Inter([i16; 2]),
}

/// A leaf of the chosen coding quadtree.
#[derive(Debug, Clone, Copy)]
struct Decision {
	log2: u32,
	choice: Choice,
}

/// Codes CTU rows of one slice.
pub struct SliceCoder<'a> {
	p: PicParams<'a>,
	/// The reconstruction (only this slice's rows are written).
	pub rec: Frame,
	info: Vec<Info>,
	w4: usize,
	width: usize,
	height: usize,
	qp_c: i32,
	/// λ for SATD + λ·bits costs.
	lambda: f64,
	scratch: IntraScratch,
	/// Luma, Cb and Cr transform blocks (taken while a CU is coded).
	blocks: Option<Box<[Block; 3]>>,
	pub stats: CuStats,
}

impl<'a> SliceCoder<'a> {
	pub fn new(p: PicParams<'a>) -> Self {
		let (width, height) = (p.src.y.width, p.src.y.height);
		let w4 = width / 4;
		// HM's λ for P pictures (0.57 · 2^((QP-12)/3)) as a SATD weight.
		let lambda = (0.57 * 2f64.powf(f64::from(p.qp - 12) / 3.0)).sqrt();
		Self {
			p,
			rec: Frame::new(width, height),
			info: vec![Info::default(); w4 * (height / 4)],
			w4,
			width,
			height,
			qp_c: pred::chroma_qp_of(p.qp),
			lambda,
			scratch: IntraScratch::default(),
			blocks: Some(Box::new([Block::new(), Block::new(), Block::new()])),
			stats: CuStats::default(),
		}
	}

	/// Codes CTU rows `rows` as one slice into `w`.
	pub fn code_rows(&mut self, w: &mut Writer, rows: std::ops::Range<usize>) {
		let ctb_w = self.width.div_ceil(CTB);
		let total = rows.len() * ctb_w;
		let mut n = 0;
		for cy in rows {
			for cx in 0..ctb_w {
				let (x, y) = (cx * CTB, cy * CTB);
				let mut decisions = Vec::new();
				self.analyse(x, y, LOG2_CTB, None, None, &mut decisions);
				let mut it = decisions.into_iter().peekable();
				self.code_tree(w, x, y, LOG2_CTB, 0, &mut it);
				n += 1;
				if n < total {
					w.terminate(false); // end_of_slice_segment_flag
				}
			}
		}
	}

	// -----------------------------------------------------------------
	// Neighbourhood.
	// -----------------------------------------------------------------

	#[inline]
	fn info_at(&self, x: isize, y: isize) -> Option<&Info> {
		if x < 0 || y < 0 || x >= self.width as isize || y >= self.height as isize {
			return None;
		}
		let i = &self.info[(y as usize >> 2) * self.w4 + (x as usize >> 2)];
		i.coded.then_some(i)
	}

	/// Motion of an available inter neighbour.
	fn inter_mv(&self, x: isize, y: isize) -> Option<[i16; 2]> {
		self.info_at(x, y).filter(|i| !i.intra).map(|i| i.mv)
	}

	/// The merge candidate with MaxNumMergeCand 1 (8.5.3.2.2-3): the first
	/// of A1, B1, B0, A0, B2 that is inter, else zero motion.
	fn merge_candidate(&self, x: usize, y: usize, n: usize) -> [i16; 2] {
		let (x, y, n) = (x as isize, y as isize, n as isize);
		[(x - 1, y + n - 1), (x + n - 1, y - 1), (x + n, y - 1), (x - 1, y + n), (x - 1, y - 1)]
			.into_iter()
			.find_map(|(xn, yn)| self.inter_mv(xn, yn))
			.unwrap_or([0, 0])
	}

	/// The two AMVP candidates (8.5.3.2.6-7) with one reference picture
	/// and no temporal candidate.
	fn amvp(&self, x: usize, y: usize, n: usize) -> [[i16; 2]; 2] {
		let (x, y, n) = (x as isize, y as isize, n as isize);
		let a = [(x - 1, y + n), (x - 1, y + n - 1)];
		let is_scaled = a.iter().any(|&(xn, yn)| self.inter_mv(xn, yn).is_some());
		let mut mv_a = a.iter().find_map(|&(xn, yn)| self.inter_mv(xn, yn));
		let mv_b = [(x + n, y - 1), (x + n - 1, y - 1), (x - 1, y - 1)]
			.iter()
			.find_map(|&(xn, yn)| self.inter_mv(xn, yn));
		if !is_scaled && mv_a.is_none() {
			mv_a = mv_b;
		}
		let mut list = [[0i16; 2]; 2];
		let mut k = 0;
		if let Some(m) = mv_a {
			list[k] = m;
			k += 1;
		}
		if let Some(m) = mv_b {
			if mv_a != Some(m) {
				list[k] = m;
			}
		}
		list
	}

	/// The intra modes of the left and above neighbours for the MPM list
	/// (above only inside the current CTB row).
	fn mpm(&self, x: usize, y: usize) -> [u32; 3] {
		let mode = |i: Option<&Info>| i.filter(|i| i.intra).map_or(1, |i| u32::from(i.mode));
		let left = mode(self.info_at(x as isize - 1, y as isize));
		let up = if y.is_multiple_of(CTB) { 1 } else { mode(self.info_at(x as isize, y as isize - 1)) };
		syntax::mpm_candidates(left, up)
	}

	fn record(&mut self, x: usize, y: usize, n: usize, info: Info) {
		for r in y / 4..(y + n) / 4 {
			let row = r * self.w4;
			self.info[row + x / 4..row + (x + n) / 4].fill(info);
		}
	}

	// -----------------------------------------------------------------
	// Analysis.
	// -----------------------------------------------------------------

	/// Picks the quadtree under (x, y) and appends its leaves in z-order;
	/// returns the estimated cost.
	fn analyse(
		&mut self,
		x: usize,
		y: usize,
		log2: u32,
		parent_mv: Option<[i16; 2]>,
		parent_mode: Option<u32>,
		out: &mut Vec<Decision>,
	) -> f64 {
		let n = 1usize << log2;
		let inside = x + n <= self.width && y + n <= self.height;
		if !inside {
			// Implicit split at the picture edge (sizes are multiples of 8).
			let h = n / 2;
			let mut cost = 0.0;
			for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
				if x + dx < self.width && y + dy < self.height {
					cost += self.analyse(x + dx, y + dy, log2 - 1, parent_mv, parent_mode, out);
				}
			}
			return cost;
		}
		let mut src = [0u8; CTB * CTB];
		self.p.src.y.block(x, y, n, n, &mut src);
		let src = &src[..n * n];
		let pixels = (n * n) as f64;

		let mut best = (f64::MAX, Choice::Intra(1));
		let mut inter_satd = u32::MAX;
		if let Some(r) = self.p.reference {
			// Early skip (x265 `earlySkip`): a merge-like candidate that
			// already predicts well ends the analysis of this block.
			let mut buf = [0u8; CTB * CTB];
			let cands = [Some(self.merge_candidate(x, y, n)), parent_mv];
			for mv in cands.into_iter().flatten() {
				if r.search.fits(x, y, n, n, mv) {
					r.search.predict(x, y, n, n, mv, &mut buf[..n * n]);
					let satd = pred::satd(src, &buf[..n * n], n, n);
					if f64::from(satd) < 0.75 * pixels {
						out.push(Decision { log2, choice: Choice::Inter(mv) });
						return f64::from(satd) + self.lambda * 2.0;
					}
				}
			}
		}
		if self.p.reference.is_some() {
			let (mv, satd, cost) = self.motion_search(x, y, n, src, parent_mv);
			inter_satd = satd;
			best = (cost, Choice::Inter(mv));
		}
		// Intra in P pictures only where motion predicts badly.
		let mut intra_satd = u32::MAX;
		let mut best_intra = None;
		if self.p.reference.is_none() || f64::from(inter_satd) > 4.0 * pixels {
			let (mode, satd) = self.intra_analysis(x, y, n, src, parent_mode);
			intra_satd = satd;
			best_intra = Some(mode);
			let cost = f64::from(satd) + self.lambda * 5.0;
			if cost < best.0 {
				best = (cost, Choice::Intra(mode));
			}
		}
		let split_bits = if log2 > LOG2_MIN_CB { 1.0 } else { 0.0 };
		let cost = best.0 + self.lambda * split_bits;
		// Well-predicted blocks aren't split further.
		let settled = match best.1 {
			Choice::Inter(_) => f64::from(inter_satd) < 1.5 * pixels,
			Choice::Intra(_) => f64::from(intra_satd) < 1.0 * pixels,
		};
		if log2 > LOG2_MIN_CB && !settled {
			let mut kids = Vec::new();
			let h = n / 2;
			let mv = match best.1 {
				Choice::Inter(mv) => Some(mv),
				Choice::Intra(_) => parent_mv,
			};
			let mode = best_intra.or(parent_mode);
			let mut split_cost = self.lambda * split_bits;
			for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
				split_cost += self.analyse(x + dx, y + dy, log2 - 1, mv, mode, &mut kids);
				if split_cost >= cost {
					break;
				}
			}
			if split_cost < cost {
				out.extend(kids);
				return split_cost;
			}
		}
		out.push(Decision { log2, choice: best.1 });
		cost
	}

	/// Best intra mode and its SATD for an `n`x`n` block predicted from
	/// source samples (left and above).
	fn intra_analysis(
		&mut self,
		x: usize,
		y: usize,
		n: usize,
		src: &[u8],
		hint: Option<u32>,
	) -> (u32, u32) {
		let (w, h) = (self.width as isize, self.height as isize);
		let (xi, yi, ni) = (x as isize, y as isize, n as isize);
		let refs = pred::intra_refs(&self.p.src.y, x, y, n, |xn, yn| {
			xn >= 0 && yn >= 0 && xn < w && yn < h && (yn < yi || (xn < xi && yn < yi + ni))
		});
		let mut buf = [0u8; CTB * CTB];
		let mut eval = |s: &mut IntraScratch, mode: u32| {
			pred::intra_predict(s, &refs, n, mode, true, &mut buf[..n * n]);
			pred::satd(src, &buf[..n * n], n, n)
		};
		match hint {
			// Below an analysed block: around its mode only.
			Some(h) => refine_intra_mode(&mut self.scratch, &mut eval, 4.0, &[10, 26, h], h),
			None => best_intra_mode(&mut self.scratch, &mut eval, |_| 4),
		}
	}

	/// Quarter-sample motion search of an `n`x`n` block: hexagon search
	/// at full-sample precision from the best predictor, then half- and
	/// quarter-sample refinement. Returns the vector, its SATD and its
	/// cost.
	fn motion_search(
		&self,
		x: usize,
		y: usize,
		n: usize,
		src: &[u8],
		parent_mv: Option<[i16; 2]>,
	) -> ([i16; 2], u32, f64) {
		let r = self.p.reference.expect("P picture");
		let sp = &r.search;
		let mvp = self.amvp(x, y, n)[0];
		let lambda = self.lambda;
		let bits_cost = |mv: [i16; 2]| {
			lambda
				* f64::from(syntax::mvd_bits([
					i32::from(mv[0]) - i32::from(mvp[0]),
					i32::from(mv[1]) - i32::from(mvp[1]),
				]))
		};
		let in_range = |mv: [i16; 2]| {
			i32::from(mv[0]).abs() <= SEARCH_RANGE * 4
				&& i32::from(mv[1]).abs() <= SEARCH_RANGE * 4
				&& sp.fits(x, y, n, n, mv)
		};
		let full = &sp.planes[0];
		let sad_cost = |mv: [i16; 2]| -> f64 {
			let off =
				sp.offset(x as isize + isize::from(mv[0] >> 2), y as isize + isize::from(mv[1] >> 2));
			f64::from(pred::sad_at(src, n, n, full, off, sp.stride)) + bits_cost(mv)
		};
		// Full-sample start: the best of the predictors.
		let mut starts = vec![[0i16, 0], mvp, self.merge_candidate(x, y, n)];
		starts.extend(parent_mv);
		let mut best = ([0i16, 0], f64::MAX);
		for s in starts {
			let s = [s[0] & !3, s[1] & !3];
			if in_range(s) {
				let c = sad_cost(s);
				if c < best.1 {
					best = (s, c);
				}
			}
		}
		// Hexagon search (x264 / x265 `HEX_SEARCH`), then a square refine.
		const HEX: [(i16, i16); 6] = [(-2, 0), (-1, 2), (1, 2), (2, 0), (1, -2), (-1, -2)];
		const SQUARE: [(i16, i16); 8] =
			[(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
		for _ in 0..16 {
			let centre = best.0;
			for (dx, dy) in HEX {
				let mv = [centre[0] + dx * 4, centre[1] + dy * 4];
				if in_range(mv) {
					let c = sad_cost(mv);
					if c < best.1 {
						best = (mv, c);
					}
				}
			}
			if best.0 == centre {
				break;
			}
		}
		let centre = best.0;
		for (dx, dy) in SQUARE {
			let mv = [centre[0] + dx * 4, centre[1] + dy * 4];
			if in_range(mv) {
				let c = sad_cost(mv);
				if c < best.1 {
					best = (mv, c);
				}
			}
		}
		// Sub-sample refinement with SATD.
		let mut buf = [0u8; CTB * CTB];
		let mut satd_cost = |mv: [i16; 2]| -> (u32, f64) {
			sp.predict(x, y, n, n, mv, &mut buf[..n * n]);
			let s = pred::satd(src, &buf[..n * n], n, n);
			(s, f64::from(s) + bits_cost(mv))
		};
		let (mut s0, mut c0) = satd_cost(best.0);
		let mut mv = best.0;
		for step in [2i16, 1] {
			let centre = mv;
			for (dx, dy) in SQUARE {
				let m = [centre[0] + dx * step, centre[1] + dy * step];
				if in_range(m) {
					let (s, c) = satd_cost(m);
					if c < c0 {
						(mv, s0, c0) = (m, s, c);
					}
				}
			}
		}
		(mv, s0, c0 + lambda * 2.0)
	}

	// -----------------------------------------------------------------
	// Coding.
	// -----------------------------------------------------------------

	fn code_tree(
		&mut self,
		w: &mut Writer,
		x: usize,
		y: usize,
		log2: u32,
		depth: u8,
		it: &mut std::iter::Peekable<std::vec::IntoIter<Decision>>,
	) {
		let n = 1usize << log2;
		let inside = x + n <= self.width && y + n <= self.height;
		let split = if inside {
			let split = it.peek().is_some_and(|d| d.log2 < log2);
			if log2 > LOG2_MIN_CB {
				let deeper = |i: Option<&Info>| i.is_some_and(|i| i.depth > depth);
				let inc = usize::from(deeper(self.info_at(x as isize - 1, y as isize)))
					+ usize::from(deeper(self.info_at(x as isize, y as isize - 1)));
				syntax::split_cu(w, inc, split);
			}
			split
		} else {
			true
		};
		if split {
			let h = n / 2;
			for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
				if x + dx < self.width && y + dy < self.height {
					self.code_tree(w, x + dx, y + dy, log2 - 1, depth + 1, it);
				}
			}
		} else {
			let d = it.next().expect("a decision per coding unit");
			debug_assert_eq!(d.log2, log2);
			match d.choice {
				Choice::Intra(mode) => self.code_intra(w, x, y, log2, depth, mode),
				Choice::Inter(mv) => self.code_inter(w, x, y, log2, depth, mv),
			}
		}
	}

	/// The skip flag context increment: skipped left and above neighbours.
	fn skip_inc(&self, x: usize, y: usize) -> usize {
		let skipped = |i: Option<&Info>| i.is_some_and(|i| i.skip);
		usize::from(skipped(self.info_at(x as isize - 1, y as isize)))
			+ usize::from(skipped(self.info_at(x as isize, y as isize - 1)))
	}

	fn avail_luma(&self, xn: isize, yn: isize) -> bool {
		self.info_at(xn, yn).is_some()
	}

	fn code_intra(&mut self, w: &mut Writer, x: usize, y: usize, log2: u32, depth: u8, hint: u32) {
		let n = 1usize << log2;
		let mut src = [0u8; CTB * CTB];
		self.p.src.y.block(x, y, n, n, &mut src);
		let src = &src[..n * n];
		let refs = pred::intra_refs(&self.rec.y, x, y, n, |xn, yn| self.avail_luma(xn, yn));
		let mpm = self.mpm(x, y);
		let mut pred = [0u8; CTB * CTB];
		let lambda = self.lambda;
		let mut eval = |s: &mut IntraScratch, mode: u32| {
			pred::intra_predict(s, &refs, n, mode, true, &mut pred[..n * n]);
			pred::satd(src, &pred[..n * n], n, n)
		};
		let (mode, _) = refine_intra_mode(&mut self.scratch, &mut eval, lambda, &mpm, hint);
		pred::intra_predict(&mut self.scratch, &refs, n, mode, true, &mut pred[..n * n]);

		// Luma residual.
		let scan = intra_scan(log2, mode);
		let mut blocks = self.blocks.take().expect("transform blocks");
		let [luma, cb, cr] = &mut *blocks;
		luma.code(log2, src, &pred[..n * n], self.p.qp, true);
		// Chroma: the luma mode (intra_chroma_pred_mode 4).
		let (nc, xc, yc) = (n / 2, x / 2, y / 2);
		let chroma = [cb, cr];
		let mut cpred = [[0u8; 16 * 16]; 2];
		for c in 0..2 {
			let plane = if c == 0 { &self.rec.cb } else { &self.rec.cr };
			let refs = pred::intra_refs(plane, xc, yc, nc, |xn, yn| self.avail_luma(xn * 2, yn * 2));
			pred::intra_predict(&mut self.scratch, &refs, nc, mode, false, &mut cpred[c][..nc * nc]);
			let mut csrc = [0u8; 16 * 16];
			let sp = if c == 0 { &self.p.src.cb } else { &self.p.src.cr };
			sp.block(xc, yc, nc, nc, &mut csrc);
			chroma[c].code(log2 - 1, &csrc[..nc * nc], &cpred[c][..nc * nc], self.qp_c, true);
		}

		if self.p.reference.is_some() {
			syntax::skip_flag(w, self.skip_inc(x, y), false);
			syntax::pred_mode_intra(w, true);
		}
		if log2 == LOG2_MIN_CB {
			syntax::part_2nx2n(w);
		}
		syntax::intra_modes(w, mode, mpm);
		syntax::cbf_chroma(w, chroma[0].nz > 0);
		syntax::cbf_chroma(w, chroma[1].nz > 0);
		syntax::cbf_luma(w, luma.nz > 0);
		luma.write(w, 0, scan);
		chroma[0].write(w, 1, scan);
		chroma[1].write(w, 2, scan);

		let mut out = [0u8; CTB * CTB];
		self.rec.y.put(x, y, n, n, luma.recon(&pred, &mut out));
		self.rec.cb.put(xc, yc, nc, nc, chroma[0].recon(&cpred[0], &mut out));
		self.rec.cr.put(xc, yc, nc, nc, chroma[1].recon(&cpred[1], &mut out));
		self.blocks = Some(blocks);
		self.record(
			x,
			y,
			n,
			Info { coded: true, intra: true, skip: false, depth, mode: mode as u8, mv: [0; 2] },
		);
		self.stats.intra += (n * n / 64) as u64;
	}

	fn code_inter(
		&mut self,
		w: &mut Writer,
		x: usize,
		y: usize,
		log2: u32,
		depth: u8,
		me_mv: [i16; 2],
	) {
		let n = 1usize << log2;
		let r = self.p.reference.expect("P picture");
		let mut src = [0u8; CTB * CTB];
		self.p.src.y.block(x, y, n, n, &mut src);
		let src = &src[..n * n];
		let merge_mv = self.merge_candidate(x, y, n);
		let mvp = self.amvp(x, y, n);
		let mvd_of = |mv: [i16; 2], p: [i16; 2]| {
			[i32::from(mv[0]) - i32::from(p[0]), i32::from(mv[1]) - i32::from(p[1])]
		};
		let mvp_idx = usize::from(
			syntax::mvd_bits(mvd_of(me_mv, mvp[1])) < syntax::mvd_bits(mvd_of(me_mv, mvp[0])),
		);
		let mut pred = [0u8; CTB * CTB];
		let merge = if merge_mv == me_mv {
			true
		} else if r.search.fits(x, y, n, n, merge_mv) {
			// Compare the merge candidate with the searched vector.
			let mut tmp = [0u8; CTB * CTB];
			r.search.predict(x, y, n, n, merge_mv, &mut tmp[..n * n]);
			let cost_m = f64::from(pred::satd(src, &tmp[..n * n], n, n)) + self.lambda;
			r.search.predict(x, y, n, n, me_mv, &mut tmp[..n * n]);
			let bits = syntax::mvd_bits(mvd_of(me_mv, mvp[mvp_idx])) + 2;
			let cost_a = f64::from(pred::satd(src, &tmp[..n * n], n, n)) + self.lambda * f64::from(bits);
			cost_m <= cost_a
		} else {
			false
		};
		let mv = if merge { merge_mv } else { me_mv };
		pred::mc_luma(&r.pic.y, x, y, n, n, mv, &mut pred[..n * n]);
		let mut blocks = self.blocks.take().expect("transform blocks");
		let [luma, cb, cr] = &mut *blocks;
		luma.code(log2, src, &pred[..n * n], self.p.qp, false);
		let (nc, xc, yc) = (n / 2, x / 2, y / 2);
		let chroma = [cb, cr];
		let mut cpred = [[0u8; 16 * 16]; 2];
		for c in 0..2 {
			let (rp, sp) = if c == 0 { (&r.pic.cb, &self.p.src.cb) } else { (&r.pic.cr, &self.p.src.cr) };
			pred::mc_chroma(rp, xc, yc, nc, nc, mv, &mut cpred[c][..nc * nc]);
			let mut csrc = [0u8; 16 * 16];
			sp.block(xc, yc, nc, nc, &mut csrc);
			chroma[c].code(log2 - 1, &csrc[..nc * nc], &cpred[c][..nc * nc], self.qp_c, false);
		}
		let coded = luma.nz + chroma[0].nz + chroma[1].nz > 0;
		let skip = merge && !coded;
		syntax::skip_flag(w, self.skip_inc(x, y), skip);
		if !skip {
			syntax::pred_mode_intra(w, false);
			syntax::part_2nx2n(w);
			syntax::merge_flag(w, merge);
			if !merge {
				syntax::mvd(w, mvd_of(mv, mvp[mvp_idx]), mvp_idx);
				syntax::rqt_root_cbf(w, coded);
			}
			if coded {
				let cbf_c = [chroma[0].nz > 0, chroma[1].nz > 0];
				syntax::cbf_chroma(w, cbf_c[0]);
				syntax::cbf_chroma(w, cbf_c[1]);
				if cbf_c[0] || cbf_c[1] {
					syntax::cbf_luma(w, luma.nz > 0);
				}
				luma.write(w, 0, syntax::SCAN_DIAG);
				chroma[0].write(w, 1, syntax::SCAN_DIAG);
				chroma[1].write(w, 2, syntax::SCAN_DIAG);
			}
		}
		let mut out = [0u8; CTB * CTB];
		self.rec.y.put(x, y, n, n, luma.recon(&pred, &mut out));
		self.rec.cb.put(xc, yc, nc, nc, chroma[0].recon(&cpred[0], &mut out));
		self.rec.cr.put(xc, yc, nc, nc, chroma[1].recon(&cpred[1], &mut out));
		self.blocks = Some(blocks);
		self.record(x, y, n, Info { coded: true, intra: false, skip, depth, mode: 1, mv });
		let units = (n * n / 64) as u64;
		if skip {
			self.stats.skip += units;
		} else if merge {
			self.stats.merge += units;
		} else {
			self.stats.inter += units;
		}
	}
}

/// Scan order of an intra transform block (7.4.9.11): mode-dependent for
/// 4x4 and 8x8 luma (and the 4x4 chroma under 8x8 luma).
fn intra_scan(log2: u32, mode: u32) -> usize {
	if log2 < 4 {
		if (6..=14).contains(&mode) {
			return syntax::SCAN_VERT;
		}
		if (22..=30).contains(&mode) {
			return syntax::SCAN_HORIZ;
		}
	}
	syntax::SCAN_DIAG
}

/// Coarse-to-fine intra mode search; `bits(mode)` is the signalling cost
/// added as `4 * bits` SATD units. Returns (mode, SATD).
fn best_intra_mode(
	s: &mut IntraScratch,
	eval: &mut impl FnMut(&mut IntraScratch, u32) -> u32,
	bits: impl Fn(u32) -> u32,
) -> (u32, u32) {
	let mut best = (1u32, u32::MAX, u32::MAX);
	let mut try_mode = |s: &mut IntraScratch, m: u32, best: &mut (u32, u32, u32)| {
		let satd = eval(s, m);
		let cost = satd.saturating_add(4 * bits(m));
		if cost < best.2 {
			*best = (m, satd, cost);
		}
	};
	for m in COARSE_MODES {
		try_mode(s, m, &mut best);
	}
	if best.0 >= 2 {
		let centre = best.0;
		for d in [-2i32, -1, 1, 2] {
			let m = centre as i32 + d;
			if (2..=34).contains(&m) {
				try_mode(s, m as u32, &mut best);
			}
		}
	}
	(best.0, best.1)
}

/// The final intra mode from reconstructed neighbours: the analysis'
/// choice `hint`, its two neighbouring angles, planar, DC and the most
/// probable modes, priced with the real MPM list.
fn refine_intra_mode(
	s: &mut IntraScratch,
	eval: &mut impl FnMut(&mut IntraScratch, u32) -> u32,
	lambda: f64,
	mpm: &[u32; 3],
	hint: u32,
) -> (u32, u32) {
	let mut cands = [hint, 0, 1, mpm[0], mpm[1], mpm[2], hint, hint];
	if hint >= 2 {
		cands[6] = if hint > 2 { hint - 1 } else { 34 };
		cands[7] = if hint < 34 { hint + 1 } else { 2 };
	}
	let mut best = (hint, u32::MAX, f64::MAX);
	for (i, &m) in cands.iter().enumerate() {
		if cands[..i].contains(&m) {
			continue;
		}
		let satd = eval(s, m);
		let cost = f64::from(satd) + lambda * f64::from(syntax::intra_mode_bits(m, mpm));
		if cost < best.2 {
			best = (m, satd, cost);
		}
	}
	(best.0, best.1)
}

/// One transform block: residual, levels and reconstruction residual.
/// The buffers are allocated once per slice and reused.
struct Block {
	log2: u32,
	levels: Vec<i32>,
	res: Vec<i32>,
	coeffs: Vec<i32>,
	tmp: Vec<i32>,
	nz: usize,
}

impl Block {
	fn new() -> Self {
		let v = || vec![0i32; 32 * 32];
		Self { log2: 2, levels: v(), res: v(), coeffs: v(), tmp: v(), nz: 0 }
	}

	/// Transforms and quantises `src - pred` of a `1 << log2` block, and
	/// computes the decoder's reconstruction residual.
	fn code(&mut self, log2: u32, src: &[u8], pred: &[u8], qp: i32, intra: bool) {
		self.log2 = log2;
		let n = 1usize << log2;
		let diff = &mut self.res[..n * n];
		for (d, (&s, &p)) in diff.iter_mut().zip(src.iter().zip(pred)) {
			*d = i32::from(s) - i32::from(p);
		}
		if diff.iter().all(|&d| d == 0) {
			self.nz = 0;
			return;
		}
		pred::forward(diff, log2, false, &mut self.coeffs, &mut self.tmp);
		self.nz = pred::quantize(&self.coeffs, log2, qp, intra, &mut self.levels);
		if self.nz > 0 {
			pred::reconstruct_residual(&self.levels, log2, qp, false, &mut self.res, &mut self.tmp);
		}
	}

	fn write<B: Bins<NUM_CTX>>(&self, b: &mut B, c: usize, scan: usize) {
		if self.nz > 0 {
			let n = 1usize << self.log2;
			syntax::residual(b, &self.levels[..n * n], self.log2, c, scan);
		}
	}

	/// Prediction plus residual into `out`.
	fn recon<'b>(&self, pred: &[u8], out: &'b mut [u8]) -> &'b [u8] {
		let n = 1usize << self.log2;
		let out = &mut out[..n * n];
		if self.nz == 0 {
			out.copy_from_slice(&pred[..n * n]);
		} else {
			for (o, (&p, &r)) in out.iter_mut().zip(pred.iter().zip(&self.res)) {
				*o = (i32::from(p) + r).clamp(0, 255) as u8;
			}
		}
		out
	}
}

/// Initial context states of a slice.
pub fn slice_states(intra: bool, qp: i32) -> States {
	syntax::init_states(usize::from(!intra), qp)
}
