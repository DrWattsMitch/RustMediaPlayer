//! Decoded pictures and their per-block side information, and
//! [`RefPic`], the shared handle through which pictures that are still
//! being decoded on another thread are read (frame threading).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::codecs::threading::Progress;
use crate::simd::I16x8;

/// Padding around every plane so motion compensation can read outside the
/// picture without bounds checks (edges are replicated into it).
pub const PAD_LUMA: usize = 80;
pub const PAD_CHROMA: usize = 40;

/// The three planes of a picture of `sps`'s size and chroma format, filled
/// with `fill`. Monochrome pictures get empty chroma planes. Chroma planes
/// are padded like luma unless subsampled both ways (a 4:4:4 or 4:2:2
/// chroma block is as tall, or as wide, as its luma block, and motion
/// compensation needs the whole block plus its filter taps to fit in the
/// padding). 8-bit pictures store `u8` samples, deeper ones `u16`.
pub fn picture_planes(sps: &super::ps::Sps, fill: u16) -> [Plane; 3] {
	let eight = sps.bit_depth == 8;
	plane_geometry(sps).map(|(w, h, pad)| Plane::with_depth(w, h, pad, fill, eight))
}

/// Width, height and padding of each plane of a picture of `sps`.
fn plane_geometry(sps: &super::ps::Sps) -> [(usize, usize, usize); 3] {
	[0, 1, 2].map(|c| {
		let (w, h) = sps.plane_size(c);
		let pad = if c == 0 || sps.chroma_format_idc != 1 { PAD_LUMA } else { PAD_CHROMA };
		if w == 0 { (0, 0, 0) } else { (w, h, pad) }
	})
}

/// Planes of finished pictures, recycled for new ones once no reader is
/// left (a fresh allocation costs page faults on every picture).
pub type PlanePool = Arc<std::sync::Mutex<Vec<[Plane; 3]>>>;

/// Pictures kept for reuse at most.
const POOL_MAX: usize = 4;

/// Like [`picture_planes`], reusing pooled planes of the same geometry.
/// Reused planes are not filled (they hold an old picture): the second
/// value is false then, and the caller fills each CTB before decoding it.
pub fn pooled_planes(
	pool: Option<&PlanePool>,
	sps: &super::ps::Sps,
	fill: u16,
) -> ([Plane; 3], bool) {
	let fresh = plane_geometry(sps);
	let eight = sps.bit_depth == 8;
	if let Some(pool) = pool {
		let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
		let k = pool.iter().position(|ps| {
			ps.iter()
				.zip(&fresh)
				.all(|(p, &(w, h, pad))| p.width == w && p.height == h && p.pad == pad && p.is8() == eight)
		});
		if let Some(k) = k {
			return (pool.swap_remove(k), false);
		}
	}
	(picture_planes(sps, fill), true)
}

/// The samples of a plane: one byte each for 8-bit pictures (half the
/// memory traffic of `u16`, as FFmpeg stores them), `u16` otherwise.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Samples {
	U8(Vec<u8>),
	U16(Vec<u16>),
}

/// Borrowed samples of either width (see [`Pixel::view`]); only the AVX2
/// kernels (`simd256.rs`) dispatch on it.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub enum PxRef<'a> {
	U8(&'a [u8]),
	U16(&'a [u16]),
}

/// Mutably borrowed samples of either width.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub enum PxMut<'a> {
	U8(&'a mut [u8]),
	U16(&'a mut [u16]),
}

/// A sample type of a plane: `u8` (8-bit pictures) or `u16`. Kernels are
/// written once, generic over it, and monomorphised for both; see
/// [`px!`](crate::codecs::hevc::px) for picking the instance from a plane.
pub trait Pixel: Copy + Default + PartialEq + Eq + std::fmt::Debug + Send + Sync + 'static {
	/// The sample as `i32`.
	fn get(self) -> i32;
	/// A sample from a value already within `0..=max` of the picture's bit
	/// depth.
	fn px(v: i32) -> Self;
	/// The slice as its concrete type (resolved at compile time).
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	fn view(s: &[Self]) -> PxRef<'_>;
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	fn view_mut(s: &mut [Self]) -> PxMut<'_>;
	/// The plane's samples as this type. Panics if the plane holds the other
	/// width (callers dispatch on the plane, so it never does).
	fn of(s: &Samples) -> &[Self];
	fn of_mut(s: &mut Samples) -> &mut [Self];
	/// The vector inside `s`, which is first emptied and switched to this
	/// type if it holds the other one (for scratch buffers).
	fn vec(s: &mut Samples) -> &mut Vec<Self>;
	/// Loads `s[..8]` widened to `i16`.
	fn load8(s: &[Self]) -> I16x8;
	/// Stores 8 lanes (within `0..=max`) into `d[..8]`.
	fn store8(v: I16x8, d: &mut [Self]);
}

impl Pixel for u8 {
	fn vec(s: &mut Samples) -> &mut Vec<Self> {
		if let Samples::U16(_) = s {
			*s = Samples::U8(Vec::new());
		}
		match s {
			Samples::U8(v) => v,
			Samples::U16(_) => unreachable!(),
		}
	}
	#[inline(always)]
	fn get(self) -> i32 {
		i32::from(self)
	}
	#[inline(always)]
	fn px(v: i32) -> Self {
		v as u8
	}
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	#[inline(always)]
	fn view(s: &[Self]) -> PxRef<'_> {
		PxRef::U8(s)
	}
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	#[inline(always)]
	fn view_mut(s: &mut [Self]) -> PxMut<'_> {
		PxMut::U8(s)
	}
	#[inline(always)]
	fn of(s: &Samples) -> &[Self] {
		match s {
			Samples::U8(v) => v,
			Samples::U16(_) => panic!("hevc: 16-bit plane read as 8-bit"),
		}
	}
	#[inline(always)]
	fn of_mut(s: &mut Samples) -> &mut [Self] {
		match s {
			Samples::U8(v) => v,
			Samples::U16(_) => panic!("hevc: 16-bit plane written as 8-bit"),
		}
	}
	#[inline(always)]
	fn load8(s: &[Self]) -> I16x8 {
		I16x8::load_u8(s)
	}
	#[inline(always)]
	fn store8(v: I16x8, d: &mut [Self]) {
		v.pack_u8(v).store8(d);
	}
}

impl Pixel for u16 {
	fn vec(s: &mut Samples) -> &mut Vec<Self> {
		if let Samples::U8(_) = s {
			*s = Samples::U16(Vec::new());
		}
		match s {
			Samples::U16(v) => v,
			Samples::U8(_) => unreachable!(),
		}
	}
	#[inline(always)]
	fn get(self) -> i32 {
		i32::from(self)
	}
	#[inline(always)]
	fn px(v: i32) -> Self {
		v as u16
	}
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	#[inline(always)]
	fn view(s: &[Self]) -> PxRef<'_> {
		PxRef::U16(s)
	}
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	#[inline(always)]
	fn view_mut(s: &mut [Self]) -> PxMut<'_> {
		PxMut::U16(s)
	}
	#[inline(always)]
	fn of(s: &Samples) -> &[Self] {
		match s {
			Samples::U16(v) => v,
			Samples::U8(_) => panic!("hevc: 8-bit plane read as 16-bit"),
		}
	}
	#[inline(always)]
	fn of_mut(s: &mut Samples) -> &mut [Self] {
		match s {
			Samples::U16(v) => v,
			Samples::U8(_) => panic!("hevc: 8-bit plane written as 16-bit"),
		}
	}
	#[inline(always)]
	fn load8(s: &[Self]) -> I16x8 {
		I16x8::load_u16(s)
	}
	#[inline(always)]
	fn store8(v: I16x8, d: &mut [Self]) {
		v.store_u16(d);
	}
}

/// Runs `$body` with `$d` bound to the samples of `$plane` (a [`Plane`])
/// as `&Vec<u8>` or `&Vec<u16>`: the body is compiled once per sample
/// type, and generic kernels called in it are instantiated for that type.
/// `px!(mut plane, d => ...)` binds `&mut Vec<_>`.
#[macro_export]
#[doc(hidden)]
macro_rules! hevc_px {
	(mut $plane:expr, $d:ident => $body:expr) => {
		match &mut $plane.data {
			$crate::codecs::hevc::picture::Samples::U8($d) => $body,
			$crate::codecs::hevc::picture::Samples::U16($d) => $body,
		}
	};
	($plane:expr, $d:ident => $body:expr) => {
		match &$plane.data {
			$crate::codecs::hevc::picture::Samples::U8($d) => $body,
			$crate::codecs::hevc::picture::Samples::U16($d) => $body,
		}
	};
}
pub use crate::hevc_px as px;

/// One plane of samples.
#[derive(Clone)]
pub struct Plane {
	pub data: Samples,
	pub stride: usize,
	pub width: usize,
	pub height: usize,
	pub pad: usize,
}

impl Plane {
	/// A 16-bit plane.
	#[cfg(test)]
	pub fn new(width: usize, height: usize, pad: usize, fill: u16) -> Self {
		Self::with_depth(width, height, pad, fill, false)
	}

	/// A plane of `u8` samples if `eight`, else `u16`.
	pub fn with_depth(width: usize, height: usize, pad: usize, fill: u16, eight: bool) -> Self {
		let stride = width + 2 * pad;
		let n = stride * (height + 2 * pad);
		let data = if eight { Samples::U8(vec![fill as u8; n]) } else { Samples::U16(vec![fill; n]) };
		Self { data, stride, width, height, pad }
	}

	/// Whether the samples are `u8`.
	#[inline]
	pub fn is8(&self) -> bool {
		matches!(self.data, Samples::U8(_))
	}

	/// The samples as `P` (which must match the plane, see [`Pixel::of`]).
	#[inline(always)]
	pub fn px<P: Pixel>(&self) -> &[P] {
		P::of(&self.data)
	}

	#[inline(always)]
	pub fn px_mut<P: Pixel>(&mut self) -> &mut [P] {
		P::of_mut(&mut self.data)
	}

	/// Number of samples (padding included).
	#[cfg(test)]
	pub fn len(&self) -> usize {
		px!(self, d => d.len())
	}

	/// Sample `i` as `u16`.
	#[cfg(test)]
	pub fn at(&self, i: usize) -> u16 {
		px!(self, d => Pixel::get(d[i]) as u16)
	}

	/// Sets sample `i` (`v` within the bit depth).
	#[inline]
	pub fn set(&mut self, i: usize, v: u16) {
		px!(mut self, d => d[i] = Pixel::px(i32::from(v)))
	}

	/// Fills samples `r` with `v`.
	pub fn fill(&mut self, r: std::ops::Range<usize>, v: u16) {
		px!(mut self, d => d[r].fill(Pixel::px(i32::from(v))))
	}

	/// Copies samples `r` from `src`, a plane of the same sample type.
	pub fn copy_from(&mut self, src: &Plane, r: std::ops::Range<usize>) {
		match (&mut self.data, &src.data) {
			(Samples::U8(d), Samples::U8(s)) => d[r.clone()].copy_from_slice(&s[r]),
			(Samples::U16(d), Samples::U16(s)) => d[r.clone()].copy_from_slice(&s[r]),
			_ => panic!("hevc: copy between planes of different sample sizes"),
		}
	}

	/// Index of sample (x, y) (may be negative within the padding).
	#[inline]
	pub fn idx(&self, x: isize, y: isize) -> usize {
		((y + self.pad as isize) as usize) * self.stride + (x + self.pad as isize) as usize
	}

	#[cfg(test)]
	pub fn get(&self, x: usize, y: usize) -> u16 {
		self.at((y + self.pad) * self.stride + x + self.pad)
	}

	/// Whether the plane has no samples (the chroma planes of a monochrome
	/// picture). Edge extension is a no-op on such a plane.
	#[inline]
	pub fn is_empty(&self) -> bool {
		self.width == 0 || self.height == 0
	}

	/// Replicates the outermost samples of rows `y0..y1` into the left and
	/// right padding.
	pub fn extend_rows(&mut self, y0: usize, y1: usize) {
		if self.is_empty() {
			return;
		}
		let (w, p, s, h) = (self.width, self.pad, self.stride, self.height);
		px!(mut self, d => {
			for y in y0..y1.min(h) {
				let row = (y + p) * s;
				let left = d[row + p];
				let right = d[row + p + w - 1];
				d[row..row + p].fill(left);
				d[row + p + w..row + s].fill(right);
			}
		})
	}

	/// Replicates the (already extended) first row into the top padding.
	pub fn extend_top(&mut self) {
		if self.is_empty() {
			return;
		}
		let (p, s) = (self.pad, self.stride);
		let first = p * s;
		px!(mut self, d => {
			for y in 0..p {
				d.copy_within(first..first + s, y * s);
			}
		})
	}

	/// Replicates the (already extended) last row into the bottom padding.
	pub fn extend_bottom(&mut self) {
		// `p + h - 1` would underflow on an empty, unpadded plane.
		if self.is_empty() {
			return;
		}
		let (h, p, s) = (self.height, self.pad, self.stride);
		let last = (p + h - 1) * s;
		px!(mut self, d => {
			for y in 0..p {
				d.copy_within(last..last + s, (p + h + y) * s);
			}
		})
	}

	/// Index range of rows `y0..y1` (whole stride rows; `y0` may be
	/// negative to include the top padding, `y1` up to `height + pad`).
	pub fn rows_range(&self, y0: isize, y1: isize) -> std::ops::Range<usize> {
		let p = self.pad as isize;
		((y0 + p) as usize) * self.stride..((y1 + p) as usize) * self.stride
	}

	/// Replicates the outermost samples into the padding.
	#[allow(dead_code)]
	pub fn extend_edges(&mut self) {
		if self.is_empty() {
			return;
		}
		self.extend_rows(0, self.height);
		self.extend_top();
		self.extend_bottom();
	}
}

/// Prediction flags of a motion field entry.
pub const PF_INTRA: u8 = 0;
pub const PF_L0: u8 = 1;
pub const PF_L1: u8 = 2;
pub const PF_BI: u8 = 3;

/// Motion of one 4x4 luma block.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct MvField {
	pub mv: [[i16; 2]; 2],
	pub ref_idx: [i8; 2],
	pub pred: u8,
}

/// The reference lists a slice used, by picture identity (POC) and
/// long-term marking, kept with the picture for temporal MV prediction and
/// deblocking.
#[derive(Clone, Debug, Default)]
pub struct RefInfo {
	pub poc: [[i32; 16]; 2],
	pub long_term: [[bool; 16]; 2],
}

/// A fully decoded picture as kept in the DPB.
pub struct Frame {
	pub planes: [Plane; 3],
	pub poc: i32,
	/// Motion field on the 4x4 grid (`w4` columns).
	pub mvf: Vec<MvField>,
	pub w4: usize,
	/// Slice index of each CTB, into `slice_refs`.
	pub ctb_slice: Vec<u16>,
	pub slice_refs: Vec<RefInfo>,
	pub log2_ctb_size: u32,
	pub ctb_width: usize,
	/// Bit depth of the samples.
	pub bit_depth: u32,
	/// chroma_format_idc of the planes.
	pub chroma_format: u32,
}

/// A picture in the DPB, possibly still being decoded by a picture job on
/// another thread (FFmpeg's `ThreadFrame`).
///
/// The job decodes into its own buffers and, when other pictures may read
/// this one while it is in flight, copies every finished band of rows into
/// `live` before raising `rows` (final luma sample rows) and `motion`
/// (CTB rows whose motion field is final). Readers wait for what they
/// need, then read `live` under a shared lock. When the picture is
/// complete the job's own buffers move into `done`, which is read without
/// locking.
pub struct RefPic {
	pub poc: i32,
	height: u32,
	ctb_rows: u32,
	log2_ctb: u32,
	rows: Progress,
	motion: Progress,
	live: RwLock<Option<Box<Frame>>>,
	/// Whether `live` is published as rows finish (otherwise readers wait
	/// for the whole picture).
	publishes: bool,
	done: OnceLock<Frame>,
	poisoned: AtomicBool,
	/// Slice segments of this picture that failed to decode.
	pub damaged: AtomicU64,
	/// Some CTBs were never decoded (lost slice segments).
	pub incomplete: AtomicBool,
	/// The cropped output samples, prepared by the picture job when the
	/// picture is to be output (so the copy runs on the frame thread).
	pub output: std::sync::Mutex<Option<Vec<u8>>>,
	/// Where the planes go when the last handle is dropped.
	recycle: Option<PlanePool>,
}

impl Drop for RefPic {
	fn drop(&mut self) {
		if let (Some(pool), Some(f)) = (self.recycle.take(), self.done.take()) {
			let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
			if pool.len() < POOL_MAX {
				pool.push(f.planes);
			}
		}
	}
}

pub type FrameRef = Arc<RefPic>;

/// `rows` value of a complete picture (padding included).
const COMPLETE: u32 = u32::MAX;

impl RefPic {
	/// A picture that is already complete.
	pub fn complete(frame: Frame) -> FrameRef {
		let pic = Self::pending(frame.poc, frame.planes[0].height, 1, frame.log2_ctb_size, None);
		pic.finish(frame);
		Arc::new(pic)
	}

	/// A picture about to be decoded. `live` receives the finished rows
	/// (`None` when nobody reads the picture before it is complete).
	pub fn pending(
		poc: i32,
		height: usize,
		ctb_rows: usize,
		log2_ctb: u32,
		live: Option<Box<Frame>>,
	) -> Self {
		Self {
			poc,
			height: height as u32,
			ctb_rows: ctb_rows as u32,
			log2_ctb,
			rows: Progress::new(0),
			motion: Progress::new(0),
			publishes: live.is_some(),
			live: RwLock::new(live),
			done: OnceLock::new(),
			poisoned: AtomicBool::new(false),
			damaged: AtomicU64::new(0),
			incomplete: AtomicBool::new(false),
			output: std::sync::Mutex::new(None),
			recycle: None,
		}
	}

	/// Returns the planes to `pool` once the picture is dropped.
	pub fn recycled_into(mut self, pool: PlanePool) -> Self {
		self.recycle = Some(pool);
		self
	}

	/// Damaged slice segments or missing CTBs (valid once it is done).
	pub fn is_damaged(&self) -> bool {
		self.damaged.load(Ordering::Acquire) > 0 || self.incomplete.load(Ordering::Acquire)
	}

	pub fn publishes(&self) -> bool {
		self.publishes
	}

	/// The finished picture, if it is complete.
	pub fn done(&self) -> Option<&Frame> {
		self.done.get()
	}

	/// Blocks until the picture is complete and returns it.
	pub fn wait_done(&self) -> &Frame {
		self.rows.wait_for(COMPLETE);
		self.check_poison();
		self.done.get().expect("complete picture")
	}

	fn check_poison(&self) {
		if self.poisoned.load(Ordering::Acquire) {
			panic!("hevc: reference picture decoding failed");
		}
	}

	/// Copies finished rows into `live` and raises the progress counters:
	/// luma rows `< rows` (and the matching chroma rows) are final, and so
	/// is the motion of CTB rows `< motion`. `copy` gets the live picture.
	pub fn publish(&self, rows: u32, motion: u32, copy: impl FnOnce(&mut Frame)) {
		if self.publishes {
			let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
			if let Some(f) = live.as_mut() {
				copy(f);
			}
		}
		self.motion.report(motion);
		self.rows.report(rows);
	}

	/// Stores the complete picture and wakes every reader. Returns the
	/// `live` copy (for reuse).
	pub fn finish(&self, frame: Frame) -> Option<Box<Frame>> {
		let _ = self.done.set(frame);
		self.motion.report(COMPLETE);
		self.rows.report(COMPLETE);
		self.live.write().unwrap_or_else(|e| e.into_inner()).take()
	}

	/// Marks the picture as failed: readers panic instead of waiting.
	pub fn poison(&self) {
		self.poisoned.store(true, Ordering::Release);
		self.motion.report(COMPLETE);
		self.rows.report(COMPLETE);
	}

	/// Runs `f` on the picture once luma rows `lo..=hi` can be read (`lo`
	/// below 0 or `hi` past the bottom reach into the replicated padding).
	#[inline]
	pub fn with_rows<R>(&self, lo: isize, hi: isize, f: impl FnOnce(&Frame) -> R) -> R {
		if let Some(d) = self.done.get() {
			return f(d);
		}
		let need = if !self.publishes || hi >= self.height as isize - 1 {
			COMPLETE
		} else {
			// The top padding is written with the first band.
			(hi + 1).max(if lo < 0 { 1 } else { 0 }) as u32
		};
		self.read(&self.rows, need, f)
	}

	/// Runs `f` on the picture once the motion at luma row `y` is final.
	#[inline]
	pub fn with_motion<R>(&self, y: usize, f: impl FnOnce(&Frame) -> R) -> R {
		if let Some(d) = self.done.get() {
			return f(d);
		}
		let row = (y >> self.log2_ctb) as u32 + 1;
		let need = if !self.publishes || row >= self.ctb_rows { COMPLETE } else { row };
		self.read(&self.motion, need, f)
	}

	fn read<R>(&self, p: &Progress, need: u32, f: impl FnOnce(&Frame) -> R) -> R {
		p.wait_for(need);
		self.check_poison();
		if let Some(d) = self.done.get() {
			return f(d);
		}
		let live = self.live.read().unwrap_or_else(|e| e.into_inner());
		match live.as_deref() {
			Some(fr) => f(fr),
			None => {
				drop(live);
				f(self.wait_done())
			}
		}
	}
}

impl std::fmt::Debug for RefPic {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		f.debug_struct("RefPic").field("poc", &self.poc).finish()
	}
}

impl Frame {
	/// Motion at luma sample (x, y).
	#[inline]
	pub fn mv_at(&self, x: usize, y: usize) -> &MvField {
		&self.mvf[(y >> 2) * self.w4 + (x >> 2)]
	}

	/// Reference lists of the slice covering luma sample (x, y).
	pub fn refs_at(&self, x: usize, y: usize) -> &RefInfo {
		let ctb = (y >> self.log2_ctb_size) * self.ctb_width + (x >> self.log2_ctb_size);
		let s = self.ctb_slice.get(ctb).copied().unwrap_or(0) as usize;
		&self.slice_refs[s.min(self.slice_refs.len().saturating_sub(1))]
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The chroma planes of a monochrome picture are 0x0 with no padding;
	/// extending their edges must do nothing (it used to underflow).
	#[test]
	fn empty_plane_edges_are_a_no_op() {
		let mut p = Plane::new(0, 0, 0, 0);
		p.extend_rows(0, 16);
		p.extend_top();
		p.extend_bottom();
		p.extend_edges();
		assert_eq!(p.len(), 0);
	}
}
