//! Frame threading (FFmpeg `vp9.c` with `pthread_frame.c`, two-pass mode;
//! libvpx `vp9_dthread.c` frame workers).
//!
//! A frame is decoded in two passes:
//!
//! 1. **Parse**, on the calling thread, in decode order: headers, every
//!    block's mode info and coefficient tokens (the whole entropy decode),
//!    backward probability adaptation, reference slot updates. The tokens go
//!    into a [`BlockLog`]: each block's position and mode info, and per
//!    transform block its end of block and coefficients (in scan order).
//!    Nothing in VP9's entropy decoding reads pixels, so the next frame can
//!    be parsed as soon as this pass ends, whatever the frame-context mode.
//! 2. **Reconstruction**, as a [`WorkerPool`] job: prediction, inverse
//!    transforms and the loop filter, superblock row by superblock row,
//!    replaying the log in the same order as the single-pass decoder.
//!
//! So frame N + 1 is parsed while frame N is reconstructed, and frame
//! N + 1's reconstruction runs as soon as the rows it predicts from exist.
//!
//! * **Progress = loop-filtered superblock rows.** Row `k` is filtered once
//!   row `k + 1` is reconstructed (intra prediction of row `k + 1` reads
//!   row `k` unfiltered, as in the serial decoder, which filters after all
//!   tiles). After that, the rows of `k` that no later filter touches (all
//!   but the bottom 7 of each plane: the 16-wide filter of the next row's
//!   top edge changes up to 7 rows above it) are final. They are copied
//!   into [`FramePic`]'s `live` buffers and the progress is raised.
//! * **Readers wait for what they read.** Motion compensation computes the
//!   bottom reference row its 8-tap window reaches (clamped to the
//!   picture, as edge extension does), waits for it, and reads the `live`
//!   rows under a read lock. Scaled references wait for the whole picture.
//!   Finished pictures are read without locking, from a `OnceLock`.
//! * **No copy when nobody can read.** A frame that refreshes no slot is
//!   only ever output, so it publishes nothing.
//! * **Threads.** `threads - 1` workers reconstruct; the calling thread
//!   parses, and when it would block (on the output queue or the in-flight
//!   limit) it runs queued reconstructions itself
//!   (`WorkerPool::help`), so all `threads` stay busy.
//! * **Output delay.** Shown pictures leave the decoder `threads + 1`
//!   packets later (FFmpeg: `threads - 1`). The two extra packets let the
//!   single parsing thread run ahead of the reconstructions: a key frame or
//!   an alt-ref parses for as long as ten ordinary frames, and with a
//!   backlog the workers stay busy meanwhile. The delay is fixed, so which
//!   call returns a picture never depends on timing.
//! * **No deadlock.** Jobs wait only on jobs submitted before them, the
//!   pool is FIFO (and a helping thread takes the oldest queued job), and
//!   at most `threads + 2` frames are in flight. A job that panics poisons
//!   its picture, and readers then panic instead of hanging.
//! * **Errors stay synchronous.** Every error the decoder reports comes
//!   from the parse pass (the reference checks of motion compensation are
//!   made there too), so a damaged packet fails in the call that passes
//!   it, exactly as without threads; the reconstruction cannot fail.
//!
//! Output is bit-identical to the single-threaded decoder: the parse pass
//! is the single-pass decoder with the pixel work left out, and the
//! reconstruction runs the same prediction, transform and filter code on
//! the same inputs, in the same order.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use super::inter::RefPlane;
use super::loopfilter;
use super::{BlockPos, DecodedPicture, FrameDecoder, ModeInfo, Picture, Px};
use crate::codecs::threading::Progress;
use crate::core::{Pooled, VecPool};

/// One block as parsed, for the reconstruction pass.
#[derive(Clone, Copy)]
pub struct BlockRec {
	pub p: BlockPos,
	/// The mode info as read: `skip` is the coded flag (the parse pass may
	/// later set it for the loop filter when no coefficient was coded).
	pub mi: ModeInfo,
}

/// What the parse pass hands to the reconstruction pass.
#[derive(Default)]
pub struct BlockLog {
	pub blocks: Vec<BlockRec>,
	/// Index in `blocks` of the first block of each superblock row.
	pub sb_rows: Vec<usize>,
	/// End of block of every transform block whose tokens were read, in
	/// decode order.
	pub eobs: Vec<u16>,
	/// The first `eob` (dequantized) coefficients of each, in scan order.
	pub coefs: Vec<i32>,
	/// Replay positions in `eobs` and `coefs`.
	pub next_eob: usize,
	pub next_coef: usize,
}

/// Which part of the work a [`FrameDecoder`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pass {
	/// Parse and reconstruct (single-threaded and tile-threaded decoding).
	#[default]
	Full,
	/// Entropy decoding only, into the log.
	Parse,
	/// Reconstruction only, from the log.
	Recon,
}

/// Frame-threading state of a [`FrameDecoder`].
pub struct FrameThreading<P> {
	pub pass: Pass,
	pub log: BlockLog,
	/// References still being reconstructed (their `refs` entry is then
	/// `None`).
	pub live_refs: [Option<Arc<FramePic<P>>>; 3],
}

impl<P> Default for FrameThreading<P> {
	fn default() -> Self {
		Self { pass: Pass::Full, log: BlockLog::default(), live_refs: [None, None, None] }
	}
}

/// Geometry of one plane.
#[derive(Debug, Clone, Copy)]
struct Geometry {
	stride: usize,
	width: usize,
	height: usize,
	rows: usize,
}

/// A picture in a reference slot or the output queue, possibly still being
/// reconstructed.
pub struct FramePic<P> {
	pub width: u32,
	pub height: u32,
	pub ss_x: usize,
	pub ss_y: usize,
	pub bit_depth: u8,
	geometry: [Geometry; 3],
	sb_rows: u32,
	/// Superblock rows published (see [`FramePic::need`]); `sb_rows` once
	/// the picture is complete.
	progress: Progress,
	/// Published rows while the picture is reconstructed; `None` when it
	/// publishes nothing, and once it is complete.
	live: RwLock<Option<[Pooled<P>; 3]>>,
	done: OnceLock<Arc<Picture<P>>>,
	poisoned: AtomicBool,
	/// Whether `live` is filled while the picture is reconstructed.
	publish: bool,
}

impl<P: Px> FramePic<P> {
	fn new(pic: &Picture<P>, publish: bool) -> Self {
		let geometry = std::array::from_fn(|i| {
			let p = &pic.planes[i];
			let sy = if i == 0 { 0 } else { pic.ss_y };
			// The planes cover whole superblocks (`Picture::new`).
			let rows = (pic.height as usize).next_multiple_of(64) >> sy;
			Geometry { stride: p.stride, width: p.width, height: p.height, rows }
		});
		Self {
			width: pic.width,
			height: pic.height,
			ss_x: pic.ss_x,
			ss_y: pic.ss_y,
			bit_depth: pic.bit_depth,
			geometry,
			sb_rows: pic.height.div_ceil(64),
			progress: Progress::new(0),
			live: RwLock::new(None),
			publish,
			done: OnceLock::new(),
			poisoned: AtomicBool::new(false),
		}
	}

	/// A picture that is already complete.
	pub fn complete(pic: Arc<Picture<P>>) -> Arc<Self> {
		let f = Self::new(&pic, false);
		let rows = f.sb_rows;
		let _ = f.done.set(pic);
		f.progress.report(rows);
		Arc::new(f)
	}

	/// A picture about to be reconstructed (`shell` gives its geometry).
	/// With `publish`, its rows are copied out as they become final, for
	/// frames that predict from it while it is still being decoded.
	pub fn pending(shell: &Picture<P>, publish: bool) -> Arc<Self> {
		Arc::new(Self::new(shell, publish))
	}

	/// The complete picture, without waiting.
	pub fn done(&self) -> Option<&Arc<Picture<P>>> {
		self.done.get()
	}

	/// Waits for the picture to be complete.
	pub fn wait_done(&self) -> &Arc<Picture<P>> {
		self.progress.wait_for(self.sb_rows);
		self.check();
		self.done.get().expect("vp9: frame job finished without a picture")
	}

	fn check(&self) {
		if self.poisoned.load(Ordering::Acquire) {
			panic!("vp9: a reference frame failed to reconstruct");
		}
	}

	/// The progress at which row `row` of `plane` is final: after
	/// superblock row `k` is filtered and published (progress `k + 1`),
	/// every row above the last 7 of `k` is (and the whole picture at
	/// `sb_rows`).
	pub fn need(&self, plane: usize, row: usize) -> u32 {
		let sy = if plane == 0 { 0 } else { self.ss_y };
		let v = (((row + 7) << sy) / 64 + 1) as u32;
		v.min(self.sb_rows)
	}

	/// Rows of `plane` final at progress `v`.
	fn final_rows(&self, plane: usize, v: u32) -> usize {
		let g = &self.geometry[plane];
		if v >= self.sb_rows {
			return g.rows;
		}
		let sy = if plane == 0 { 0 } else { self.ss_y };
		((64 * v as usize) >> sy).saturating_sub(7).min(g.rows)
	}

	/// Runs `f` on the three planes once progress `need` is reached: the
	/// complete picture's planes, or the published rows (rows not yet
	/// final hold stale data; the caller must not read them).
	pub fn with_planes<R>(&self, need: u32, f: impl FnOnce([RefPlane<'_, P>; 3]) -> R) -> R {
		if let Some(pic) = self.done.get() {
			return f(planes_of(pic));
		}
		self.progress.wait_for(need.min(self.sb_rows));
		self.check();
		if let Some(pic) = self.done.get() {
			return f(planes_of(pic));
		}
		let live = self.live.read().unwrap_or_else(|e| e.into_inner());
		match live.as_ref() {
			Some(planes) => f(std::array::from_fn(|i| {
				let g = &self.geometry[i];
				RefPlane { data: &planes[i][..], stride: g.stride, width: g.width, height: g.height }
			})),
			None => {
				// Completed (and the copies released) since the check above:
				// `done` was set before `live` was cleared.
				drop(live);
				f(planes_of(self.done.get().expect("vp9: live rows released before completion")))
			}
		}
	}

	/// Copies the rows that became final between progress `from` and `to`
	/// into the live buffers and raises the progress to `to`.
	fn publish(&self, pic: &Picture<P>, from: u32, to: u32) {
		{
			let mut live = self.live.write().unwrap_or_else(|e| e.into_inner());
			if let Some(planes) = live.as_mut() {
				for (i, dst) in planes.iter_mut().enumerate() {
					let (a, b) = (self.final_rows(i, from), self.final_rows(i, to));
					let s = self.geometry[i].stride;
					if b > a {
						dst[a * s..b * s].copy_from_slice(&pic.planes[i].data[a * s..b * s]);
					}
				}
			}
		}
		self.progress.report(to);
	}

	/// Stores the complete picture, releases the live rows and wakes every
	/// waiter.
	fn finish(&self, pic: Picture<P>) {
		let _ = self.done.set(Arc::new(pic));
		self.live.write().unwrap_or_else(|e| e.into_inner()).take();
		self.progress.report(self.sb_rows);
	}

	/// Marks the picture failed and wakes every waiter.
	fn poison(&self) {
		self.poisoned.store(true, Ordering::Release);
		self.progress.report(self.sb_rows);
	}
}

fn planes_of<P>(pic: &Picture<P>) -> [RefPlane<'_, P>; 3] {
	std::array::from_fn(|i| {
		let p = &pic.planes[i];
		RefPlane { data: &p.data[..], stride: p.stride, width: p.width, height: p.height }
	})
}

/// A picture of either sample type, as kept in the reference slots and the
/// output queue.
#[derive(Clone)]
pub enum SlotPic {
	Narrow(Arc<FramePic<u8>>),
	Wide(Arc<FramePic<u16>>),
}

impl SlotPic {
	pub fn size(&self) -> (u32, u32) {
		match self {
			SlotPic::Narrow(p) => (p.width, p.height),
			SlotPic::Wide(p) => (p.width, p.height),
		}
	}

	/// Whether the picture is complete (no waiting).
	pub fn is_done(&self) -> bool {
		match self {
			SlotPic::Narrow(p) => p.done().is_some(),
			SlotPic::Wide(p) => p.done().is_some(),
		}
	}

	/// The complete picture, waiting for it if needed.
	pub fn wait(&self) -> DecodedPicture {
		match self {
			SlotPic::Narrow(p) => DecodedPicture::Narrow(p.wait_done().clone()),
			SlotPic::Wide(p) => DecodedPicture::Wide(p.wait_done().clone()),
		}
	}
}

impl std::fmt::Debug for SlotPic {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		let (w, h) = self.size();
		write!(f, "SlotPic({w}x{h}, done: {})", self.is_done())
	}
}

/// The reconstruction pass of one frame, run on a worker.
pub(super) struct ReconJob<P> {
	pub fd: FrameDecoder<P>,
	pub out: Arc<FramePic<P>>,
	/// Where the picture's samples come from.
	pub pool: VecPool<P>,
}

impl<P: Px> ReconJob<P> {
	pub fn run(self) {
		let out = Arc::clone(&self.out);
		let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || self.reconstruct()));
		if result.is_err() {
			out.poison();
		}
	}

	fn reconstruct(self) {
		let ReconJob { mut fd, out, pool } = self;
		// The parse pass had only the picture's geometry: the samples (and
		// the published copies) are allocated here, off the parsing thread.
		let shell = &fd.pic;
		let mut pic =
			Picture::new(&pool, shell.width, shell.height, shell.ss_x, shell.ss_y, shell.bit_depth);
		pic.key_frame = shell.key_frame;
		pic.rgb = shell.rgb;
		fd.pic = pic;
		if out.publish {
			let planes = std::array::from_fn(|i| pool.take_recycled(fd.pic.planes[i].data.len()));
			*out.live.write().unwrap_or_else(|e| e.into_inner()) = Some(planes);
		}
		let rows = fd.ft.log.sb_rows.len();
		let thr = loopfilter::thresholds(fd.h.sharpness);
		let filter = fd.h.filter_level != 0;
		let mut published = 0u32;
		for k in 0..rows {
			fd.recon_sb_row(k);
			if k > 0 {
				// Row k - 1 is filtered once row k no longer needs it
				// unfiltered (intra prediction reads its last line).
				if filter {
					fd.filter_sb_row((k - 1) * 8, &thr);
				}
				out.publish(&fd.pic, published, k as u32);
				published = k as u32;
			}
		}
		if filter && rows > 0 {
			fd.filter_sb_row((rows - 1) * 8, &thr);
		}
		out.finish(std::mem::replace(&mut fd.pic, empty_picture(&out)));
	}
}

/// A placeholder for the picture moved out of a finished job.
fn empty_picture<P: Px>(f: &FramePic<P>) -> Picture<P> {
	let plane = || super::Plane {
		data: Pooled::default(),
		stride: 0,
		width: 0,
		height: 0,
		aligned_w: 0,
		aligned_h: 0,
	};
	Picture {
		planes: [plane(), plane(), plane()],
		width: f.width,
		height: f.height,
		ss_x: f.ss_x,
		ss_y: f.ss_y,
		bit_depth: f.bit_depth,
		key_frame: false,
		rgb: false,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The progress a reader waits for always covers the row it reads, and
	/// no less than the rows the loop filter can still change are excluded.
	#[test]
	fn needed_progress_covers_the_row() {
		for (w, h, ss_y) in [(64, 64, 1), (176, 144, 1), (1920, 1080, 1), (1280, 720, 0), (99, 61, 0)] {
			let pic = Picture::<u8>::shell(w, h, ss_y, ss_y, 8);
			let f = FramePic::new(&pic, true);
			for plane in 0..3 {
				let rows = f.geometry[plane].rows;
				for row in 0..rows {
					let v = f.need(plane, row);
					assert!(v >= 1 && v <= f.sb_rows);
					assert!(f.final_rows(plane, v) > row, "{w}x{h} plane {plane} row {row}");
					// Only rows at least 7 above the unfiltered edge count as final.
					if v < f.sb_rows {
						let sy = if plane == 0 { 0 } else { ss_y };
						assert!(row + 7 < (64 * v as usize) >> sy);
					}
				}
			}
		}
	}
}
