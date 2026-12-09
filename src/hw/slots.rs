//! Fixed pools of decoder surfaces (FFmpeg's `AVHWFramesContext` with
//! `initial_pool_size`).
//!
//! The slice-level APIs decode into a set of surfaces fixed when the
//! decoder is created (a VA context's render targets, a D3D11 texture
//! array, a Vulkan DPB image array). A [`Slot`] names one of them. The
//! front end holds a slot while the picture is a reference or waits for
//! output, and every [`GpuFrame`](super::GpuFrame) made from it holds a
//! clone, so a surface is only reused once nobody can still read it.

use std::sync::Arc;

#[derive(Debug)]
struct SlotInner {
	index: u32,
}

/// A surface of a [`SlotPool`]. Clones share it; the surface is free again
/// when the pool's own reference is the only one left.
#[derive(Debug, Clone)]
pub struct Slot(Arc<SlotInner>);

impl Slot {
	/// Index of the surface in the backend's array.
	pub fn index(&self) -> u32 {
		self.0.index
	}

	pub fn same(&self, other: &Slot) -> bool {
		Arc::ptr_eq(&self.0, &other.0)
	}
}

/// `len` surfaces, indexed `0..len`.
#[derive(Debug)]
pub struct SlotPool {
	slots: Vec<Slot>,
	next: usize,
}

impl SlotPool {
	pub fn new(len: usize) -> Self {
		let len = u32::try_from(len).unwrap_or(u32::MAX);
		Self { slots: (0..len).map(|index| Slot(Arc::new(SlotInner { index }))).collect(), next: 0 }
	}

	pub fn len(&self) -> usize {
		self.slots.len()
	}

	pub fn is_empty(&self) -> bool {
		self.slots.is_empty()
	}

	/// A surface nothing else holds, or `None` if all are in use. Hands out
	/// surfaces round-robin, so a just-freed surface is not rewritten while
	/// a renderer may still be sampling a copy of its handle.
	pub fn acquire(&mut self) -> Option<Slot> {
		let n = self.slots.len();
		for k in 0..n {
			let i = (self.next + k) % n;
			// Only this pool hands out clones, and it is `&mut`, so a count
			// of 1 cannot grow behind our back.
			if Arc::strong_count(&self.slots[i].0) == 1 {
				self.next = (i + 1) % n;
				return Some(self.slots[i].clone());
			}
		}
		None
	}

	/// Surfaces currently held outside the pool.
	pub fn in_use(&self) -> usize {
		self.slots.iter().filter(|s| Arc::strong_count(&s.0) > 1).count()
	}
}
