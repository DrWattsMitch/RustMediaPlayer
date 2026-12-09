//! Display reordering for backends that return pictures in decode order.

/// Holds up to `depth` pictures and releases them smallest key first: the
/// H.264/HEVC "bumping" process with the stream's reorder depth. Keys are
/// picture order counts, or presentation timestamps for backends that
/// don't expose POCs (VideoToolbox).
#[derive(Debug)]
pub struct ReorderQueue<T> {
	depth: usize,
	/// Sorted by key; ties keep insertion order.
	held: Vec<(i64, T)>,
}

impl<T> ReorderQueue<T> {
	pub fn new(depth: usize) -> Self {
		Self { depth, held: Vec::new() }
	}

	pub fn depth(&self) -> usize {
		self.depth
	}

	pub fn set_depth(&mut self, depth: usize) {
		self.depth = depth;
	}

	pub fn len(&self) -> usize {
		self.held.len()
	}

	pub fn is_empty(&self) -> bool {
		self.held.is_empty()
	}

	/// Adds a picture and returns those that no later picture can precede.
	pub fn push(&mut self, key: i64, item: T) -> Vec<T> {
		let at = self.held.partition_point(|(k, _)| *k <= key);
		self.held.insert(at, (key, item));
		let mut out = Vec::new();
		while self.held.len() > self.depth {
			out.push(self.held.remove(0).1);
		}
		out
	}

	/// Releases everything, in order.
	pub fn drain(&mut self) -> Vec<T> {
		std::mem::take(&mut self.held).into_iter().map(|(_, t)| t).collect()
	}

	pub fn clear(&mut self) {
		self.held.clear();
	}
}
