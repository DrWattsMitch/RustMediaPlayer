//! What a video decoder does with a packet it cannot decode (FFmpeg's
//! `-err_detect` / `-xerror` and `error_concealment`, reduced to the part a
//! player needs).
//!
//! * [`ErrorPolicy::Strict`]: the error is returned, as before.
//! * [`ErrorPolicy::Conceal`] (the default): the decoder drops its
//!   references and stops decoding until the next key frame. Every packet it
//!   can't use in the meantime (the bad one and the ones that would have
//!   predicted from it) still yields a picture: a copy of the last picture it
//!   did decode, with the packet's timestamp and [`VideoFrame::corrupt`] set.
//!   Frame count and timing are kept, so audio/video sync survives; a stream
//!   that goes wrong before its first picture yields nothing until a key
//!   frame arrives.
//!
//! Concealment is per frame, not per block: VP9 and AV1 predict across the
//! whole picture, so once one is lost every later inter frame is wrong in
//! ways a block-level patch can't bound. Repeating the last good picture
//! until a key frame is FFmpeg's behaviour for these codecs too (libvpx and
//! libdav1d drop the frame and the player repeats the previous one).
//!
//! [`default_error_policy`] mirrors [`super::threading::default_threads`]:
//! [`with_default_error_policy`], then [`set_default_error_policy`], then
//! the `RMP_ERROR_POLICY` environment variable (`conceal` or `strict`).
//! The CLI's `-xerror` selects `Strict` for one transcode.

use std::sync::atomic::{AtomicU8, Ordering};

use crate::core::{Frame, Keyframe, Time, VideoFrame};
use crate::message::{Message, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ErrorPolicy {
	/// Conceal from the last good picture and resync at the next key frame.
	#[default]
	Conceal,
	/// Return the first decode error (FFmpeg `-xerror`).
	Strict,
}

impl ErrorPolicy {
	/// `conceal` or `strict` (FFmpeg's `explode` is accepted for `strict`).
	pub fn from_name(name: &str) -> Option<Self> {
		match name.trim().to_ascii_lowercase().as_str() {
			"conceal" => Some(Self::Conceal),
			"strict" | "explode" => Some(Self::Strict),
			_ => None,
		}
	}

	fn code(self) -> u8 {
		match self {
			Self::Conceal => 1,
			Self::Strict => 2,
		}
	}

	fn from_code(code: u8) -> Option<Self> {
		match code {
			1 => Some(Self::Conceal),
			2 => Some(Self::Strict),
			_ => None,
		}
	}
}

/// 0 = not set.
static DEFAULT_POLICY: AtomicU8 = AtomicU8::new(0);

std::thread_local! {
	static LOCAL_POLICY: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Sets what [`default_error_policy`] returns process-wide (`None` restores
/// the default).
pub fn set_default_error_policy(policy: Option<ErrorPolicy>) {
	DEFAULT_POLICY.store(policy.map_or(0, ErrorPolicy::code), Ordering::Relaxed);
}

/// Runs `f` with [`default_error_policy`] returning `policy` on this thread
/// (`None` leaves it unchanged), as [`super::threading::with_default_threads`]
/// does for thread counts.
pub fn with_default_error_policy<R>(policy: Option<ErrorPolicy>, f: impl FnOnce() -> R) -> R {
	struct Restore(u8);
	impl Drop for Restore {
		fn drop(&mut self) {
			LOCAL_POLICY.with(|c| c.set(self.0));
		}
	}
	let prev = LOCAL_POLICY.with(|c| c.get());
	let _restore = Restore(prev);
	if let Some(p) = policy {
		LOCAL_POLICY.with(|c| c.set(p.code()));
	}
	f()
}

/// The policy a decoder gets when its caller doesn't choose one.
pub fn default_error_policy() -> ErrorPolicy {
	if let Some(p) = ErrorPolicy::from_code(LOCAL_POLICY.with(|c| c.get())) {
		return p;
	}
	if let Some(p) = ErrorPolicy::from_code(DEFAULT_POLICY.load(Ordering::Relaxed)) {
		return p;
	}
	std::env::var("RMP_ERROR_POLICY")
		.ok()
		.and_then(|v| ErrorPolicy::from_name(&v))
		.unwrap_or_default()
}

/// Error counters of one decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ErrorStats {
	/// Packets that failed to decode.
	pub errors: u64,
	/// Packets skipped while waiting for a key frame (not counting the
	/// failed ones).
	pub skipped: u64,
	/// Concealed pictures returned (a copy of the last good one).
	pub concealed: u64,
}

/// Per-stream recovery state. A codec asks [`Self::admits`] before
/// decoding a packet, then reports the outcome with [`Self::decoded`] or
/// [`Self::failed`], and calls [`Self::resynced`] once a key frame decoded.
#[derive(Debug, Clone, Default)]
pub struct Recovery {
	policy: ErrorPolicy,
	/// The last picture the decoder reconstructed (cheap to clone: the
	/// samples are shared).
	last_good: Option<VideoFrame>,
	/// Waiting for a key frame.
	resyncing: bool,
	stats: ErrorStats,
}

impl Recovery {
	pub fn new(policy: ErrorPolicy) -> Self {
		Self { policy, ..Self::default() }
	}

	pub fn policy(&self) -> ErrorPolicy {
		self.policy
	}

	pub fn set_policy(&mut self, policy: ErrorPolicy) {
		self.policy = policy;
	}

	/// Waiting for a key frame.
	pub fn resyncing(&self) -> bool {
		self.resyncing
	}

	pub fn stats(&self) -> ErrorStats {
		self.stats
	}

	/// After a seek: nothing decoded before it may be shown, and decoding
	/// restarts at a key frame.
	pub fn restart(&mut self) {
		self.last_good = None;
		self.resyncing = true;
	}

	/// Whether to decode a packet (`key`: it starts with a key frame). With
	/// [`ErrorPolicy::Strict`] every packet is decoded.
	pub fn admits(&self, key: bool) -> bool {
		self.policy == ErrorPolicy::Strict || !self.resyncing || key
	}

	/// A key frame decoded: stop resyncing.
	pub fn resynced(&mut self) {
		self.resyncing = false;
	}

	/// Pictures the decoder produced; the last one becomes the concealment
	/// source.
	pub fn decoded(&mut self, frames: &[Frame]) {
		if let Some(Frame::Video(v)) = frames.iter().rev().find(|f| matches!(f, Frame::Video(_))) {
			self.last_good = Some(v.clone());
		}
	}

	/// A packet was not decoded because the stream is resyncing: its
	/// concealed picture, if there is a picture to repeat.
	pub fn skipped(&mut self, pts: Option<Time>) -> Vec<Frame> {
		self.stats.skipped += 1;
		self.conceal(pts)
	}

	/// A packet failed with `error`. `Strict` returns the error; `Conceal`
	/// starts resyncing and returns the packet's concealed picture. The
	/// caller must already have dropped the decoder's references.
	pub fn failed(&mut self, error: Message, pts: Option<Time>, codec: &str) -> Result<Vec<Frame>> {
		self.stats.errors += 1;
		if self.policy == ErrorPolicy::Strict {
			return Err(error);
		}
		if !self.resyncing {
			let error = error.to_string();
			let sep = if error.starts_with(codec) { "" } else { ": " };
			let codec = if sep.is_empty() { "" } else { codec };
			eprintln!("{codec}{sep}{error}; concealing until the next key frame");
		}
		self.resyncing = true;
		Ok(self.conceal(pts))
	}

	fn conceal(&mut self, pts: Option<Time>) -> Vec<Frame> {
		let Some(good) = &self.last_good else { return Vec::new() };
		let mut frame = good.clone();
		frame.pts = pts.or(good.pts);
		frame.keyframe = Keyframe::NonKey;
		frame.corrupt = true;
		self.stats.concealed += 1;
		vec![Frame::Video(frame)]
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::{Pixel, PixelFormat};

	fn frame(v: u8) -> Frame {
		let pixel = Pixel { depth: 8, format: PixelFormat::Gray };
		Frame::Video(VideoFrame::from_packed(vec![v; 4], 2, 2, pixel, Keyframe::Key, None))
	}

	#[test]
	fn conceals_from_the_last_good_picture_until_resync() {
		let mut r = Recovery::new(ErrorPolicy::Conceal);
		// Nothing decoded yet: nothing to repeat, but no error either.
		assert!(r.failed(Message::Codec("bad"), None, "test").unwrap().is_empty());
		assert!(r.resyncing() && !r.admits(false) && r.admits(true));
		r.resynced();
		r.decoded(&[frame(1), frame(7)]);
		let out = r.failed(Message::Codec("bad"), None, "test").unwrap();
		let [Frame::Video(v)] = out.as_slice() else { panic!("one concealed frame") };
		assert!(v.corrupt && v.keyframe == Keyframe::NonKey);
		assert_eq!(v.data().as_ref(), &[7; 4]);
		assert_eq!(r.skipped(None).len(), 1);
		assert_eq!(r.stats(), ErrorStats { errors: 2, skipped: 1, concealed: 2 });
		r.restart();
		assert!(r.skipped(None).is_empty());
	}

	#[test]
	fn strict_returns_the_error() {
		let mut r = Recovery::new(ErrorPolicy::Strict);
		r.decoded(&[frame(1)]);
		assert!(r.failed(Message::Codec("bad"), None, "test").is_err());
		assert!(r.admits(false));
	}

	#[test]
	fn policy_names_and_overrides() {
		assert_eq!(ErrorPolicy::from_name("Strict"), Some(ErrorPolicy::Strict));
		assert_eq!(ErrorPolicy::from_name("explode"), Some(ErrorPolicy::Strict));
		assert_eq!(ErrorPolicy::from_name("conceal"), Some(ErrorPolicy::Conceal));
		assert_eq!(ErrorPolicy::from_name("sometimes"), None);
		let inner = with_default_error_policy(Some(ErrorPolicy::Strict), default_error_policy);
		assert_eq!(inner, ErrorPolicy::Strict);
	}
}
