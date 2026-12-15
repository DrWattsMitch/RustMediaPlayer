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

use std::collections::BTreeSet;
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
		self.fail(error, codec)?;
		Ok(self.conceal(pts))
	}

	/// Counts a failure: `Strict` returns `error`, `Conceal` logs it (once
	/// per loss) and starts resyncing.
	fn fail(&mut self, error: Message, codec: &str) -> Result<()> {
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
		Ok(())
	}

	fn conceal(&mut self, pts: Option<Time>) -> Vec<Frame> {
		self.conceal_one(pts).map(Frame::Video).into_iter().collect()
	}

	/// A corrupt copy of the last good picture with `pts` (none before the
	/// first good picture).
	fn conceal_one(&mut self, pts: Option<Time>) -> Option<VideoFrame> {
		let good = self.last_good.as_ref()?;
		let mut frame = good.clone();
		frame.pts = pts.or(good.pts);
		frame.keyframe = Keyframe::NonKey;
		frame.corrupt = true;
		self.stats.concealed += 1;
		Some(frame)
	}
}

/// [`Recovery`] for decoders that reorder pictures (H.264, HEVC).
///
/// Damage shows up in decoding order (a slice that fails, a lost slice or
/// reference picture), but pictures leave in display order, and with
/// B-frames a picture decoded after a damaged one can be shown before it.
/// So these decoders keep decoding every packet (their own block
/// concealment and POC / frame_num / DPB bookkeeping stay as they are) and
/// tag each picture they output with the packet that started it, whether it
/// is damaged, and whether it is a resync point (H.264 IDR or recovery
/// point; HEVC IDR, CRA, BLA). Under [`ErrorPolicy::Conceal`]:
///
/// * every picture decoded from the first damaged packet on is replaced by
///   a corrupt copy of the last good picture, with its own `pts`;
/// * until an undamaged resync point decoded after the damage is shown.
///   Pictures shown after it are output again. Those decoded after it but
///   shown before it (its leading pictures: HEVC RASL, H.264 open-GOP
///   B-frames after a recovery point) still predict from before it, so they
///   are replaced too. Damage in them is forgotten once the resync point is
///   shown: trailing pictures never predict from leading ones (H.265
///   8.3.2), and every leading picture precedes every trailing one in
///   decoding order, so it is the damage of packets up to the last one
///   shown.
///
/// One picture still comes out per picture the decoder outputs, in display
/// order, so frame count and timestamps survive B-frames. Nothing is
/// skipped ([`ErrorStats::skipped`] stays 0): packets during a loss are
/// decoded and their pictures replaced.
///
/// Contract: the decoder reports the damage of every packet up to `s` with
/// [`Self::damaged`] before it passes a picture of packet `s` to
/// [`Self::picture`].
#[derive(Debug, Clone, Default)]
pub struct ReorderRecovery {
	recovery: Recovery,
	/// Pictures of this packet and later ones are being replaced.
	span: Option<u64>,
	/// Damaged packets reported since the last resync point was shown.
	damage: BTreeSet<u64>,
	/// The latest packet any picture so far came from.
	shown: Option<u64>,
}

impl ReorderRecovery {
	pub fn new(policy: ErrorPolicy) -> Self {
		Self { recovery: Recovery::new(policy), ..Self::default() }
	}

	pub fn policy(&self) -> ErrorPolicy {
		self.recovery.policy()
	}

	pub fn set_policy(&mut self, policy: ErrorPolicy) {
		self.recovery.set_policy(policy);
	}

	/// Replacing pictures, or damage is waiting for its pictures.
	pub fn resyncing(&self) -> bool {
		self.span.is_some() || !self.damage.is_empty()
	}

	pub fn stats(&self) -> ErrorStats {
		self.recovery.stats()
	}

	/// After a seek, before packet `next`: pictures from `next` on are
	/// hidden until a resync point (which may be packet `next` itself), and
	/// nothing from before the seek is ever repeated.
	pub fn restart(&mut self, next: u64) {
		self.recovery.restart();
		self.damage.clear();
		self.span = Some(next);
	}

	/// Packet `seq` is damaged (reported once per packet; repeats are
	/// ignored). `Strict` returns `error`.
	pub fn damaged(&mut self, seq: u64, error: Message, codec: &str) -> Result<()> {
		if !self.damage.insert(seq) {
			return Ok(());
		}
		self.recovery.fail(error, codec)
	}

	/// The next picture in display order, from packet `seq`: the picture
	/// itself, its concealed replacement, or nothing (a loss before the
	/// first good picture). `damaged` pictures not yet reported through
	/// [`Self::damaged`] are reported here.
	pub fn picture(
		&mut self,
		frame: VideoFrame,
		seq: u64,
		damaged: bool,
		resync: bool,
		codec: &str,
	) -> Result<Option<VideoFrame>> {
		if damaged {
			self.damaged(seq, Message::Codec("damaged picture"), codec)?;
		}
		self.shown = self.shown.max(Some(seq));
		if self.span.is_none() {
			self.span = self.damage.range(..=seq).next().copied();
		}
		let good = match self.span {
			None => true,
			Some(from) if seq < from => true,
			// A resync point decoded after the damage (or the first packet
			// after a seek): the loss ends here.
			Some(_) if resync && !damaged && !self.damage.contains(&seq) => {
				self.span = None;
				let leading = self.shown.unwrap_or(seq).max(seq);
				self.damage = self.damage.split_off(&(leading + 1));
				if self.damage.is_empty() {
					self.recovery.resynced();
				}
				true
			}
			Some(_) => false,
		};
		if good {
			self.recovery.last_good = Some(frame.clone());
			return Ok(Some(frame));
		}
		Ok(self.recovery.conceal_one(frame.pts))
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

	fn pic(v: u8, pts: u64) -> VideoFrame {
		let Frame::Video(mut f) = frame(v) else { unreachable!() };
		f.pts = Some(Time::new(pts, crate::core::TimeBase::new(1, 25)));
		f
	}

	/// What `ReorderRecovery` makes of pictures given in display order as
	/// (packet, damaged, resync): `packet + 10` for each picture shown as
	/// decoded, the negated value of the picture repeated for a concealed
	/// one.
	fn replay(r: &mut ReorderRecovery, pictures: &[(u64, bool, bool)]) -> Vec<i32> {
		let mut out = Vec::new();
		for (i, &(seq, damaged, resync)) in pictures.iter().enumerate() {
			let frame = pic(seq as u8 + 10, i as u64);
			if let Some(f) = r.picture(frame, seq, damaged, resync, "test").unwrap() {
				assert_eq!(f.pts.unwrap().ticks(), i as u64, "pts kept");
				let v = i32::from(f.data().as_ref()[0]);
				out.push(if f.corrupt { -v } else { v });
			}
		}
		out
	}

	#[test]
	fn reordered_pictures_are_judged_by_the_packet_they_came_from() {
		// Decode order I0 P1 B2 B3 | I4 B5 P6; display I0 B2 B3 P1 | B5 I4 P6.
		// B5 is a leading picture of I4 (decoded after it, shown before).
		let mut r = ReorderRecovery::new(ErrorPolicy::Conceal);
		r.damaged(2, Message::Codec("bad"), "test").unwrap();
		r.damaged(5, Message::Codec("bad"), "test").unwrap();
		let display = [
			(0, false, true),
			(2, true, false),
			(3, false, false),
			(1, false, false),
			(5, false, false),
			(4, false, true),
			(6, false, false),
		];
		// B2 and B3 come after the damage: copies of I0. P1 was decoded
		// before it: shown, then repeated for the leading B5. From I4 on all
		// is well again: B5's damage doesn't outlive its resync point.
		assert_eq!(replay(&mut r, &display), [10, -10, -10, 11, -11, 14, 16]);
		assert_eq!(r.stats(), ErrorStats { errors: 2, skipped: 0, concealed: 3 });
		assert!(!r.resyncing());
	}

	#[test]
	fn damage_after_a_resync_point_starts_a_new_loss() {
		let mut r = ReorderRecovery::new(ErrorPolicy::Conceal);
		r.damaged(1, Message::Codec("bad"), "test").unwrap();
		// Packet 4 is damaged too, reported before the resync point (3) is
		// shown: it must still hide what follows it.
		r.damaged(4, Message::Codec("bad"), "test").unwrap();
		let display = [
			(0, false, true),
			(1, false, false),
			(3, false, true),
			(4, false, false),
			(5, false, false),
			(6, false, true),
		];
		assert_eq!(replay(&mut r, &display), [10, -10, 13, -13, -13, 16]);
		assert_eq!(r.stats().errors, 2);
	}

	#[test]
	fn a_damaged_resync_point_is_not_one() {
		let mut r = ReorderRecovery::new(ErrorPolicy::Conceal);
		r.damaged(1, Message::Codec("bad"), "test").unwrap();
		// Reported once per packet.
		r.damaged(1, Message::Codec("bad"), "test").unwrap();
		let display = [(0, false, true), (1, false, false), (2, true, true), (3, false, true)];
		assert_eq!(replay(&mut r, &display), [10, -10, -10, 13]);
		assert_eq!(r.stats().errors, 2);
	}

	#[test]
	fn after_a_restart_nothing_shows_until_a_resync_point() {
		let mut r = ReorderRecovery::new(ErrorPolicy::Conceal);
		assert_eq!(replay(&mut r, &[(0, false, true), (1, false, false)]), [10, 11]);
		r.restart(2);
		// Nothing from before the seek is repeated; packet 2 itself may be
		// the resync point.
		let display = [(3, false, false), (2, false, true), (4, false, false)];
		assert_eq!(replay(&mut r, &display), [12, 14]);
		r.restart(5);
		assert_eq!(replay(&mut r, &[(5, false, false), (6, false, true)]), [16]);
	}

	#[test]
	fn reorder_strict_returns_the_error() {
		let mut r = ReorderRecovery::new(ErrorPolicy::Strict);
		assert!(r.damaged(3, Message::Codec("bad"), "test").is_err());
		let mut r = ReorderRecovery::new(ErrorPolicy::Strict);
		assert!(r.picture(pic(1, 0), 0, true, false, "test").is_err());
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
