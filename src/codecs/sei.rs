//! The H.264 / HEVC SEI messages RMP exports (FFmpeg `h2645_sei.c`).
//!
//! Both standards share `sei_message()` framing (H.264 §7.3.2.3.1,
//! H.265 §7.3.5) and the syntax of the HDR payloads:
//! `mastering_display_colour_volume` (payload type 137; H.264 D.1.29,
//! H.265 D.2.28) and `content_light_level_info` (144; H.264 D.1.31,
//! H.265 D.2.35). [`HdrSei`] applies their persistence rules for both
//! decoders.

use crate::core::{ContentLight, HdrMetadata, MasteringDisplay};

/// `mastering_display_colour_volume`.
/// Recovery point (H.264 D.1.8 / H.265 D.2.8): random access at a picture
/// that isn't IDR; `recovery_frame_cnt` (ue) comes first.
pub const RECOVERY_POINT: u32 = 6;
pub const MASTERING_DISPLAY_COLOUR_VOLUME: u32 = 137;
/// `content_light_level_info`.
pub const CONTENT_LIGHT_LEVEL_INFO: u32 = 144;

/// Reads one `ff_byte` run-length value (`payloadType` / `payloadSize`).
fn ff_coded(rbsp: &[u8], at: &mut usize) -> Option<usize> {
	let mut value = 0usize;
	loop {
		let b = *rbsp.get(*at)?;
		*at += 1;
		value = value.checked_add(usize::from(b))?;
		if b != 0xFF {
			return Some(value);
		}
	}
}

/// Calls `f(payload_type, payload)` for each message of an SEI RBSP (the
/// NAL payload after its header, emulation prevention removed), up to the
/// trailing bits. A truncated message ends the walk, as in FFmpeg.
pub fn for_each_message(rbsp: &[u8], mut f: impl FnMut(u32, &[u8])) {
	let mut at = 0;
	// more_rbsp_data(): something other than rbsp_trailing_bits is left.
	while rbsp.get(at..).is_some_and(|rest| match rest.iter().rposition(|&b| b != 0) {
		None => false,
		Some(last) => last > 0 || rest[0] != 0x80,
	}) {
		let Some(kind) = ff_coded(rbsp, &mut at) else { return };
		let Some(size) = ff_coded(rbsp, &mut at) else { return };
		let Some(payload) = at.checked_add(size).and_then(|end| rbsp.get(at..end)) else { return };
		f(u32::try_from(kind).unwrap_or(u32::MAX), payload);
		at += size;
	}
}

/// HDR metadata from SEI, with its persistence (FFmpeg's
/// `H2645SEIMasteringDisplay::present` / `H2645SEIContentLight::present`).
///
/// Both messages describe the coded video sequence (H.265 D.3.28 / D.3.35,
/// H.264 D.2.29 / D.2.31): they come with its first, IRAP/IDR access unit
/// and stay in effect until the next sequence starts. A sequence that
/// starts without them has none (FFmpeg decrements `present` at each
/// IRAP with NoRaslOutputFlag, so the metadata lasts exactly one sequence).
/// A message repeated mid-sequence replaces the one in effect.
#[derive(Debug, Clone, Default)]
pub struct HdrSei {
	/// In effect for the current coded video sequence.
	active: HdrMetadata,
	/// Received in the current access unit, before its first slice.
	pending: HdrMetadata,
}

impl HdrSei {
	/// Records the HDR messages of one SEI RBSP. Malformed payloads (too
	/// short) are ignored.
	pub fn parse(&mut self, rbsp: &[u8]) {
		let pending = &mut self.pending;
		for_each_message(rbsp, |kind, payload| match kind {
			MASTERING_DISPLAY_COLOUR_VOLUME => {
				if let Some(m) = MasteringDisplay::from_st2086(payload) {
					pending.mastering_display = Some(m);
				}
			}
			CONTENT_LIGHT_LEVEL_INFO => {
				if let Some(c) = ContentLight::from_bytes(payload) {
					pending.content_light = Some(c);
				}
			}
			_ => {}
		});
	}

	/// Starts a picture: returns the metadata in effect for it.
	/// `new_sequence` is true for a picture that starts a coded video
	/// sequence (an IDR, or an HEVC IRAP with NoRaslOutputFlag).
	pub fn start_picture(&mut self, new_sequence: bool) -> HdrMetadata {
		if new_sequence {
			self.active = HdrMetadata::default();
		}
		self.active = std::mem::take(&mut self.pending).or(self.active);
		self.active
	}

	/// The metadata in effect now.
	pub fn active(&self) -> HdrMetadata {
		self.active
	}

	/// Forgets messages of an unfinished access unit (after a seek). The
	/// sequence's metadata is kept for a restart on a non-IDR random access
	/// point; the next IDR/IRAP replaces it anyway.
	pub fn reset(&mut self) {
		self.pending = HdrMetadata::default();
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn sei(messages: &[(u32, &[u8])]) -> Vec<u8> {
		let mut out = Vec::new();
		for &(kind, payload) in messages {
			for mut v in [kind as usize, payload.len()] {
				while v >= 255 {
					out.push(0xFF);
					v -= 255;
				}
				out.push(v as u8);
			}
			out.extend_from_slice(payload);
		}
		out.push(0x80);
		out
	}

	const CLL: [u8; 4] = [0x03, 0xE8, 0x01, 0x90];

	#[test]
	fn walks_messages_to_the_trailing_bits() {
		let mdcv = [7u8; 24];
		let big = [0u8; 300];
		let rbsp = sei(&[(5, &big), (137, &mdcv), (144, &CLL)]);
		let mut seen = Vec::new();
		for_each_message(&rbsp, |k, p| seen.push((k, p.len())));
		assert_eq!(seen, vec![(5, 300), (137, 24), (144, 4)]);
		// Truncated: the walk stops without reading past the end.
		let mut seen = 0;
		for_each_message(&rbsp[..rbsp.len() - 3], |_, _| seen += 1);
		assert_eq!(seen, 2);
		// Payload that itself ends in 0x80 followed by more messages.
		let rbsp = sei(&[(1, &[0x80]), (144, &CLL)]);
		let mut seen = Vec::new();
		for_each_message(&rbsp, |k, _| seen.push(k));
		assert_eq!(seen, vec![1, 144]);
	}

	#[test]
	fn persists_for_one_sequence() {
		let mut h = HdrSei::default();
		h.parse(&sei(&[(144, &CLL)]));
		let first = h.start_picture(true);
		assert_eq!(first.content_light.map(|c| c.max_cll), Some(1000));
		// Later pictures of the sequence keep it.
		assert_eq!(h.start_picture(false), first);
		// A mid-sequence repeat replaces it.
		h.parse(&sei(&[(144, &[0, 1, 0, 2])]));
		assert_eq!(h.start_picture(false).content_light.map(|c| c.max_fall), Some(2));
		// A new sequence without it has none.
		assert!(h.start_picture(true).is_empty());
		// Short payloads are ignored.
		h.parse(&sei(&[(137, &[1, 2, 3])]));
		assert!(h.start_picture(false).is_empty());
	}
}
