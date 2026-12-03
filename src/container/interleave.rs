//! DTS-ordered packet interleaving (FFmpeg's `av_interleaved_write_frame`
//! with `ff_interleave_packet_per_dts`).
//!
//! Muxers write packets in the order they receive them. When streams reach
//! the muxer with different delays (a frame-threaded decoder returns its
//! pictures `threads - 1` packets late, an encoder holds a lookahead), that
//! order depends on those delays, and so do the output bytes. The
//! [`Interleaver`] buffers packets per stream and releases them in
//! decode-time order, so the file depends only on each stream's packets.
//!
//! Rules (FFmpeg's):
//!
//! * A packet leaves once every interleaved stream has a packet buffered;
//!   the earliest head goes first (exact rational comparison across time
//!   bases, like `av_compare_ts`), ties by stream index (the order streams
//!   were added).
//! * A stream that has nothing buffered holds the others back for at most
//!   [`MAX_INTERLEAVE_DELTA`] of media time (FFmpeg's `max_interleave_delta`,
//!   10 s). That keeps memory bounded for sparse streams (subtitles) and
//!   streams that end early.
//! * [`Interleaver::flush`] releases everything left, in the same order.
//!
//! The output order is a merge of the per-stream sequences, so it does not
//! depend on how the streams' packets arrived relative to each other. The
//! one exception is the delta rule: it only fires when one stream lags the
//! others by more than 10 s of media time, far more than any codec delay.
//!
//! Each stream's own packet order is never changed.

use std::collections::VecDeque;

use crate::core::{
	Packet, StreamId, StreamKind,
	time::{Time, TimeBase},
};

/// How far (in media time) buffered packets may run ahead of a stream that
/// has nothing buffered before they are written anyway: FFmpeg's default
/// `max_interleave_delta` of 10 seconds.
pub const MAX_INTERLEAVE_DELTA: Time = Time::new(10, TimeBase::new(1, 1));

struct Lane {
	id: StreamId,
	/// Streams of kind `Other` (data, attachments) never hold others back.
	interleaved: bool,
	queue: VecDeque<(Time, Packet)>,
	/// Sort key of the last packet pushed, for packets without timestamps
	/// and to keep the keys monotonic.
	last: Option<Time>,
}

/// Buffers packets and hands them back in DTS order. See the module docs.
pub struct Interleaver {
	lanes: Vec<Lane>,
	max_delta: Option<Time>,
	buffered: usize,
}

impl Default for Interleaver {
	fn default() -> Self {
		Self::new()
	}
}

impl Interleaver {
	pub fn new() -> Self {
		Self { lanes: Vec::new(), max_delta: Some(MAX_INTERLEAVE_DELTA), buffered: 0 }
	}

	/// Sets the most a missing stream may hold the others back, in media
	/// time; `None` waits for every stream however long it takes.
	pub fn set_max_delta(&mut self, delta: Option<Time>) {
		self.max_delta = delta;
	}

	/// Declares an output stream. Streams are ordered (for ties) as added.
	/// Adding a stream twice changes nothing.
	pub fn add_stream(&mut self, id: StreamId, kind: StreamKind) {
		if self.lane(id).is_none() {
			let interleaved = kind != StreamKind::Other;
			self.lanes.push(Lane { id, interleaved, queue: VecDeque::new(), last: None });
		}
	}

	/// Packets held back.
	pub fn len(&self) -> usize {
		self.buffered
	}

	pub fn is_empty(&self) -> bool {
		self.buffered == 0
	}

	fn lane(&self, id: StreamId) -> Option<usize> {
		self.lanes.iter().position(|l| l.id == id)
	}

	/// Buffers a packet. A packet of a stream that was never added starts
	/// a new stream (after the others for ties).
	pub fn push(&mut self, packet: Packet) {
		let index = match self.lane(packet.stream_id) {
			Some(i) => i,
			None => {
				self.add_stream(packet.stream_id, StreamKind::Video);
				self.lanes.len() - 1
			}
		};
		let lane = &mut self.lanes[index];
		// The decode time; else the presentation time (the H.264 encoder
		// leaves the DTS to the muxer when it reorders); else the stream's
		// previous key. Keys never go backwards within a stream, so
		// reordered presentation times stand in for a DTS.
		let key = match (packet.dts.or(packet.pts), lane.last) {
			(Some(t), Some(last)) if before(t, last) => last,
			(Some(t), _) => t,
			(None, Some(last)) => last,
			(None, None) => Time::zero(TimeBase::new(1, 1)),
		};
		lane.last = Some(key);
		lane.queue.push_back((key, packet));
		self.buffered += 1;
	}

	/// The next packet that may be written now, if any.
	pub fn pop(&mut self) -> Option<Packet> {
		self.next(false)
	}

	/// The next packet in order, ignoring streams with nothing buffered
	/// (at the end of the output).
	pub fn flush(&mut self) -> Option<Packet> {
		self.next(true)
	}

	fn next(&mut self, flush: bool) -> Option<Packet> {
		let top = self.top()?;
		if !flush && !self.ready(top) {
			return None;
		}
		self.buffered -= 1;
		self.lanes[top].queue.pop_front().map(|(_, p)| p)
	}

	/// The lane whose head comes first: earliest key, then lowest index.
	fn top(&self) -> Option<usize> {
		let mut best: Option<(usize, Time)> = None;
		for (i, lane) in self.lanes.iter().enumerate() {
			if let Some(&(key, _)) = lane.queue.front() {
				if best.is_none_or(|(_, b)| before(key, b)) {
					best = Some((i, key));
				}
			}
		}
		best.map(|(i, _)| i)
	}

	fn ready(&self, top: usize) -> bool {
		let waiting = self.lanes.iter().any(|l| l.interleaved && l.queue.is_empty());
		if !waiting {
			return true;
		}
		let Some(max) = self.max_delta else { return false };
		let Some(&(head, _)) = self.lanes[top].queue.front() else { return false };
		// How far the newest buffered packet of any stream is past the head.
		self.lanes.iter().filter_map(|l| l.queue.back()).any(|&(last, _)| exceeds(last, head, max))
	}
}

/// `a * a.num / a.den` scaled by `scale`, saturating (exact for any real
/// timestamp: ticks below 2^64 / 2^32 are far beyond any stream length).
fn scaled(t: Time, scale: u128) -> u128 {
	u128::from(t.ticks()).saturating_mul(u128::from(t.base().num)).saturating_mul(scale)
}

/// `a < b` across time bases (`av_compare_ts(a, b) < 0`).
fn before(a: Time, b: Time) -> bool {
	scaled(a, u128::from(b.base().den)) < scaled(b, u128::from(a.base().den))
}

/// `a - b > delta` across time bases.
fn exceeds(a: Time, b: Time, delta: Time) -> bool {
	let (ad, bd, dd) =
		(u128::from(a.base().den), u128::from(b.base().den), u128::from(delta.base().den));
	let lhs = scaled(a, bd.saturating_mul(dd));
	let rhs = scaled(b, ad.saturating_mul(dd)).saturating_add(scaled(delta, ad.saturating_mul(bd)));
	lhs > rhs
}

#[cfg(test)]
mod tests {
	use super::*;

	fn packet(stream: usize, dts: u64, base: TimeBase) -> Packet {
		let mut p = Packet::new(StreamId(stream), vec![stream as u8, dts as u8]);
		p.dts = Some(Time::new(dts, base));
		p.pts = p.dts;
		p
	}

	fn order(arrivals: &[Packet]) -> Vec<(usize, u64)> {
		let mut q = Interleaver::new();
		q.add_stream(StreamId(0), StreamKind::Video);
		q.add_stream(StreamId(1), StreamKind::Audio);
		let mut out = Vec::new();
		for p in arrivals {
			q.push(p.clone());
			while let Some(p) = q.pop() {
				out.push((p.stream_id.0, p.dts.unwrap().ticks()));
			}
		}
		while let Some(p) = q.flush() {
			out.push((p.stream_id.0, p.dts.unwrap().ticks()));
		}
		out
	}

	const VIDEO: TimeBase = TimeBase::new(1, 30);
	const AUDIO: TimeBase = TimeBase::new(1, 48000);

	fn streams() -> (Vec<Packet>, Vec<Packet>) {
		let video = (0..30).map(|i| packet(0, i, VIDEO)).collect();
		let audio = (0..24).map(|i| packet(1, i * 1024 * 3 / 2, AUDIO)).collect();
		(video, audio)
	}

	/// Merges two streams with `video_delay` video packets held back,
	/// as a frame-threaded decoder does.
	fn arrive(video: &[Packet], audio: &[Packet], video_delay: usize) -> Vec<Packet> {
		let mut all: Vec<(f64, usize, Packet)> = Vec::new();
		for (i, p) in video.iter().enumerate() {
			let late = video.get(i + video_delay).unwrap_or(video.last().unwrap());
			all.push((late.dts.unwrap().as_seconds() + 1e-9, 0, p.clone()));
		}
		for p in audio {
			all.push((p.dts.unwrap().as_seconds(), 1, p.clone()));
		}
		all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
		all.into_iter().map(|(_, _, p)| p).collect()
	}

	#[test]
	fn order_does_not_depend_on_arrival() {
		let (video, audio) = streams();
		let reference = order(&arrive(&video, &audio, 0));
		for delay in [1, 2, 7, 15] {
			assert_eq!(order(&arrive(&video, &audio, delay)), reference, "delay {delay}");
		}
		// All of one stream first, then the other.
		let mut serial = audio.clone();
		serial.extend(video.iter().cloned());
		assert_eq!(order(&serial), reference);
		// And sorted by time, ties to the first stream.
		let mut sorted = reference.clone();
		sorted.sort_by(|a, b| {
			let t = |&(s, d): &(usize, u64)| Time::new(d, if s == 0 { VIDEO } else { AUDIO });
			let (x, y) = (t(a), t(b));
			if before(x, y) {
				std::cmp::Ordering::Less
			} else if before(y, x) {
				std::cmp::Ordering::Greater
			} else {
				a.0.cmp(&b.0)
			}
		});
		assert_eq!(reference, sorted);
		assert_eq!(reference.len(), 54);
	}

	#[test]
	fn keeps_each_streams_order_and_fills_missing_keys() {
		let mut q = Interleaver::new();
		q.add_stream(StreamId(0), StreamKind::Video);
		// Reordered presentation times without DTS (B pictures).
		for (i, pts) in [0u64, 3, 1, 2, 6, 4, 5].into_iter().enumerate() {
			let mut p = Packet::new(StreamId(0), vec![i as u8]);
			p.pts = Some(Time::new(pts, VIDEO));
			q.push(p);
		}
		q.push(Packet::new(StreamId(0), vec![7]));
		let mut out = Vec::new();
		while let Some(p) = q.pop() {
			out.push(p.data[0]);
		}
		assert_eq!(out, [0, 1, 2, 3, 4, 5, 6, 7]);
		assert!(q.is_empty());
	}

	#[test]
	fn missing_stream_holds_back_at_most_the_delta() {
		let mut q = Interleaver::new();
		q.add_stream(StreamId(0), StreamKind::Video);
		q.add_stream(StreamId(1), StreamKind::Subtitle);
		for i in 0..300 {
			q.push(packet(0, i, VIDEO));
		}
		// 300 frames = 10 s: not more than the delta yet.
		assert!(q.pop().is_none());
		q.push(packet(0, 300, VIDEO));
		assert!(q.pop().is_none());
		q.push(packet(0, 301, VIDEO));
		// 301 frames ahead of the head: past the delta, one packet goes.
		assert_eq!(q.pop().unwrap().dts.unwrap().ticks(), 0);
		assert!(q.pop().is_none());

		let mut q = Interleaver::new();
		q.set_max_delta(None);
		q.add_stream(StreamId(0), StreamKind::Video);
		q.add_stream(StreamId(1), StreamKind::Audio);
		for i in 0..1000 {
			q.push(packet(0, i, VIDEO));
		}
		assert!(q.pop().is_none());
		assert_eq!(q.len(), 1000);
		assert_eq!(q.flush().unwrap().dts.unwrap().ticks(), 0);
	}

	#[test]
	fn data_streams_do_not_wait() {
		let mut q = Interleaver::new();
		q.add_stream(StreamId(0), StreamKind::Video);
		q.add_stream(StreamId(1), StreamKind::Other);
		q.push(packet(0, 0, VIDEO));
		assert!(q.pop().is_some());
	}

	#[test]
	fn compares_across_time_bases() {
		let a = Time::new(1, TimeBase::new(1, 30));
		let b = Time::new(1600, TimeBase::new(1, 48000));
		let c = Time::new(1601, TimeBase::new(1, 48000));
		assert!(!before(a, b) && !before(b, a));
		assert!(before(b, c));
		assert!(exceeds(Time::new(11, TimeBase::new(1, 1)), Time::zero(VIDEO), MAX_INTERLEAVE_DELTA));
		assert!(!exceeds(Time::new(300, VIDEO), Time::zero(AUDIO), MAX_INTERLEAVE_DELTA));
	}
}
