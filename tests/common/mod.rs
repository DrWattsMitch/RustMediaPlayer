//! Helpers shared by integration tests.
#![allow(dead_code)]

use rmp::core::{Demuxer, Packet};
use rmp::io::MemoryIo;

pub fn fixture(path: &str) -> Vec<u8> {
	let full = format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), path);
	std::fs::read(&full).unwrap_or_else(|e| panic!("missing fixture {full}: {e}"))
}

pub fn memory(data: Vec<u8>) -> Box<MemoryIo> {
	Box::new(MemoryIo::from_vec(data))
}

pub fn read_all(demuxer: &mut dyn Demuxer) -> Vec<Packet> {
	let mut packets = Vec::new();
	while let Some(packet) = demuxer.read().expect("read packet") {
		packets.push(packet);
	}
	packets
}

/// Small deterministic PRNG (xorshift) so robustness tests are reproducible
/// without extra dependencies.
pub struct Rng(u64);

impl Rng {
	pub fn new(seed: u64) -> Self {
		Self(seed.max(1))
	}

	pub fn next(&mut self) -> u64 {
		let mut x = self.0;
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		self.0 = x;
		x
	}

	pub fn below(&mut self, n: usize) -> usize {
		(self.next() % n.max(1) as u64) as usize
	}
}

/// Payload of a WAV file's `data` chunk.
pub fn wav_data(wav: &[u8]) -> &[u8] {
	let mut at = 12;
	while at + 8 <= wav.len() {
		let size = u32::from_le_bytes(wav[at + 4..at + 8].try_into().unwrap()) as usize;
		if &wav[at..at + 4] == b"data" {
			return &wav[at + 8..(at + 8 + size).min(wav.len())];
		}
		at += 8 + size + (size & 1);
	}
	panic!("no data chunk")
}

/// Decodes every packet of the first stream with the resolver's decoder and
/// returns the concatenated frame bytes.
pub fn decode_all(demuxer: &mut dyn Demuxer) -> Vec<u8> {
	use rmp::core::{Frame, Resolver};
	let stream = demuxer.streams().streams[0].clone();
	let decoder = Resolver::new().decoder_for(&stream).expect("decoder");
	let mut state = decoder.create_state(&stream.parameters);
	let mut out = Vec::new();
	while let Some(packet) = demuxer.read().expect("read packet") {
		for frame in decoder.decode(&mut state, packet).expect("decode").value {
			match frame {
				Frame::Audio(a) => out.extend_from_slice(&a.data),
				Frame::Video(v) => out.extend_from_slice(&v.data()),
				Frame::Subtitle(s) => out.extend_from_slice(s.text.as_bytes()),
			}
		}
	}
	out
}

/// Checks the output of a reordering decoder (H.264, HEVC) under
/// `ErrorPolicy::Conceal` after packet `bad` (decoding order) was damaged.
///
/// `order` is, for each picture of the clean decode in display order, the
/// packet that started it and whether it is a resync point; `clean` is the
/// clean decode. The expectation is written from the policy's definition,
/// independently of its implementation: a picture is shown as decoded if
/// it came from a packet before `bad`, or if it is shown at or after the
/// first resync point that comes from a packet after `bad`. Every other
/// picture is a corrupt copy of the last picture shown as decoded, with
/// its own pts (and nothing before the first one). Returns how many were
/// concealed.
pub fn check_reorder_concealment(
	what: &str,
	order: &[(u64, bool)],
	clean: &[rmp::core::VideoFrame],
	out: &[rmp::core::VideoFrame],
	bad: u64,
) -> usize {
	assert_eq!(order.len(), clean.len(), "{what}");
	let resync = order.iter().position(|&(seq, r)| r && seq > bad).unwrap_or(order.len());
	let mut want = Vec::new();
	let mut last: Option<&rmp::core::VideoFrame> = None;
	for (i, (&(seq, _), frame)) in order.iter().zip(clean).enumerate() {
		if seq < bad || i >= resync {
			want.push((frame, false, frame.pts));
			last = Some(frame);
		} else if let Some(last) = last {
			want.push((last, true, frame.pts));
		}
	}
	assert_eq!(out.len(), want.len(), "{what}: frame count");
	for (i, (got, &(want, corrupt, pts))) in out.iter().zip(&want).enumerate() {
		assert_eq!(got.corrupt, corrupt, "{what}: frame {i} corrupt flag");
		assert!(got.data() == want.data(), "{what}: frame {i} content");
		assert_eq!(got.pts, pts, "{what}: frame {i} pts");
	}
	want.iter().filter(|w| w.1).count()
}
