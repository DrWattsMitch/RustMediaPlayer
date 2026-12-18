//! Closed captions as a subtitle stream: wraps a demuxer and adds an
//! `eia_608` stream (plus `eia_708` when there is DTVCC data) whose
//! packets are the `cc_data` the video packets carry, in presentation
//! order. FFmpeg gets the same packets from the `movie` source's
//! `[out+subcc]` output (`ffmpeg -f lavfi -i movie=in.ts[out+subcc]`);
//! here `rmp -extract_cc -i in.ts out.srt`, or
//! [`crate::io::Input::with_captions`].
//!
//! The caption data sits in the video packets in decode order. Packets
//! are reordered by pts through a window as deep as the largest H.264
//! reorder depth (16), which is what the decoder's output order gives
//! FFmpeg.

use std::collections::VecDeque;

use crate::codecs::captions::{CaptionDecoder, CaptionSource, ass_to_subrip};
use crate::core::{
	CodecId, Decoder, Demuxer, Frame, HdrMetadata, Metadata, Packet, Parameters, State, Stream,
	StreamId, StreamKind, StreamSet, SubtitleFormat, Time,
};
use crate::message::Result;

/// Pictures held back to put caption data in presentation order.
const REORDER: usize = 16;
/// Video packets read at open to see which caption kinds are present.
const PROBE_PACKETS: usize = 600;

pub struct CaptionDemuxer {
	inner: Box<dyn Demuxer>,
	streams: StreamSet,
	video: StreamId,
	source: CaptionSource,
	/// The caption streams added (608, then 708).
	ids: Vec<StreamId>,
	/// Text mode: the decoder of each caption stream (added, or an
	/// `eia_608` track of the input), whose cues go out as SubRip.
	decoders: Vec<(StreamId, CaptionDecoder, State)>,
	/// Packets read while probing, not yet returned.
	pending: VecDeque<Packet>,
	/// Caption data waiting for its turn in presentation order.
	reorder: Vec<(Time, Vec<u8>)>,
	out: VecDeque<Packet>,
}

impl CaptionDemuxer {
	/// Wraps `inner`. Its first H.264, HEVC or MPEG-2 video stream is
	/// scanned for captions; without any, the result only passes `inner`'s
	/// packets through.
	pub fn new(inner: Box<dyn Demuxer>) -> Result<Self> {
		Self::open(inner, false)
	}

	/// Like [`Self::new`], with the captions already decoded: the added
	/// streams are `subrip`, one packet a cue (what `rmp -extract_cc`
	/// writes to `.srt`, `.vtt` or Matroska).
	pub fn decoded(inner: Box<dyn Demuxer>) -> Result<Self> {
		Self::open(inner, true)
	}

	fn open(mut inner: Box<dyn Demuxer>, text: bool) -> Result<Self> {
		let mut streams = inner.streams().clone();
		let mut decoders = Vec::new();
		if text {
			// Caption tracks the container already has (MP4 `c608`).
			for s in &mut streams.streams {
				if let Some(decoder) = CaptionDecoder::for_id(&s.parameters.codec.id) {
					s.parameters = parameters("subrip");
					let state = decoder.create_state(&s.parameters);
					decoders.push((s.id, decoder, state));
				}
			}
		}
		let found = streams.iter().find_map(|s| {
			let source = (s.kind == StreamKind::Video)
				.then(|| CaptionSource::for_stream(&s.parameters.codec.id, &s.parameters.extradata))??;
			Some((s.clone(), source))
		});
		let mut pending = VecDeque::new();
		let Some((video, source)) = found else {
			return Ok(Self {
				inner,
				streams,
				video: StreamId(usize::MAX),
				source: CaptionSource::Mpeg2,
				ids: Vec::new(),
				decoders,
				pending,
				reorder: Vec::new(),
				out: VecDeque::new(),
			});
		};
		let (mut has608, mut has708, mut seen) = (false, false, 0);
		while seen < PROBE_PACKETS && !(has608 && has708) {
			let Some(packet) = inner.read()? else { break };
			if packet.stream_id == video.id {
				seen += 1;
				for t in source.cc_data(&packet.data).chunks_exact(3) {
					let valid = t[0] & 4 != 0 && (t[1] & 0x7f != 0 || t[2] & 0x7f != 0);
					match t[0] & 3 {
						0 | 1 if valid => has608 = true,
						2 | 3 if t[0] & 4 != 0 => has708 = true,
						_ => {}
					}
				}
			}
			pending.push_back(packet);
		}
		let mut ids = Vec::new();
		let mut next = streams.iter().map(|s| s.id.0 + 1).max().unwrap_or(0);
		for (present, codec, title) in [(has608, "eia_608", "CC1"), (has708, "eia_708", "Service 1")] {
			if !present {
				continue;
			}
			let id = StreamId(next);
			next += 1;
			ids.push(id);
			let parameters = parameters(if text { "subrip" } else { codec });
			if text && let Some(decoder) = CaptionDecoder::for_id(codec) {
				let state = decoder.create_state(&parameters);
				decoders.push((id, decoder, state));
			}
			streams.streams.push(Stream {
				id,
				kind: StreamKind::Subtitle,
				time_base: video.time_base,
				duration: video.duration,
				parameters,
				metadata: Metadata { title: Some(title.into()), ..Metadata::default() },
			});
		}
		Ok(Self {
			inner,
			streams,
			video: video.id,
			source,
			ids,
			decoders,
			pending,
			reorder: Vec::new(),
			out: VecDeque::new(),
		})
	}

	/// The caption streams added (none when the video has no captions).
	pub fn caption_streams(&self) -> &[StreamId] {
		&self.ids
	}

	fn emit(&mut self, pts: Option<Time>, cc: Vec<u8>) -> Result<()> {
		for id in self.ids.clone() {
			let mut p = Packet::new(id, cc.clone());
			p.pts = pts;
			p.dts = pts;
			if let Some(p) = self.decode(p)? {
				self.out.push_back(p);
			}
		}
		Ok(())
	}

	/// In text mode, decodes a caption packet into SubRip packets (queued);
	/// returns the packet untouched otherwise.
	fn decode(&mut self, packet: Packet) -> Result<Option<Packet>> {
		let Some((id, decoder, state)) = self.decoders.iter_mut().find(|d| d.0 == packet.stream_id)
		else {
			return Ok(Some(packet));
		};
		let frames = decoder.decode(state, packet)?.value;
		self.out.extend(cues(*id, frames));
		Ok(None)
	}

	fn finish(&mut self) -> Result<()> {
		while !self.reorder.is_empty() {
			self.release_first()?;
		}
		for (id, decoder, state) in &mut self.decoders {
			let frames = decoder.flush(state)?.value;
			self.out.extend(cues(*id, frames));
		}
		Ok(())
	}

	/// Releases the earliest held picture's captions.
	fn release_first(&mut self) -> Result<()> {
		let Some(i) = (0..self.reorder.len()).min_by_key(|&i| self.reorder[i].0.ticks()) else {
			return Ok(());
		};
		let (pts, cc) = self.reorder.remove(i);
		self.emit(Some(pts), cc)
	}
}

fn parameters(codec: &str) -> Parameters {
	Parameters {
		codec: CodecId::new(codec),
		profile: None,
		bitrate: None,
		sample_rate: None,
		channels: None,
		width: None,
		height: None,
		pixel_format: None,
		extradata: Vec::new(),
		bits_per_sample: None,
		hdr: HdrMetadata::default(),
	}
}

/// Decoded cues as SubRip packets of stream `id`.
fn cues(id: StreamId, frames: Vec<Frame>) -> impl Iterator<Item = Packet> {
	frames.into_iter().filter_map(move |f| {
		let Frame::Subtitle(cue) = f else { return None };
		let markup = match cue.format {
			SubtitleFormat::Ass => ass_to_subrip(&cue.markup),
			_ => cue.text.clone(),
		};
		let mut p = Packet::new(id, markup.into_bytes());
		p.pts = cue.pts;
		p.dts = cue.pts;
		p.duration = cue.duration;
		Some(p)
	})
}

impl Demuxer for CaptionDemuxer {
	fn read(&mut self) -> Result<Option<Packet>> {
		loop {
			if let Some(p) = self.out.pop_front() {
				return Ok(Some(p));
			}
			let next = match self.pending.pop_front() {
				Some(p) => Some(p),
				None => self.inner.read()?,
			};
			let Some(packet) = next else {
				self.finish()?;
				return Ok(self.out.pop_front());
			};
			if packet.stream_id == self.video && !self.ids.is_empty() {
				let cc = self.source.cc_data(&packet.data);
				if !cc.is_empty() {
					match packet.pts {
						Some(pts) => {
							self.reorder.push((pts, cc));
							if self.reorder.len() > REORDER {
								self.release_first()?;
							}
						}
						None => self.emit(None, cc)?,
					}
				}
			}
			// A caption track's packets come back as cues (queued above).
			if let Some(p) = self.decode(packet)? {
				return Ok(Some(p));
			}
		}
	}

	fn seek(&mut self, time: f64) -> Result<()> {
		self.inner.seek(time)?;
		self.pending.clear();
		self.reorder.clear();
		self.out.clear();
		for (_, decoder, state) in &mut self.decoders {
			*state = decoder.create_state(&parameters("subrip"));
		}
		Ok(())
	}

	fn duration(&self) -> Time {
		self.inner.duration()
	}

	fn metadata(&self) -> &Metadata {
		self.inner.metadata()
	}

	fn streams(&self) -> &StreamSet {
		&self.streams
	}
}

#[cfg(test)]
mod tests {
	use crate::core::Demuxer;
	use crate::io::Input;

	fn fixture(name: &str) -> String {
		format!("{}/tests/fixtures/captions/{name}", env!("CARGO_MANIFEST_DIR"))
	}

	/// The cues of each added subtitle stream, as SRT-like text.
	fn srt_of(input: Input) -> Vec<String> {
		let mut input = input;
		let subs: Vec<_> = input
			.streams()
			.iter()
			.filter(|s| s.kind == crate::core::StreamKind::Subtitle)
			.map(|s| s.id)
			.collect();
		let mut out = vec![String::new(); subs.len()];
		let mut n = vec![0; subs.len()];
		let ms = |t: crate::core::Time| (t.as_seconds() * 1000.0).round() as u64;
		let stamp = |m: u64| {
			format!("{:02}:{:02}:{:02},{:03}", m / 3_600_000, m / 60_000 % 60, m / 1000 % 60, m % 1000)
		};
		while let Some(p) = input.read().unwrap() {
			let Some(i) = subs.iter().position(|&id| id == p.stream_id) else { continue };
			let (start, len) = (p.pts.map(ms).unwrap(), p.duration.map(ms).unwrap());
			n[i] += 1;
			out[i] += &format!(
				"{}\n{} --> {}\n{}\n\n",
				n[i],
				stamp(start),
				stamp(start + len),
				String::from_utf8(p.data).unwrap()
			);
		}
		out
	}

	#[test]
	fn sei_captions_match_ffmpeg_and_decode_708() {
		let input =
			Input::open(fixture("h264_a53_bframes.mp4")).unwrap().with_decoded_captions().unwrap();
		let srt = srt_of(input);
		assert_eq!(srt.len(), 2, "eia_608 and eia_708 streams");
		let reference = std::fs::read_to_string(fixture("h264_a53_bframes.ffmpeg.srt")).unwrap();
		// FFmpeg rounds the cue end down (`end_display_time` in whole ms).
		let norm = |s: &str| s.replace(",667\n", ",666\n").replace(",134\n", ",133\n");
		assert_eq!(norm(&srt[0]).trim_end(), norm(&reference).trim_end());
		assert_eq!(
			srt[1],
			"1\n00:00:00,333 --> 00:00:04,000\nDigital one\nline two\n\n\
			 2\n00:00:04,000 --> 00:00:06,667\nNext \u{e9}t\u{e9}\n\n"
		);
	}

	#[test]
	fn mp4_c608_track_matches_ffmpeg() {
		let input = Input::open(fixture("c608.mov")).unwrap().with_decoded_captions().unwrap();
		let srt = srt_of(input);
		let reference = std::fs::read_to_string(fixture("c608.ffmpeg.srt")).unwrap();
		let norm = |s: &str| s.replace(",667\n", ",666\n").replace(",134\n", ",133\n");
		assert_eq!(norm(&srt[0]).trim_end(), norm(&reference).trim_end());
	}

	#[test]
	fn raw_mode_adds_eia_608_streams_in_presentation_order() {
		let mut input = Input::open(fixture("h264_a53_bframes.mp4")).unwrap().with_captions().unwrap();
		let ids: Vec<_> = input
			.streams()
			.iter()
			.filter(|s| s.parameters.codec.id.starts_with("eia_"))
			.map(|s| (s.id, s.parameters.codec.id.clone()))
			.collect();
		assert_eq!(ids.iter().map(|(_, c)| c.as_str()).collect::<Vec<_>>(), ["eia_608", "eia_708"]);
		let mut last = None;
		let mut count = 0;
		while let Some(p) = input.read().unwrap() {
			if p.stream_id == ids[0].0 {
				let pts = p.pts.unwrap().ticks();
				assert!(last.is_none_or(|l| pts > l), "captions out of order");
				last = Some(pts);
				count += 1;
			}
		}
		assert_eq!(count, 330);
	}

	#[test]
	fn video_without_captions_passes_through() {
		let path = format!("{}/tests/fixtures/mp4/h264_bframes_aac.mp4", env!("CARGO_MANIFEST_DIR"));
		let plain = Input::open(&path).unwrap();
		let n = plain.streams().iter().count();
		let input = Input::open(&path).unwrap().with_captions().unwrap();
		assert_eq!(input.streams().iter().count(), n);
	}
}
