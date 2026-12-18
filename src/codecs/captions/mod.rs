//! Closed captions carried inside video: CEA-608 (line 21, FFmpeg's
//! `eia_608` / `cc_dec`) and CEA-708 (DTVCC).
//!
//! Captions travel as ATSC A/53 `cc_data` triplets (`cc_valid|cc_type`,
//! two data bytes) in H.264/HEVC SEI messages and MPEG-2 user data
//! ([`extract`]), or as MP4 `c608` tracks. [`crate::container::captions`]
//! pulls them out of the video packets into a subtitle stream of codec
//! `eia_608` (and `eia_708` when the stream has DTVCC data), whose packets
//! are those triplets in presentation order, as FFmpeg's `subcc` output
//! of the `movie` source; [`CaptionDecoder`] turns them into cues.
//!
//! * `eia_608` packets give ASS cues exactly as FFmpeg's `cc_dec` in its
//!   default buffered mode ([`cea608`]).
//! * `eia_708` packets give plain-text cues of caption service 1
//!   ([`cea708`]; FFmpeg has no CEA-708 decoder).

pub mod cea608;
pub mod cea708;
pub mod extract;

use crate::codecs::subtitle::markup::ass_to_text;
use crate::core::{
	CodecPrivate, CodecState, DecodeOut, Decoder, Frame, Packet, Parameters, State, SubtitleFormat,
	SubtitleFrame, SubtitleState, Time, TimeBase,
};
use crate::message::{Message, Result};

pub use cea608::Cea608;
pub use cea708::Cea708;
pub use extract::CaptionSource;

/// The caption codec of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionCodec {
	/// CEA-608, the first field seen (FFmpeg `data_field=auto`).
	Eia608,
	/// CEA-708 service 1.
	Eia708,
}

/// Decoder state ([`CodecPrivate::Captions`]).
#[derive(Debug, Clone)]
pub enum CaptionState {
	Cea608(Box<Cea608<Time>>),
	Cea708(Box<Cea708<Time>>),
}

/// [`Decoder`] for `eia_608` and `eia_708` streams.
#[derive(Debug, Clone)]
pub struct CaptionDecoder {
	codec: CaptionCodec,
}

impl CaptionDecoder {
	pub fn for_id(id: &str) -> Option<Self> {
		let codec = match id {
			"eia_608" | "c608" => CaptionCodec::Eia608,
			"eia_708" | "c708" => CaptionCodec::Eia708,
			_ => return None,
		};
		Some(Self { codec })
	}

	fn fresh(&self) -> CaptionState {
		match self.codec {
			CaptionCodec::Eia608 => CaptionState::Cea608(Box::default()),
			CaptionCodec::Eia708 => CaptionState::Cea708(Box::new(Cea708::new(1))),
		}
	}
}

/// `end - start`, converting `end` to `start`'s time base if needed.
fn length(start: Time, end: Time) -> Option<Time> {
	end.rescale(start.base())?.checked_sub(start)
}

fn ass_cue(start: Option<Time>, duration: Option<Time>, ass: String) -> SubtitleFrame {
	SubtitleFrame {
		pts: start,
		duration,
		text: ass_to_text(&ass, false),
		markup: ass,
		format: SubtitleFormat::Ass,
		ass: None,
		bitmaps: Vec::new(),
		canvas: None,
	}
}

fn text_cue(start: Option<Time>, duration: Option<Time>, text: String) -> SubtitleFrame {
	SubtitleFrame {
		pts: start,
		duration,
		markup: text.clone(),
		text,
		format: SubtitleFormat::Plain,
		ass: None,
		bitmaps: Vec::new(),
		canvas: None,
	}
}

impl Decoder for CaptionDecoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Subtitle(SubtitleState {
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: CodecPrivate::Captions(Box::new(self.fresh())),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Subtitle(st) = state else {
			return Err(Message::Codec("caption decoder requires a subtitle state"));
		};
		if !matches!(
			(&st.private, self.codec),
			(CodecPrivate::Captions(c), CaptionCodec::Eia608) if matches!(**c, CaptionState::Cea608(_))
		) && !matches!(
			(&st.private, self.codec),
			(CodecPrivate::Captions(c), CaptionCodec::Eia708) if matches!(**c, CaptionState::Cea708(_))
		) {
			st.private = CodecPrivate::Captions(Box::new(self.fresh()));
		}
		let CodecPrivate::Captions(caps) = &mut st.private else { unreachable!() };
		let atoms = extract::mp4_c608(&packet.data);
		let cc = atoms.as_deref().unwrap_or(&packet.data);
		let frames: Vec<SubtitleFrame> = match &mut **caps {
			CaptionState::Cea608(d) => d
				.decode(cc, packet.pts)
				.into_iter()
				.map(|e| {
					let duration = e.start.zip(e.end).and_then(|(s, t)| length(s, t));
					ass_cue(e.start, duration, e.ass)
				})
				.collect(),
			CaptionState::Cea708(d) => d
				.decode(cc, packet.pts)
				.into_iter()
				.map(|e| {
					let duration = e.start.zip(e.end).and_then(|(s, t)| length(s, t));
					text_cue(e.start, duration, e.text)
				})
				.collect(),
		};
		st.codec_state.last_pts = packet.pts;
		Ok(DecodeOut { value: frames.into_iter().map(Frame::Subtitle).collect() })
	}

	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		let State::Subtitle(st) = state else {
			return Err(Message::Codec("caption decoder requires a subtitle state"));
		};
		let CodecPrivate::Captions(caps) = &mut st.private else {
			return Ok(DecodeOut { value: Vec::new() });
		};
		let frame = match &mut **caps {
			CaptionState::Cea608(d) => d.flush().map(|e| {
				// FFmpeg: the last interval between changes, else 20 ms a byte.
				let interval = e.start.zip(e.end).and_then(|(s, prev)| length(prev, s));
				let duration = match (interval, e.start) {
					(Some(d), _) if d.ticks() > 0 => Some(d),
					(_, Some(s)) => {
						Time::new(e.ass.len() as u64 * 20, TimeBase::new(1, 1000)).rescale(s.base())
					}
					_ => None,
				};
				ass_cue(e.start, duration, e.ass)
			}),
			// A cue still showing at the end lasts until the last picture.
			CaptionState::Cea708(d) => d.flush().map(|e| {
				let duration = e.start.zip(st.codec_state.last_pts).and_then(|(s, t)| length(s, t));
				text_cue(e.start, duration, e.text)
			}),
		};
		Ok(DecodeOut { value: frame.into_iter().map(Frame::Subtitle).collect() })
	}
}

/// SubRip markup for a CEA-608 ASS event, as FFmpeg's `srt` encoder
/// writes it: `{\an7}` kept, `\pos` dropped, italics, underline and
/// colour as `<i>`, `<u>` and `<font color>`, rows on lines of their own.
pub fn ass_to_subrip(ass: &str) -> String {
	let mut out = String::new();
	let mut open: Vec<&'static str> = Vec::new();
	let close = |out: &mut String, open: &mut Vec<&'static str>, tag: &str| {
		if let Some(at) = open.iter().rposition(|t| *t == tag) {
			for t in open.drain(at..).rev() {
				out.push_str(&format!("</{t}>"));
			}
		}
	};
	let mut an7 = false;
	let mut rest = ass;
	while !rest.is_empty() {
		if let Some(block) = rest.strip_prefix('{').and_then(|r| r.split_once('}')) {
			let (tags, after) = block;
			for tag in tags.split('\\').filter(|t| !t.is_empty()) {
				match tag {
					"an7" => an7 = true,
					"i1" => {
						out.push_str("<i>");
						open.push("i");
					}
					"u1" => {
						out.push_str("<u>");
						open.push("u");
					}
					"i0" => close(&mut out, &mut open, "i"),
					"u0" => close(&mut out, &mut open, "u"),
					_ if tag.starts_with("c&H") => {
						close(&mut out, &mut open, "font");
						let bgr = u32::from_str_radix(tag.trim_start_matches("c&H").trim_end_matches('&'), 16)
							.unwrap_or(0xffffff);
						if bgr != 0xffffff {
							let rgb = ((bgr & 0xff) << 16) | (bgr & 0xff00) | (bgr >> 16);
							out.push_str(&format!("<font color=\"#{rgb:06x}\">"));
							open.push("font");
						}
					}
					_ => {}
				}
			}
			rest = after;
		} else if let Some(r) = rest.strip_prefix("\\N") {
			out.push('\n');
			rest = r;
		} else if let Some(r) = rest.strip_prefix("\\h") {
			out.push('\u{a0}');
			rest = r;
		} else {
			let c = rest.chars().next().unwrap_or_default();
			out.push(c);
			rest = &rest[c.len_utf8()..];
		}
	}
	for t in open.drain(..).rev() {
		out.push_str(&format!("</{t}>"));
	}
	if an7 { format!("{{\\an7}}{out}") } else { out }
}

#[cfg(test)]
mod tests {
	use super::cea608::tests::{chars, field1};
	use super::*;
	use crate::core::StreamId;

	fn params() -> Parameters {
		Parameters {
			codec: crate::core::CodecId::new("eia_608"),
			profile: None,
			bitrate: None,
			sample_rate: None,
			channels: None,
			width: None,
			height: None,
			pixel_format: None,
			extradata: Vec::new(),
			bits_per_sample: None,
			hdr: crate::core::HdrMetadata::default(),
		}
	}

	fn packet(data: Vec<u8>, ms: u64) -> Packet {
		let mut p = Packet::new(StreamId(0), data);
		p.pts = Some(Time::new(ms, TimeBase::new(1, 1000)));
		p
	}

	fn cues(out: DecodeOut) -> Vec<SubtitleFrame> {
		out
			.value
			.into_iter()
			.map(|f| match f {
				Frame::Subtitle(s) => s,
				_ => panic!(),
			})
			.collect()
	}

	#[test]
	fn eia_608_cues_carry_ass_and_timing() {
		let dec = CaptionDecoder::for_id("eia_608").unwrap();
		let mut st = dec.create_state(&params());
		let mut pairs = vec![(0x14, 0x20), (0x14, 0x70)];
		pairs.extend(chars("Hi there"));
		pairs.push((0x14, 0x2f));
		assert!(cues(dec.decode(&mut st, packet(field1(&pairs), 1000)).unwrap()).is_empty());
		let c = cues(dec.decode(&mut st, packet(field1(&[(0x14, 0x2c)]), 2500)).unwrap());
		assert_eq!(c.len(), 1);
		assert_eq!(c[0].text, "Hi there");
		assert_eq!(c[0].format, SubtitleFormat::Ass);
		assert_eq!((c[0].start_seconds(), c[0].end_seconds()), (1.0, 2.5));
	}

	#[test]
	fn subrip_markup_like_ffmpeg() {
		assert_eq!(
			ass_to_subrip(
				"{\\an7}{\\pos(38,172)}Pop-on caption\\N{\\an7}{\\pos(38,187)}{\\i1}second line"
			),
			"{\\an7}Pop-on caption\n<i>second line</i>"
		);
		assert_eq!(
			ass_to_subrip("{\\an7}{\\pos(1,2)}A{\\u1}{\\c&HFF0000&} u"),
			"{\\an7}A<u><font color=\"#0000ff\"> u</font></u>"
		);
	}

	#[test]
	fn eia_708_decodes_service_one() {
		use super::cea708::tests::{DEFINE_WINDOW_0, dtvcc};
		let dec = CaptionDecoder::for_id("eia_708").unwrap();
		let mut st = dec.create_state(&params());
		let mut s = DEFINE_WINDOW_0.to_vec();
		s.extend(b"Digital");
		assert!(cues(dec.decode(&mut st, packet(dtvcc(0, &s), 0)).unwrap()).is_empty());
		assert!(cues(dec.decode(&mut st, packet(vec![0xfa, 0, 0], 3000)).unwrap()).is_empty());
		let c = cues(dec.flush(&mut st).unwrap());
		assert_eq!((c[0].text.as_str(), c[0].end_seconds()), ("Digital", 3.0));
	}
}
