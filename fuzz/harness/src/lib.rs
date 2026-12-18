//! Fuzz harness for RMP: one entry point per demuxer, decoder and manifest
//! parser, shared by the `cargo fuzz` targets in `fuzz/fuzz_targets`, the
//! `replay` binary (runs saved inputs on stable Rust, no libFuzzer) and the
//! `seed-corpus` binary (builds starting corpora from `tests/fixtures`).
//!
//! Every function takes untrusted bytes and must return without panicking,
//! whatever they hold: RMP builds with `panic = "abort"`, so a panic in a
//! demuxer or decoder takes down the host application. Errors (`Err`) are
//! the correct answer to bad input and are ignored here.
//!
//! # Decoder input layout
//!
//! Decoder targets read a small header before the packets, so the fuzzer
//! controls the stream parameters and codec configuration too:
//!
//! ```text
//! u8      variant      picks the codec ID within the target (modulo)
//! u16 le  width        0 = unset (clamped to MAX_DIMENSION)
//! u16 le  height       0 = unset (clamped to MAX_DIMENSION)
//! u32 le  sample rate  0 = unset
//! u8      channels     0 = unset
//! u8      bits/sample  0 = unset
//! u16 le  n, then n bytes of extradata
//! then packets: u16 le n, then n bytes (a short tail is the last packet)
//! ```
//!
//! [`encode_decoder_input`] writes the same layout (used for seeds).

use rmp::container;
use rmp::core::{
	CodecId, Decoder, Demuxer, Frame, HdrMetadata, Packet, Parameters, Probe, Resolver, State,
	Stream, StreamId, StreamKind, Time, TimeBase,
};
use rmp::io::{Io, MemoryIo};

/// Packets read per demuxer run: enough to reach every structure in a
/// small input, few enough that one run stays fast.
const MAX_PACKETS: usize = 512;
/// Packets decoded per decoder run.
const MAX_DECODE_PACKETS: usize = 64;
/// Frame size cap for decoder targets. Real demuxers pass sizes straight
/// from the file, so oversized frames are covered by the demuxer and
/// pipeline targets; here they would only make runs slow.
pub const MAX_DIMENSION: u32 = 4096;

type Open = fn(Box<dyn Io>) -> rmp::Result<Box<dyn Demuxer>>;

/// Demuxer targets: `demux_<name>`.
pub const DEMUXERS: &[(&str, Open)] = &[
	("wav", container::riff::RiffProbe::create_demuxer),
	("y4m", container::y4m::Y4mProbe::create_demuxer),
	("flac", container::flac::FlacProbe::create_demuxer),
	("mkv", container::mkv::MkvProbe::create_demuxer),
	("ogg", container::ogg::OggProbe::create_demuxer),
	("mp4", container::mp4::Mp4Probe::create_demuxer),
	("mpegps", container::mpegps::PsProbe::create_demuxer),
	("mpegvideo", container::mpegps::MpegVideoProbe::create_demuxer),
	("mpegts", container::mpegts::TsProbe::create_demuxer),
	("webvtt", |io| Ok(Box::new(container::webvtt::WebVttDemuxer::new(io)?))),
	("ass", container::ass::AssProbe::create_demuxer),
	("srt", container::srt::SrtProbe::create_demuxer),
	("sup", container::sup::SupProbe::create_demuxer),
	("ac3", container::ac3::Ac3Probe::create_demuxer),
	("adts", container::adts::AdtsProbe::create_demuxer),
	("mp3", container::mp3::Mp3Probe::create_demuxer),
	("image", container::image::ImageProbe::create_demuxer),
	("avi", container::avi::AviProbe::create_demuxer),
	("flv", container::flv::FlvProbe::create_demuxer),
	("dts", container::dts::DtsProbe::create_demuxer),
	("mlp", container::mlp::MlpProbe::create_demuxer),
	("asf", container::asf::AsfProbe::create_demuxer),
];

/// Decoder targets: `decode_<name>`, the stream kind, and the codec IDs
/// the variant byte chooses from.
pub struct DecodeTarget {
	pub name: &'static str,
	pub kind: StreamKind,
	pub codecs: &'static [&'static str],
}

const fn target(
	name: &'static str,
	kind: StreamKind,
	codecs: &'static [&'static str],
) -> DecodeTarget {
	DecodeTarget { name, kind, codecs }
}

/// Pixel formats the `rawvideo` target cycles through.
pub const RAW_PIXELS: &[&str] = &[
	"yuv420p",
	"yuv422p",
	"yuv444p",
	"yuv411p",
	"gray",
	"nv12",
	"rgb24",
	"bgr24",
	"rgba",
	"yuv420p10le",
];

pub const DECODERS: &[DecodeTarget] = &[
	target(
		"pcm",
		StreamKind::Audio,
		&[
			"pcm_u8",
			"pcm_s8",
			"pcm_s16le",
			"pcm_s16be",
			"pcm_s24le",
			"pcm_s24be",
			"pcm_s32le",
			"pcm_s32be",
			"pcm_s64le",
			"pcm_s64be",
			"pcm_f32le",
			"pcm_f32be",
			"pcm_f64le",
			"pcm_f64be",
			"pcm_alaw",
			"pcm_mulaw",
		],
	),
	target("adpcm", StreamKind::Audio, &["adpcm_ima_wav", "adpcm_ms"]),
	target("mp3", StreamKind::Audio, &["mp3", "mp2", "mp1"]),
	target("aac", StreamKind::Audio, &["aac"]),
	target("ac3", StreamKind::Audio, &["ac3", "eac3"]),
	target("flac", StreamKind::Audio, &["flac"]),
	target("alac", StreamKind::Audio, &["alac"]),
	target("opus", StreamKind::Audio, &["opus"]),
	target("vorbis", StreamKind::Audio, &["vorbis"]),
	target("h264", StreamKind::Video, &["h264"]),
	target("hevc", StreamKind::Video, &["hevc"]),
	target("vp8", StreamKind::Video, &["vp8"]),
	target("vp9", StreamKind::Video, &["vp9"]),
	// Without the `av1` feature the resolver has no decoder; the target
	// then only checks that this is an error, not a panic.
	target("av1", StreamKind::Video, &["av1"]),
	target("mpeg2", StreamKind::Video, &["mpeg2video", "mpeg1video"]),
	target("image", StreamKind::Video, &["mjpeg", "png"]),
	target("rawvideo", StreamKind::Video, &["rawvideo"]),
	target("mpeg4", StreamKind::Video, &["mpeg4"]),
	target("dts", StreamKind::Audio, &["dts"]),
	target("mlp", StreamKind::Audio, &["truehd", "mlp"]),
	target("wma", StreamKind::Audio, &["wmav1", "wmav2"]),
	target("text_subtitle", StreamKind::Subtitle, &["subrip", "webvtt", "ass", "mov_text", "text"]),
	target("bitmap_subtitle", StreamKind::Subtitle, &["hdmv_pgs_subtitle", "dvb_subtitle"]),
];

/// Targets that are neither one demuxer nor one decoder.
pub const OTHERS: &[&str] = &["detect", "pipeline", "hls_playlist", "dash_manifest", "vfw_header"];

/// Every target name, as used for `fuzz_targets/<name>.rs` and corpus
/// directories.
pub fn all_targets() -> Vec<String> {
	let mut names: Vec<String> = DEMUXERS.iter().map(|(n, _)| format!("demux_{n}")).collect();
	names.extend(DECODERS.iter().map(|t| format!("decode_{}", t.name)));
	names.extend(OTHERS.iter().map(|n| n.to_string()));
	names
}

/// Runs one target on `data`. Returns `false` for an unknown target name.
pub fn run(target: &str, data: &[u8]) -> bool {
	if let Some(name) = target.strip_prefix("demux_") {
		let Some((_, open)) = DEMUXERS.iter().find(|(n, _)| *n == name) else { return false };
		demux(*open, data);
	} else if let Some(name) = target.strip_prefix("decode_") {
		let Some(target) = DECODERS.iter().find(|t| t.name == name) else { return false };
		decode(target, data);
	} else {
		match target {
			"detect" => detect(data),
			"pipeline" => pipeline(data),
			"hls_playlist" => hls_playlist(data),
			"dash_manifest" => dash_manifest(data),
			"vfw_header" => vfw_header(data),
			_ => return false,
		}
	}
	true
}

fn memory(data: &[u8]) -> Box<dyn Io> {
	Box::new(MemoryIo::from_vec(data.to_vec()))
}

/// Reads packets, seeks, and reads again: the calls a player makes.
fn drive(demuxer: &mut dyn Demuxer) {
	let _ = (demuxer.duration(), demuxer.metadata(), demuxer.streams().streams.len());
	read_packets(demuxer, MAX_PACKETS);
	for time in [0.5, 0.0, 1e9, f64::NAN] {
		if demuxer.seek(time).is_ok() {
			read_packets(demuxer, 16);
		}
	}
}

fn read_packets(demuxer: &mut dyn Demuxer, limit: usize) {
	for _ in 0..limit {
		match demuxer.read() {
			Ok(Some(packet)) => {
				std::hint::black_box(packet.data.len());
			}
			Ok(None) | Err(_) => break,
		}
	}
}

/// One demuxer, opened directly (no probing), on `data`.
pub fn demux(open: Open, data: &[u8]) {
	if let Ok(mut demuxer) = open(memory(data)) {
		drive(demuxer.as_mut());
	}
}

/// The probe chain (`container::detect`) on the first 4 KiB, as
/// `Input::open` does.
pub fn detect(data: &[u8]) {
	let head = &data[..data.len().min(4096)];
	if let Ok(mut demuxer) = container::detect(head, memory(data)) {
		drive(demuxer.as_mut());
	}
}

/// Probe, demux and decode every stream with the decoder the resolver
/// picks: catches parameter combinations only a container produces.
pub fn pipeline(data: &[u8]) {
	let head = &data[..data.len().min(4096)];
	let Ok(mut demuxer) = container::detect(head, memory(data)) else { return };
	let resolver = Resolver::new();
	let mut decoders: Vec<Option<(Box<dyn Decoder>, State)>> = demuxer
		.streams()
		.streams
		.iter()
		.map(|stream| {
			let decoder = resolver.decoder_for(stream).ok()?;
			let state = decoder.create_state(&stream.parameters);
			Some((decoder, state))
		})
		.collect();
	for _ in 0..MAX_DECODE_PACKETS {
		let Ok(Some(packet)) = demuxer.read() else { break };
		let Some(Some((decoder, state))) = decoders.get_mut(packet.stream_id.0) else { continue };
		if let Ok(out) = decoder.decode(state, packet) {
			consume(out.value);
		}
	}
	for (decoder, state) in decoders.iter_mut().flatten() {
		if let Ok(out) = decoder.flush(state) {
			consume(out.value);
		}
	}
}

/// Touches every sample of every frame, as a renderer or encoder would.
fn consume(frames: Vec<Frame>) {
	for frame in frames {
		match frame {
			Frame::Audio(audio) => {
				std::hint::black_box(audio.data.iter().fold(0u8, |a, &b| a ^ b));
			}
			Frame::Video(video) => {
				for plane in video.planes() {
					for row in plane.rows_iter() {
						std::hint::black_box(row.iter().fold(0u8, |a, &b| a ^ b));
					}
				}
				std::hint::black_box(video.data().len());
			}
			Frame::Subtitle(subtitle) => {
				std::hint::black_box(format!("{subtitle:?}").len());
			}
		}
	}
}

/// Byte reader over fuzz input that runs out gracefully.
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
	fn take(&mut self, n: usize) -> &'a [u8] {
		let (head, tail) = self.0.split_at(n.min(self.0.len()));
		self.0 = tail;
		head
	}

	fn u8(&mut self) -> u8 {
		self.take(1).first().copied().unwrap_or(0)
	}

	fn u16(&mut self) -> u16 {
		let b = self.take(2);
		u16::from_le_bytes([b.first().copied().unwrap_or(0), b.get(1).copied().unwrap_or(0)])
	}

	fn u32(&mut self) -> u32 {
		u32::from(self.u16()) | (u32::from(self.u16()) << 16)
	}
}

/// Stream parameters and packets for a decoder target.
pub struct DecoderInput {
	pub variant: u8,
	pub width: u16,
	pub height: u16,
	pub sample_rate: u32,
	pub channels: u8,
	pub bits_per_sample: u8,
	pub extradata: Vec<u8>,
	pub packets: Vec<Vec<u8>>,
}

/// Serialises a [`DecoderInput`] in the layout [`decode`] reads.
pub fn encode_decoder_input(input: &DecoderInput) -> Vec<u8> {
	let mut out = vec![input.variant];
	out.extend(input.width.to_le_bytes());
	out.extend(input.height.to_le_bytes());
	out.extend(input.sample_rate.to_le_bytes());
	out.extend([input.channels, input.bits_per_sample]);
	let extradata = &input.extradata[..input.extradata.len().min(usize::from(u16::MAX))];
	out.extend((extradata.len() as u16).to_le_bytes());
	out.extend_from_slice(extradata);
	for packet in &input.packets {
		let packet = &packet[..packet.len().min(usize::from(u16::MAX))];
		out.extend((packet.len() as u16).to_le_bytes());
		out.extend_from_slice(packet);
	}
	out
}

fn nonzero<T: PartialEq + Default>(v: T) -> Option<T> {
	if v == T::default() { None } else { Some(v) }
}

/// One decoder, with fuzzer-chosen parameters, extradata and packets.
pub fn decode(target: &DecodeTarget, data: &[u8]) {
	let mut c = Cursor(data);
	let variant = usize::from(c.u8());
	let width = nonzero(u32::from(c.u16()).min(MAX_DIMENSION));
	let height = nonzero(u32::from(c.u16()).min(MAX_DIMENSION));
	let sample_rate = nonzero(c.u32());
	let channels = nonzero(c.u8());
	let bits_per_sample = nonzero(c.u8());
	let extradata_len = usize::from(c.u16());
	let extradata = c.take(extradata_len).to_vec();

	let codec = target.codecs[variant % target.codecs.len()];
	let pixel_format =
		(codec == "rawvideo").then(|| RAW_PIXELS[variant % RAW_PIXELS.len()].to_string());
	let time_base = TimeBase::new(1, 1000);
	let stream = Stream {
		id: StreamId(0),
		kind: target.kind,
		time_base,
		duration: None,
		parameters: Parameters {
			codec: CodecId::new(codec),
			profile: None,
			// WMA needs a bit rate; reuse the bits-per-sample byte so the
			// input layout stays the same for every target.
			bitrate: codec.starts_with("wma").then(|| u32::from(bits_per_sample.unwrap_or(1)) * 1000),
			sample_rate,
			channels,
			width,
			height,
			pixel_format,
			extradata,
			bits_per_sample,
			hdr: HdrMetadata::default(),
		},
		metadata: Default::default(),
	};
	let Ok(decoder) = Resolver::new().decoder_for(&stream) else { return };
	let mut state = decoder.create_state(&stream.parameters);
	for index in 0..MAX_DECODE_PACKETS as u64 {
		if c.0.is_empty() {
			break;
		}
		let len = usize::from(c.u16());
		let mut packet = Packet::new(StreamId(0), c.take(len).to_vec());
		packet.pts = Some(Time::new(index * 40, time_base));
		packet.dts = packet.pts;
		packet.duration = Some(Time::new(40, time_base));
		// Container keyframe flags are as untrusted as the payload.
		packet.keyframe = index == 0 || len % 7 == 0;
		if let Ok(out) = decoder.decode(&mut state, packet) {
			consume(out.value);
		}
	}
	if let Ok(out) = decoder.flush(&mut state) {
		consume(out.value);
	}
}

/// HLS playlists (master and media), parsed as the HLS input does.
pub fn hls_playlist(data: &[u8]) {
	let text = String::from_utf8_lossy(data);
	let _ = container::hls::playlist::parse(&text, "https://example.com/live/index.m3u8");
	let _ = container::hls::playlist::attributes(&text);
}

/// DASH manifests: the XML parser and the MPD value parsers the DASH input
/// runs on attributes, and the `sidx` box parser for indexed segments.
/// (Segment list expansion needs the network for `sidx` fetches.)
pub fn dash_manifest(data: &[u8]) {
	use container::dash::{mpd, xml};
	let text = String::from_utf8_lossy(data);
	if let Ok(root) = xml::parse(&text) {
		let mut stack = vec![&root];
		let mut visited = 0;
		while let Some(element) = stack.pop() {
			visited += 1;
			if visited > 10_000 {
				break;
			}
			for attr in ["mediaPresentationDuration", "duration", "start", "timeShiftBufferDepth"] {
				if let Some(value) = element.attr(attr) {
					let _ = mpd::parse_duration(value);
				}
			}
			if let Some(value) = element.attr("availabilityStartTime") {
				let _ = mpd::parse_datetime(value);
			}
			for attr in ["media", "initialization"] {
				if let Some(template) = element.attr(attr) {
					let _ = mpd::expand_template(template, "id", u64::MAX, u64::MAX, u64::MAX);
				}
			}
			stack.extend(element.children.iter());
		}
	}
	let _ = mpd::parse_sidx(data);
}

/// Matroska / AVI `BITMAPINFOHEADER`s.
pub fn vfw_header(data: &[u8]) {
	if let Some(header) = container::vfw::BitmapInfoHeader::parse(data) {
		let _ = header.codec();
	}
}

/// The demuxer target a file belongs to, by the probe order of
/// `container::detect` (for sorting fixtures into seed corpora).
pub fn demux_target_for(data: &[u8]) -> Option<&'static str> {
	use container::*;
	let head = &data[..data.len().min(4096)];
	let name = if riff::RiffProbe::demuxer_matches(head) {
		"wav"
	} else if asf::AsfProbe::demuxer_matches(head) {
		"asf"
	} else if avi::AviProbe::demuxer_matches(head) {
		"avi"
	} else if flv::FlvProbe::demuxer_matches(head) {
		"flv"
	} else if y4m::Y4mProbe::demuxer_matches(head) {
		"y4m"
	} else if image::ImageProbe::demuxer_matches(head) {
		"image"
	} else if flac::FlacProbe::demuxer_matches(head) {
		"flac"
	} else if mkv::MkvProbe::demuxer_matches(head) {
		"mkv"
	} else if ogg::OggProbe::demuxer_matches(head) {
		"ogg"
	} else if mp4::Mp4Probe::demuxer_matches(head) {
		"mp4"
	} else if mpegps::PsProbe::demuxer_matches(head) {
		"mpegps"
	} else if mpegps::MpegVideoProbe::demuxer_matches(head) {
		"mpegvideo"
	} else if mpegts::TsProbe::demuxer_matches(head) {
		"mpegts"
	} else if webvtt::looks_like_webvtt(head) {
		"webvtt"
	} else if ass::AssProbe::demuxer_matches(head) {
		"ass"
	} else if srt::SrtProbe::demuxer_matches(head) {
		"srt"
	} else if sup::SupProbe::demuxer_matches(head) {
		"sup"
	} else if mlp::MlpProbe::demuxer_matches(head) {
		"mlp"
	} else if dts::DtsProbe::demuxer_matches(head) {
		"dts"
	} else if ac3::Ac3Probe::demuxer_matches(head) {
		"ac3"
	} else if adts::AdtsProbe::demuxer_matches(head) {
		"adts"
	} else if mp3::Mp3Probe::demuxer_matches(head) {
		"mp3"
	} else {
		return None;
	};
	Some(name)
}

/// The decoder target and variant byte for a codec ID, if one covers it.
pub fn decode_target_for(codec: &str) -> Option<(&'static str, u8)> {
	if let Some(i) = RAW_PIXELS.iter().position(|p| *p == codec) {
		return Some(("rawvideo", i as u8));
	}
	let codec = match codec {
		"jpeg" | "jpg" => "mjpeg",
		"srt" => "subrip",
		"ssa" => "ass",
		"pgssub" => "hdmv_pgs_subtitle",
		"dvbsub" => "dvb_subtitle",
		other => other,
	};
	DECODERS.iter().find_map(|t| {
		let i = t.codecs.iter().position(|c| *c == codec)?;
		Some((t.name, i as u8))
	})
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn every_target_runs_on_empty_and_tiny_inputs() {
		for name in all_targets() {
			for data in [&[][..], &[0][..], &[0xFF; 64][..]] {
				assert!(run(&name, data), "{name}");
			}
		}
		assert!(!run("demux_nonexistent", &[]));
	}

	#[test]
	fn decoder_input_round_trips() {
		let input = DecoderInput {
			variant: 1,
			width: 64,
			height: 48,
			sample_rate: 44_100,
			channels: 2,
			bits_per_sample: 16,
			extradata: vec![1, 2, 3],
			packets: vec![vec![9; 5], vec![8; 3]],
		};
		let bytes = encode_decoder_input(&input);
		let mut c = Cursor(&bytes);
		assert_eq!((c.u8(), c.u16(), c.u16(), c.u32(), c.u8(), c.u8()), (1, 64, 48, 44_100, 2, 16));
		let n = usize::from(c.u16());
		assert_eq!(c.take(n), [1, 2, 3]);
		let n = usize::from(c.u16());
		assert_eq!(c.take(n), [9; 5]);
	}
}
