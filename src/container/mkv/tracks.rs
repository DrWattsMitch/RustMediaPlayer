//! `Tracks` parsing: Matroska codec IDs → RMP codec IDs (FFmpeg names) and
//! `CodecPrivate` → [`Parameters::extradata`] in FFmpeg's layout.
//!
//! FFmpeg: `matroska_parse_tracks` and the `ff_mkv_codec_tags` table in
//! `libavformat/matroska.c`.

use super::ebml::{self, Children, id};
use crate::codecs::flac;
use crate::container::{vfw, xiph};
use crate::core::{
	CodecId, ContentLight, HdrMetadata, MasteringDisplay, Metadata, Parameters, RawValue, Stream,
	StreamId, StreamKind, TimeBase,
};

/// Matroska `TrackType` values.
const TYPE_VIDEO: u64 = 1;
const TYPE_AUDIO: u64 = 2;
const TYPE_SUBTITLE: u64 = 17;

/// Video for Windows compatibility codec ID: `CodecPrivate` is a
/// `BITMAPINFOHEADER` whose FourCC names the codec.
pub const VFW_CODEC_ID: &str = "V_MS/VFW/FOURCC";

/// Largest `CodecPrivate` accepted (real ones are at most a few KB; Vorbis
/// headers with big comment blocks can reach a few hundred KB).
const MAX_CODEC_PRIVATE: usize = 16 * 1024 * 1024;

/// One demuxable track.
#[derive(Debug, Clone)]
pub struct Track {
	pub number: u64,
	pub uid: u64,
	pub stream: Stream,
	/// `DefaultDuration`, in nanoseconds (0 = unknown).
	pub default_duration_ns: u64,
	/// Bytes removed from the front of every frame by "header stripping"
	/// content compression (`ContentCompAlgo` 3), restored on read.
	pub strip_prefix: Vec<u8>,
	/// Frames are zlib-compressed (`ContentCompAlgo` 0), as mkvmerge
	/// writes VobSub and some text subtitles.
	pub zlib: bool,
}

/// Why a track can't be demuxed. The track is skipped; the file stays playable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Skip {
	/// Not audio, video or subtitles (buttons, logos, complex tracks).
	Kind,
	/// Encrypted, or compressed with bzlib/lzo.
	Encoding,
	Invalid,
}

/// Maps a Matroska codec ID to the FFmpeg codec name.
pub fn codec_name(codec_id: &str, bit_depth: u64) -> String {
	let name = match codec_id {
		"V_MPEG4/ISO/AVC" => "h264",
		"V_MPEGH/ISO/HEVC" => "hevc",
		"V_AV1" => "av1",
		"V_VP8" => "vp8",
		"V_VP9" => "vp9",
		"V_MPEG4/ISO/ASP" | "V_MPEG4/ISO/SP" | "V_MPEG4/ISO/AP" => "mpeg4",
		"V_MPEG1" => "mpeg1video",
		"V_MPEG2" => "mpeg2video",
		"V_MJPEG" => "mjpeg",
		"V_THEORA" => "theora",
		"V_PRORES" => "prores",
		"V_FFV1" => "ffv1",
		"V_UNCOMPRESSED" => "rawvideo",
		"A_OPUS" => "opus",
		"A_VORBIS" => "vorbis",
		"A_FLAC" => "flac",
		"A_ALAC" => "alac",
		"A_MPEG/L3" => "mp3",
		"A_MPEG/L2" => "mp2",
		"A_MPEG/L1" => "mp1",
		"A_AC3" => "ac3",
		"A_EAC3" => "eac3",
		"A_DTS" => "dts",
		"A_TRUEHD" => "truehd",
		"A_MLP" => "mlp",
		"A_PCM/INT/LIT" => match bit_depth {
			8 => "pcm_u8",
			24 => "pcm_s24le",
			32 => "pcm_s32le",
			_ => "pcm_s16le",
		},
		"A_PCM/INT/BIG" => match bit_depth {
			8 => "pcm_s8",
			24 => "pcm_s24be",
			32 => "pcm_s32be",
			_ => "pcm_s16be",
		},
		"A_PCM/FLOAT/IEEE" => match bit_depth {
			64 => "pcm_f64le",
			_ => "pcm_f32le",
		},
		"S_TEXT/UTF8" => "subrip",
		"S_TEXT/ASS" | "S_TEXT/SSA" | "S_ASS" | "S_SSA" => "ass",
		"S_TEXT/WEBVTT" | "D_WEBVTT/SUBTITLES" => "webvtt",
		"S_VOBSUB" => "dvd_subtitle",
		"S_HDMV/PGS" => "hdmv_pgs_subtitle",
		id if id.starts_with("A_AAC") => "aac",
		id if id.starts_with("A_REAL") || id.starts_with("V_REAL") => "real",
		_ => return codec_id.to_ascii_lowercase(),
	};
	name.to_string()
}

/// AAC sampling frequency table (ISO/IEC 14496-3 Table 1.18).
const AAC_RATES: [u32; 13] =
	[96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

fn aac_rate_index(rate: u32) -> u32 {
	AAC_RATES.iter().position(|&r| r == rate).map_or(15, |i| i as u32)
}

/// Builds an AudioSpecificConfig for legacy `A_AAC/MPEG{2,4}/<profile>`
/// tracks that carry no `CodecPrivate`, as FFmpeg's matroskadec does.
pub fn synthesize_aac_config(codec_id: &str, rate: u32, channels: u8, output_rate: u32) -> Vec<u8> {
	let profile = codec_id.rsplit('/').next().unwrap_or("LC");
	let object_type: u32 = match profile {
		"MAIN" => 1,
		"SSR" => 3,
		"LTP" => 4,
		_ => 2,
	};
	let sbr = profile.contains("SBR");
	let mut bits: Vec<(u32, u32)> = vec![(object_type, 5)];
	let index = aac_rate_index(rate);
	bits.push((index, 4));
	if index == 15 {
		bits.push((rate, 24));
	}
	bits.push((u32::from(channels.min(7)), 4));
	bits.push((0, 3)); // GASpecificConfig: frameLength, dependsOnCore, extension
	if sbr {
		let ext_rate = if output_rate > 0 { output_rate } else { rate * 2 };
		let ext_index = aac_rate_index(ext_rate);
		bits.extend([(0x2B7, 11), (5, 5), (1, 1), (ext_index, 4)]);
		if ext_index == 15 {
			bits.push((ext_rate, 24));
		}
	}
	let mut out = Vec::new();
	let (mut acc, mut used) = (0u64, 0u32);
	for (value, width) in bits {
		acc = (acc << width) | (u64::from(value) & ((1u64 << width) - 1));
		used += width;
		while used >= 8 {
			out.push((acc >> (used - 8)) as u8);
			used -= 8;
		}
	}
	if used > 0 {
		out.push((acc << (8 - used)) as u8);
	}
	out
}

/// How a track's frames and `CodecPrivate` are stored.
#[derive(Default)]
struct Encoding {
	/// Header-stripping prefix of every frame.
	strip_prefix: Vec<u8>,
	/// Frames are zlib streams.
	zlib: bool,
	/// `CodecPrivate` is a zlib stream.
	private_zlib: bool,
}

/// The content encodings of a track, or `Err` when it uses one RMP can't
/// undo (encryption, bzlib, LZO).
fn content_encoding(entry: &[u8]) -> Result<Encoding, Skip> {
	let mut out = Encoding::default();
	let Some(encodings) = ebml::find(entry, id::CONTENT_ENCODINGS) else { return Ok(out) };
	for (eid, encoding) in Children::new(encodings) {
		if eid != id::CONTENT_ENCODING {
			continue;
		}
		let scope = ebml::child_uint(encoding, id::CONTENT_ENCODING_SCOPE, 1);
		if ebml::child_uint(encoding, id::CONTENT_ENCODING_TYPE, 0) != 0 {
			return Err(Skip::Encoding); // encryption
		}
		let Some(compression) = ebml::find(encoding, id::CONTENT_COMPRESSION) else { continue };
		match ebml::child_uint(compression, id::CONTENT_COMP_ALGO, 0) {
			0 => {
				out.zlib |= scope & 1 != 0;
				out.private_zlib |= scope & 2 != 0;
			}
			3 if scope & 1 != 0 => {
				out.strip_prefix =
					ebml::find(compression, id::CONTENT_COMP_SETTINGS).unwrap_or(&[]).to_vec();
			}
			3 => {}
			_ => return Err(Skip::Encoding),
		}
	}
	Ok(out)
}

/// Inflates a zlib-compressed frame or `CodecPrivate` (FFmpeg's
/// `matroska_decode_buffer`); `None` when it is damaged or too large.
pub fn inflate(data: &[u8]) -> Option<Vec<u8>> {
	crate::codecs::image::inflate::zlib(data, MAX_CODEC_PRIVATE).ok()
}

/// Parses one `TrackEntry`. `index` becomes the stream ID.
pub fn parse_entry(entry: &[u8], index: usize, time_base: TimeBase) -> Result<Track, Skip> {
	let number = ebml::child_uint(entry, id::TRACK_NUMBER, 0);
	if number == 0 {
		return Err(Skip::Invalid);
	}
	let kind = match ebml::child_uint(entry, id::TRACK_TYPE, 0) {
		TYPE_VIDEO => StreamKind::Video,
		TYPE_AUDIO => StreamKind::Audio,
		TYPE_SUBTITLE => StreamKind::Subtitle,
		_ => return Err(Skip::Kind),
	};
	let encoding = content_encoding(entry)?;
	let codec_id = ebml::child_string(entry, id::CODEC_ID).unwrap_or_default();
	let private = ebml::find(entry, id::CODEC_PRIVATE).unwrap_or(&[]);
	if private.len() > MAX_CODEC_PRIVATE {
		return Err(Skip::Invalid);
	}
	let inflated;
	let private = if encoding.private_zlib && !private.is_empty() {
		inflated = inflate(private).ok_or(Skip::Invalid)?;
		&inflated[..]
	} else {
		private
	};

	let mut parameters = Parameters {
		codec: CodecId::new(""),
		profile: None,
		bitrate: None,
		sample_rate: None,
		channels: None,
		width: None,
		height: None,
		pixel_format: None,
		extradata: private.to_vec(),
		bits_per_sample: None,
		hdr: crate::core::HdrMetadata::default(),
	};
	let mut bit_depth = 0;
	let mut output_rate = 0;
	if let Some(video) = ebml::find(entry, id::VIDEO) {
		let width = ebml::child_uint(video, id::PIXEL_WIDTH, 0);
		let height = ebml::child_uint(video, id::PIXEL_HEIGHT, 0);
		parameters.width = u32::try_from(width).ok().filter(|&w| w > 0);
		parameters.height = u32::try_from(height).ok().filter(|&h| h > 0);
		if let Some(colour) = ebml::find(video, id::COLOUR) {
			parameters.hdr = parse_colour(colour);
		}
		if codec_id == "V_UNCOMPRESSED" {
			let fourcc = ebml::find(video, id::COLOUR_SPACE).and_then(|b| <[u8; 4]>::try_from(b).ok());
			parameters.pixel_format = fourcc.and_then(pixel_format_for).map(str::to_string);
		}
	}
	if let Some(audio) = ebml::find(entry, id::AUDIO) {
		let rate = ebml::child_float(audio, id::SAMPLING_FREQUENCY).unwrap_or(8000.0);
		let out = ebml::child_float(audio, id::OUTPUT_SAMPLING_FREQUENCY).unwrap_or(0.0);
		let to_rate =
			|r: f64| if r.is_finite() && (1.0..1e7).contains(&r) { r.round() as u32 } else { 0 };
		parameters.sample_rate = Some(to_rate(rate)).filter(|&r| r > 0);
		output_rate = to_rate(out);
		let channels = ebml::child_uint(audio, id::CHANNELS, 1);
		parameters.channels = u8::try_from(channels).ok().filter(|&c| c > 0);
		bit_depth = ebml::child_uint(audio, id::BIT_DEPTH, 0);
	}
	let mut codec = codec_name(&codec_id, bit_depth);
	let mut codec_tag = None;
	if codec_id == VFW_CODEC_ID {
		// The codec is named by the BITMAPINFOHEADER's FourCC; the codec
		// data proper follows its 40 bytes (FFmpeg's matroskadec).
		if let Some(header) = vfw::BitmapInfoHeader::parse(private) {
			parameters.width = parameters.width.or(Some(header.width).filter(|&w| w > 0));
			parameters.height = parameters.height.or(Some(header.height).filter(|&h| h > 0));
			codec = match header.codec() {
				Some(name) => name.to_string(),
				None => String::from_utf8_lossy(&header.compression).trim().to_ascii_lowercase(),
			};
			codec_tag = Some(String::from_utf8_lossy(&header.compression).into_owned());
			parameters.extradata = header.extradata;
		}
	}

	match codec.as_str() {
		"aac" if parameters.extradata.is_empty() => {
			let rate = parameters.sample_rate.unwrap_or(44_100);
			parameters.extradata =
				synthesize_aac_config(&codec_id, rate, parameters.channels.unwrap_or(2), output_rate);
		}
		"aac" => {
			if let Some(config) = crate::codecs::aac::config::parse_audio_specific_config(private) {
				parameters.sample_rate = Some(config.sample_rate);
				if config.channels > 0 {
					parameters.channels = Some(config.channels);
				}
			}
		}
		"flac" => {
			// Matroska stores "fLaC" + metadata blocks; FFmpeg's FLAC
			// extradata is the bare 34-byte STREAMINFO.
			if let Some(info) = flac::StreamInfo::from_extradata(private) {
				parameters.extradata = info.to_bytes().to_vec();
				parameters.sample_rate = Some(info.sample_rate);
				parameters.channels = Some(info.channels);
				parameters.bits_per_sample = Some(info.bits_per_sample);
			}
		}
		"alac" => {
			// Matroska stores the bare ALACSpecificConfig; FFmpeg's ALAC
			// extradata is the 36-byte `alac` atom.
			if let Some(c) = crate::codecs::alac::AlacConfig::from_extradata(private) {
				parameters.extradata = c.to_atom();
				parameters.sample_rate = Some(c.sample_rate);
				parameters.channels = Some(c.channels);
				parameters.bits_per_sample = Some(c.bit_depth);
			}
		}
		_ => {}
	}
	if output_rate > 0 && codec != "aac" {
		parameters.sample_rate = Some(output_rate);
	}
	if codec == "opus" {
		// Opus always decodes at 48 kHz; the track's rate is only the
		// encoder's input rate (FFmpeg reports 48 kHz as well).
		parameters.sample_rate = Some(48_000);
	}
	parameters.codec = CodecId::new(&codec);

	let mut metadata = Metadata::default();
	let language = ebml::child_string(entry, id::LANGUAGE_BCP47)
		.or_else(|| ebml::child_string(entry, id::LANGUAGE))
		.unwrap_or_else(|| "eng".into());
	if language != "und" && !language.is_empty() {
		metadata.raw.insert("language".into(), RawValue::String(language));
	}
	if let Some(name) = ebml::child_string(entry, id::NAME).filter(|n| !n.is_empty()) {
		metadata.title = Some(name.clone());
		metadata.raw.insert("title".into(), RawValue::String(name));
	}
	// CodecDelay (ns) is the Opus pre-skip; expose it with the gapless key the
	// MP3/MP4 demuxers use, in samples at the output rate.
	let codec_delay = ebml::child_uint(entry, id::CODEC_DELAY, 0);
	let delay_samples = match (codec.as_str(), codec_delay) {
		("opus", 0) => crate::codecs::opus::pre_skip(private).map(u64::from).unwrap_or(0),
		(_, 0) => 0,
		(_, ns) => {
			let rate = if codec == "opus" { 48_000 } else { parameters.sample_rate.unwrap_or(0) };
			((u128::from(ns) * u128::from(rate) + 500_000_000) / 1_000_000_000) as u64
		}
	};
	if delay_samples > 0 {
		metadata.raw.insert("encoder_delay".into(), RawValue::String(delay_samples.to_string()));
	}
	if ebml::child_uint(entry, id::FLAG_DEFAULT, 1) == 0 {
		metadata.raw.insert("default".into(), RawValue::String("0".into()));
	}
	let uid = ebml::child_uint(entry, id::TRACK_UID, 0);
	metadata.raw.insert("matroska_codec_id".into(), RawValue::String(codec_id));
	if let Some(tag) = codec_tag {
		metadata.raw.insert("codec_tag".into(), RawValue::String(tag));
	}

	let stream =
		Stream { id: StreamId(index), kind, time_base, duration: None, parameters, metadata };
	Ok(Track {
		number,
		uid,
		stream,
		default_duration_ns: ebml::child_uint(entry, id::DEFAULT_DURATION, 0),
		strip_prefix: encoding.strip_prefix,
		zlib: encoding.zlib,
	})
}

/// The HDR metadata of a `Colour` element (FFmpeg's
/// `mkv_parse_video_color`): `MaxCLL` / `MaxFALL` when both are set, and
/// each half of `MasteringMetadata` when it is complete and sane (every
/// chromaticity positive; `0 <= min < max` luminance, with min present).
pub fn parse_colour(colour: &[u8]) -> HdrMetadata {
	let mut hdr = HdrMetadata::default();
	let (cll, fall) =
		(ebml::child_uint(colour, id::MAX_CLL, 0), ebml::child_uint(colour, id::MAX_FALL, 0));
	if cll > 0 && fall > 0 {
		let clamp = |v: u64| u16::try_from(v).unwrap_or(u16::MAX);
		hdr.content_light = Some(ContentLight { max_cll: clamp(cll), max_fall: clamp(fall) });
	}
	let Some(m) = ebml::find(colour, id::MASTERING_METADATA) else { return hdr };
	let f = |wanted| ebml::child_float(m, wanted).filter(|v| v.is_finite());
	let xy = |x, y| Some([f(x).filter(|&v| v > 0.0)?, f(y).filter(|&v| v > 0.0)?]);
	let primaries = (|| {
		Some((
			[
				xy(id::PRIMARY_R_X, id::PRIMARY_R_Y)?,
				xy(id::PRIMARY_G_X, id::PRIMARY_G_Y)?,
				xy(id::PRIMARY_B_X, id::PRIMARY_B_Y)?,
			],
			xy(id::WHITE_POINT_X, id::WHITE_POINT_Y)?,
		))
	})();
	let luminance = match (f(id::LUMINANCE_MIN), f(id::LUMINANCE_MAX)) {
		(Some(min), Some(max)) if min >= 0.0 && max > min => Some((min, max)),
		_ => None,
	};
	let mastering = MasteringDisplay::from_f64(primaries, luminance);
	if !mastering.is_empty() {
		hdr.mastering_display = Some(mastering);
	}
	hdr
}

/// Writes a `Colour` element for `hdr` (FFmpeg's `mkv_write_video_color`,
/// HDR part), or nothing when it is empty.
pub fn put_colour(out: &mut Vec<u8>, hdr: &HdrMetadata) {
	if hdr.is_empty() {
		return;
	}
	ebml::put_master(out, id::COLOUR, |c| {
		if let Some(l) = &hdr.content_light {
			ebml::put_uint(c, id::MAX_CLL, u64::from(l.max_cll));
			ebml::put_uint(c, id::MAX_FALL, u64::from(l.max_fall));
		}
		let Some(m) = hdr.mastering_display.filter(|m| !m.is_empty()) else { return };
		ebml::put_master(c, id::MASTERING_METADATA, |mm| {
			if let Some(p) = &m.primaries {
				let ids = [
					(id::PRIMARY_R_X, id::PRIMARY_R_Y),
					(id::PRIMARY_G_X, id::PRIMARY_G_Y),
					(id::PRIMARY_B_X, id::PRIMARY_B_Y),
					(id::WHITE_POINT_X, id::WHITE_POINT_Y),
				];
				let coords = [p.rgb[0], p.rgb[1], p.rgb[2], p.white_point];
				for ((x, y), c) in ids.into_iter().zip(coords) {
					ebml::put_float(mm, x, c[0].to_f64());
					ebml::put_float(mm, y, c[1].to_f64());
				}
			}
			if let Some(l) = &m.luminance {
				ebml::put_float(mm, id::LUMINANCE_MAX, l.max.to_f64());
				ebml::put_float(mm, id::LUMINANCE_MIN, l.min.to_f64());
			}
		});
	});
}

/// FourCC ↔ pixel format for `V_UNCOMPRESSED` tracks (`ColourSpace`), the
/// subset of FFmpeg's `ff_raw_pix_fmt_tags` RMP's raw codec handles.
const RAW_FOURCCS: [([u8; 4], &str); 9] = [
	(*b"I420", "yuv420p"),
	(*b"Y42B", "yuv422p"),
	(*b"444P", "yuv444p"),
	(*b"Y41B", "yuv411p"),
	(*b"Y800", "gray"),
	(*b"NV12", "nv12"),
	([b'R', b'G', b'B', 24], "rgb24"),
	([b'B', b'G', b'R', 24], "bgr24"),
	(*b"RGBA", "rgba"),
];

fn pixel_format_for(fourcc: [u8; 4]) -> Option<&'static str> {
	RAW_FOURCCS.iter().find(|(f, _)| *f == fourcc).map(|(_, name)| *name)
}

/// How one RMP stream is stored in Matroska.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuxCodec {
	pub codec_id: &'static str,
	pub private: Vec<u8>,
	/// `BitDepth` for PCM tracks.
	pub bit_depth: Option<u8>,
	/// `ColourSpace` FourCC for `V_UNCOMPRESSED`.
	pub colour_space: Option<[u8; 4]>,
}

/// Matroska codec ID for an FFmpeg codec name (the inverse of
/// [`codec_name`]), with the PCM bit depth where the ID needs one.
fn mux_codec_id(codec: &str) -> Option<(&'static str, Option<u8>)> {
	Some(match codec {
		"h264" => ("V_MPEG4/ISO/AVC", None),
		"hevc" => ("V_MPEGH/ISO/HEVC", None),
		"av1" => ("V_AV1", None),
		"vp8" => ("V_VP8", None),
		"vp9" => ("V_VP9", None),
		"mpeg4" => ("V_MPEG4/ISO/ASP", None),
		"mpeg1video" => ("V_MPEG1", None),
		"mpeg2video" => ("V_MPEG2", None),
		"mjpeg" => ("V_MJPEG", None),
		// No native Matroska ID: FFmpeg wraps it in a BITMAPINFOHEADER.
		"png" => (VFW_CODEC_ID, None),
		"theora" => ("V_THEORA", None),
		"prores" => ("V_PRORES", None),
		"ffv1" => ("V_FFV1", None),
		"rawvideo" => ("V_UNCOMPRESSED", None),
		"opus" => ("A_OPUS", None),
		"vorbis" => ("A_VORBIS", None),
		"flac" => ("A_FLAC", None),
		"alac" => ("A_ALAC", None),
		"mp3" => ("A_MPEG/L3", None),
		"mp2" => ("A_MPEG/L2", None),
		"mp1" => ("A_MPEG/L1", None),
		"aac" => ("A_AAC", None),
		"ac3" => ("A_AC3", None),
		"eac3" => ("A_EAC3", None),
		"dts" => ("A_DTS", None),
		"truehd" => ("A_TRUEHD", None),
		"mlp" => ("A_MLP", None),
		"pcm_u8" => ("A_PCM/INT/LIT", Some(8)),
		"pcm_s16le" => ("A_PCM/INT/LIT", Some(16)),
		"pcm_s24le" => ("A_PCM/INT/LIT", Some(24)),
		"pcm_s32le" => ("A_PCM/INT/LIT", Some(32)),
		"pcm_s8" => ("A_PCM/INT/BIG", Some(8)),
		"pcm_s16be" => ("A_PCM/INT/BIG", Some(16)),
		"pcm_s24be" => ("A_PCM/INT/BIG", Some(24)),
		"pcm_s32be" => ("A_PCM/INT/BIG", Some(32)),
		"pcm_f32le" => ("A_PCM/FLOAT/IEEE", Some(32)),
		"pcm_f64le" => ("A_PCM/FLOAT/IEEE", Some(64)),
		"subrip" => ("S_TEXT/UTF8", None),
		"ass" => ("S_TEXT/ASS", None),
		// FFmpeg 6.1 writes WebVTT with the WebM codec ID in both flavours.
		"webvtt" => ("D_WEBVTT/SUBTITLES", None),
		"dvd_subtitle" => ("S_VOBSUB", None),
		"hdmv_pgs_subtitle" => ("S_HDMV/PGS", None),
		_ => return None,
	})
}

/// Codecs WebM allows (FFmpeg's `webm` muxer: VP8/VP9/AV1, Opus/Vorbis,
/// WebVTT).
fn webm_allows(codec: &str) -> bool {
	matches!(codec, "vp8" | "vp9" | "av1" | "opus" | "vorbis" | "webvtt")
}

/// Codec ID and `CodecPrivate` for a stream (FFmpeg's
/// `mkv_write_codecprivate`), or why Matroska / WebM can't carry it.
pub fn mux_codec(parameters: &Parameters, webm: bool) -> Result<MuxCodec, &'static str> {
	let codec = parameters.codec.id.as_str();
	let (codec_id, bit_depth) = mux_codec_id(codec).ok_or("codec not supported by matroska")?;
	if webm && !webm_allows(codec) {
		return Err("webm only holds vp8, vp9, av1, opus, vorbis and webvtt (use .mkv)");
	}
	let extradata = &parameters.extradata;
	let mut colour_space = None;
	let private = match codec {
		"h264" | "hevc" => {
			// Matroska stores the avcC / hvcC record; Annex B extradata (start
			// codes) would need converting, which no RMP source produces.
			let annex_b = extradata.starts_with(&[0, 0, 1]) || extradata.starts_with(&[0, 0, 0, 1]);
			if extradata.is_empty() || annex_b {
				return Err("h264/hevc in matroska needs avcC/hvcC extradata");
			}
			extradata.clone()
		}
		"flac" => {
			let info = flac::StreamInfo::from_extradata(extradata)
				.ok_or("flac stream has no STREAMINFO extradata")?;
			let mut out = b"fLaC".to_vec();
			out.extend(info.to_block(true));
			out
		}
		"opus" => {
			if crate::codecs::opus::header::OpusHead::parse(extradata).is_some() {
				extradata.clone()
			} else {
				let channels = parameters.channels.ok_or("opus stream has no channel count")?;
				if channels > 2 {
					return Err("multichannel opus needs its OpusHead extradata");
				}
				crate::codecs::opus::header::OpusHead::new(channels, 0, 48_000).to_bytes()
			}
		}
		"vorbis" => {
			let headers = xiph::vorbis_headers(extradata).ok_or("vorbis stream has no headers")?;
			xiph::lace_headers(&headers)
		}
		// FFmpeg's ALAC extradata is the 36-byte `alac` atom; Matroska keeps
		// only the ALACSpecificConfig after its 12-byte atom header.
		"alac" if extradata.len() >= 36 && &extradata[4..8] == b"alac" => extradata[12..].to_vec(),
		"rawvideo" => {
			let name = parameters.pixel_format.as_deref().unwrap_or("yuv420p");
			let fourcc = RAW_FOURCCS.iter().find(|(_, n)| *n == name).map(|(f, _)| *f);
			colour_space = Some(fourcc.ok_or("raw pixel format not supported by matroska")?);
			Vec::new()
		}
		_ if codec.starts_with("pcm_") => Vec::new(),
		_ if codec_id == VFW_CODEC_ID => {
			let fourcc = vfw::fourcc_for(codec).ok_or("codec not supported by matroska")?;
			let (Some(width), Some(height)) = (parameters.width, parameters.height) else {
				return Err("video for windows tracks need the frame size");
			};
			vfw::put_header(width, height, fourcc, extradata)
		}
		_ => extradata.clone(),
	};
	Ok(MuxCodec { codec_id, private, bit_depth, colour_space })
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn aac_configs() {
		assert_eq!(synthesize_aac_config("A_AAC/MPEG4/LC", 44_100, 2, 0), vec![0x12, 0x10]);
		assert_eq!(synthesize_aac_config("A_AAC/MPEG2/MAIN", 48_000, 1, 0), vec![0x09, 0x88]);
		let sbr = synthesize_aac_config("A_AAC/MPEG4/LC/SBR", 22_050, 2, 44_100);
		let parsed = crate::codecs::aac::config::parse_audio_specific_config(&sbr).unwrap();
		assert_eq!(parsed.sample_rate, 22_050);
	}

	#[test]
	fn pcm_ids_use_bit_depth() {
		assert_eq!(codec_name("A_PCM/INT/LIT", 24), "pcm_s24le");
		assert_eq!(codec_name("A_PCM/FLOAT/IEEE", 64), "pcm_f64le");
		assert_eq!(codec_name("V_MPEG4/ISO/AVC", 0), "h264");
		assert_eq!(codec_name("A_AAC/MPEG4/LC/SBR", 0), "aac");
	}

	#[test]
	fn mux_ids_invert_demux_names() {
		for (codec, bits) in [
			("h264", 0),
			("vp9", 0),
			("opus", 0),
			("flac", 0),
			("pcm_s24le", 24),
			("pcm_s16be", 16),
			("pcm_f64le", 64),
			("subrip", 0),
			("webvtt", 0),
			("rawvideo", 0),
		] {
			let (id, depth) = mux_codec_id(codec).unwrap();
			assert_eq!(codec_name(id, depth.map_or(bits, u64::from)), codec, "{codec}");
		}
		for (fourcc, name) in RAW_FOURCCS {
			assert_eq!(pixel_format_for(fourcc), Some(name));
		}
	}

	#[test]
	fn colour_round_trip_and_validation() {
		let hdr = HdrMetadata {
			mastering_display: Some(MasteringDisplay::from_f64(
				Some(([[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]], [0.3127, 0.329])),
				Some((0.005, 1000.0)),
			)),
			content_light: Some(ContentLight { max_cll: 1000, max_fall: 400 }),
		};
		let mut out = Vec::new();
		put_colour(&mut out, &hdr);
		let colour = ebml::find(&out, id::COLOUR).unwrap();
		assert_eq!(parse_colour(colour), hdr);
		// FFmpeg ignores a light level with a zero half, primaries with a
		// zero coordinate and a luminance range with min >= max.
		let mut bad = Vec::new();
		ebml::put_master(&mut bad, id::COLOUR, |c| {
			ebml::put_uint(c, id::MAX_CLL, 1000);
			ebml::put_uint(c, id::MAX_FALL, 0);
			ebml::put_master(c, id::MASTERING_METADATA, |m| {
				ebml::put_float(m, id::PRIMARY_R_X, 0.0);
				ebml::put_float(m, id::LUMINANCE_MAX, 100.0);
				ebml::put_float(m, id::LUMINANCE_MIN, 100.0);
			});
		});
		assert!(parse_colour(ebml::find(&bad, id::COLOUR).unwrap()).is_empty());
		let mut none = Vec::new();
		put_colour(&mut none, &HdrMetadata::default());
		assert!(none.is_empty());
	}
}
