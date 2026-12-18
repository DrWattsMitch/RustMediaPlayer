use crate::codecs::{aac, ac3, adpcm, alac, flac, h264, mp3, opus, pcm, raw, vorbis, vp9};
use crate::core::{CodecId, Decoder, Demuxer, Encoder, Muxer, Stream};
use crate::message::{Message, Result};

#[derive(Debug, Clone, Default)]
pub struct Hint {
	pub extension: Option<String>,
	pub mime_type: Option<String>,
	pub codec: Option<CodecId>,
}

pub trait CodecResolver {
	fn decoder_for(&self, stream: &Stream) -> Result<Box<dyn Decoder>>;
	fn encoder_for(&self, stream: &Stream) -> Option<Box<dyn Encoder>>;
}

pub trait ContainerResolver {
	fn demuxer_for(&self, hint: &Hint) -> Option<Box<dyn Demuxer>>;
	fn muxer_for(&self, hint: &Hint) -> Option<Box<dyn Muxer>>;
}

#[derive(Debug, Clone, Default)]
pub struct Resolver;

impl Resolver {
	pub fn new() -> Self {
		Self
	}

	/// `true` when [`Resolver::decoder_for`] can decode `codec`. Raw video
	/// codec IDs (`rawvideo` or a pixel format name) count as decodable.
	pub fn has_decoder(&self, codec: &str) -> bool {
		pcm::PcmCodec::from_id(codec).is_some()
			|| adpcm::AdpcmDecoder::for_id(codec).is_some()
			|| crate::codecs::subtitle::SubtitleCodec::from_id(codec).is_some()
			|| crate::codecs::subtitle::BitmapSubtitleDecoder::for_id(codec).is_some()
			|| crate::codecs::image::ImageDecoder::handles(codec)
			|| (cfg!(feature = "av1") && codec == "av1")
			|| matches!(
				codec,
				"mp3"
					| "mp2"
					| "mp1"
					| "aac"
					| "ac3"
					| "eac3"
					| "h264"
					| "hevc"
					| "flac"
					| "alac"
					| "opus"
					| "vorbis"
					| "vp8"
					| "vp9"
					| "mpeg2video"
					| "mpeg1video"
					| "mpeg4"
					| "dts"
					| "truehd"
					| "mlp"
					| "wmav1"
					| "wmav2"
					| "rawvideo"
			) || crate::core::Pixel::from_name(codec).is_some()
	}

	/// Picks a decoder by codec id. Raw video (`rawvideo` or a pixel format
	/// name) gets the pass-through decoder; any other codec without a
	/// dedicated decoder is a [`Message::Unsupported`] error, rather than being
	/// silently passed through as if its packets were raw samples or pixels.
	pub fn decoder_for(&self, stream: &Stream) -> Result<Box<dyn Decoder>> {
		let id = stream.parameters.codec.id.as_str();
		if let Some(decoder) = pcm::PcmDecoder::for_id(id) {
			return Ok(Box::new(decoder));
		}
		if let Some(decoder) = adpcm::AdpcmDecoder::for_id(id) {
			return Ok(Box::new(decoder));
		}
		if let Some(decoder) = crate::codecs::subtitle::SubtitleDecoder::for_id(id) {
			return Ok(Box::new(decoder));
		}
		if let Some(decoder) = crate::codecs::subtitle::BitmapSubtitleDecoder::for_id(id) {
			return Ok(Box::new(decoder));
		}
		if let Some(decoder) = crate::codecs::captions::CaptionDecoder::for_id(id) {
			return Ok(Box::new(decoder));
		}
		Ok(match id {
			"mp3" | "mp2" | "mp1" => Box::new(mp3::Mp3Decoder::new()),
			"aac" => Box::new(aac::AacDecoder::new()),
			"ac3" | "eac3" => Box::new(ac3::Ac3Decoder::new()),
			#[cfg(feature = "av1")]
			"av1" => Box::new(crate::codecs::av1::Av1Decoder::new()),
			"h264" => Box::new(h264::H264Decoder::new()),
			"hevc" => Box::new(crate::codecs::hevc::HevcDecoder::new()),
			"flac" => Box::new(flac::FlacDecoder::new()),
			"alac" => Box::new(alac::AlacDecoder::new()),
			"opus" => Box::new(opus::OpusDecoder::new()),
			"vorbis" => Box::new(vorbis::VorbisDecoder::new()),
			"vp8" => Box::new(crate::codecs::vp8::Vp8Decoder::new()),
			"vp9" => Box::new(vp9::Vp9Decoder::new()),
			"mpeg2video" | "mpeg1video" => Box::new(crate::codecs::mpeg2::Mpeg2Decoder::new()),
			"mpeg4" => Box::new(crate::codecs::mpeg4::Mpeg4Decoder::new()),
			"dts" => Box::new(crate::codecs::dts::DtsDecoder::new()),
			"truehd" => Box::new(crate::codecs::mlp::MlpDecoder::truehd()),
			"mlp" => Box::new(crate::codecs::mlp::MlpDecoder::mlp()),
			"wmav1" => Box::new(crate::codecs::wma::WmaDecoder::v1()),
			"wmav2" => Box::new(crate::codecs::wma::WmaDecoder::v2()),
			"mjpeg" | "jpeg" | "jpg" | "png" => Box::new(crate::codecs::image::ImageDecoder::new()),
			"rawvideo" => Box::new(raw::decoder::Decoder::new(stream.kind)),
			_ if crate::core::Pixel::from_name(id).is_some() => {
				Box::new(raw::decoder::Decoder::new(stream.kind))
			}
			_ => return Err(Message::Unsupported(format!("no decoder for codec '{id}'"))),
		})
	}

	/// Picks an encoder producing the stream's codec. PCM codecs, FLAC, AAC,
	/// Opus, H.264, VP9 and AV1 (all but FLAC at `parameters.bitrate`, if set) get a real
	/// encoder; everything else falls back to raw pass-through.
	pub fn encoder_for(&self, stream: &Stream) -> Option<Box<dyn Encoder>> {
		if let Some(encoder) = pcm::PcmEncoder::for_id(stream.id, &stream.parameters.codec.id) {
			return Some(Box::new(encoder));
		}
		match stream.parameters.codec.id.as_str() {
			"flac" => return Some(Box::new(flac::FlacEncoder::new(stream.id))),
			"aac" => {
				let bitrate = stream.parameters.bitrate.filter(|&b| b > 0);
				return Some(Box::new(aac::AacEncoder::new(stream.id).with_bitrate(bitrate)));
			}
			"opus" => {
				let bitrate = stream.parameters.bitrate.filter(|&b| b > 0);
				return Some(Box::new(opus::OpusEncoder::new(stream.id).with_bitrate(bitrate)));
			}
			"h264" => {
				let bitrate = stream.parameters.bitrate.filter(|&b| b > 0);
				let encoder = h264::H264Encoder::new(stream.id)
					.with_rate(None, bitrate)
					.with_time_base(stream.time_base);
				return Some(Box::new(encoder));
			}
			"vp9" => {
				let bitrate = stream.parameters.bitrate.filter(|&b| b > 0);
				let encoder =
					vp9::Vp9Encoder::new(stream.id).with_rate(None, bitrate).with_time_base(stream.time_base);
				return Some(Box::new(encoder));
			}
			#[cfg(feature = "av1")]
			"av1" => {
				let bitrate = stream.parameters.bitrate.filter(|&b| b > 0);
				let encoder = crate::codecs::av1::encoder::Av1Encoder::new(stream.id)
					.with_rate(None, bitrate)
					.with_time_base(stream.time_base);
				return Some(Box::new(encoder));
			}
			_ => {}
		}
		Some(Box::new(raw::encoder::Encoder::new(stream.id, stream.kind)))
	}

	pub fn demuxer_for(&self, _hint: &Hint) -> Option<Box<dyn Demuxer>> {
		None
	}

	pub fn muxer_for(&self, _hint: &Hint) -> Option<Box<dyn Muxer>> {
		None
	}
}
