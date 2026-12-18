use crate::core::{Channels, SampleFormat, SampleLayout, Time, VideoFrame, video};

#[derive(Debug, Clone)]
pub struct CodecState {
	pub extradata: Vec<u8>,
	pub pts: Option<Time>,
	pub dts: Option<Time>,
	pub last_pts: Option<Time>,
}

#[derive(Debug, Clone)]
pub struct VideoState {
	pub width: u32,
	pub height: u32,
	pub pixel: video::Pixel,
	pub reorder: Vec<VideoFrame>,
	pub has_keyframe: bool,
	/// The stream's HDR metadata from the container
	/// ([`crate::core::Parameters::hdr`]), attached to each decoded frame
	/// where the bitstream has none of its own.
	pub hdr: crate::core::HdrMetadata,

	pub codec_state: CodecState,
	pub private: CodecPrivate,
}

impl VideoState {
	/// Gives each video frame the stream's HDR metadata where the
	/// bitstream gave it none (field by field: FFmpeg attaches the
	/// container's side data and lets in-band side data replace it).
	pub fn attach_hdr(&self, frames: &mut [crate::core::Frame]) {
		if self.hdr.is_empty() {
			return;
		}
		for frame in frames {
			if let crate::core::Frame::Video(v) = frame {
				v.hdr = v.hdr.or(self.hdr);
			}
		}
	}
}

/// Codec-private decoder/encoder state (FFmpeg's `priv_data`).
///
/// Stateless codecs (raw, PCM) use [`CodecPrivate::None`]. Codecs that must
/// carry history between packets (e.g. the MP3 bit reservoir and filterbank
/// overlap) get a typed variant here instead of hiding bytes in `buffer`, so
/// the state stays type-checked and `Clone`.
#[derive(Debug, Clone, Default)]
pub enum CodecPrivate {
	#[default]
	None,
	Mp3(Box<crate::codecs::mp3::Mp3DecoderState>),
	Aac(Box<crate::codecs::aac::AacDecoderState>),
	H264(Box<crate::codecs::h264::H264DecoderState>),
	Flac(Box<crate::codecs::flac::FlacDecoderState>),
	Alac(Box<crate::codecs::alac::AlacDecoderState>),
	FlacEncoder(Box<crate::codecs::flac::encoder::FlacEncoderState>),
	AacEncoder(Box<crate::codecs::aac::AacEncoderState>),
	H264Encoder(Box<crate::codecs::h264::H264EncoderState>),
	Opus(Box<crate::codecs::opus::OpusDecoderState>),
	OpusEncoder(Box<crate::codecs::opus::OpusEncoderState>),
	Mp3Encoder(Box<crate::codecs::mp3::encoder::Mp3EncoderState>),
	VorbisEncoder(Box<crate::codecs::vorbis::encoder::VorbisEncoderState>),
	HevcEncoder(Box<crate::codecs::hevc::encoder::HevcEncoderState>),
	Vorbis(Box<crate::codecs::vorbis::VorbisDecoderState>),
	Vp8(Box<crate::codecs::vp8::Vp8DecoderState>),
	Vp9(Box<crate::codecs::vp9::Vp9DecoderState>),
	Vp9Encoder(Box<crate::codecs::vp9::Vp9EncoderState>),
	Ac3(Box<crate::codecs::ac3::Ac3DecoderState>),
	Hevc(Box<crate::codecs::hevc::HevcDecoderState>),
	Mpeg2(Box<crate::codecs::mpeg2::Mpeg2DecoderState>),
	Mpeg4(Box<crate::codecs::mpeg4::Mpeg4DecoderState>),
	Dts(Box<crate::codecs::dts::DtsDecoderState>),
	Mlp(Box<crate::codecs::mlp::MlpDecoderState>),
	Wma(Box<crate::codecs::wma::WmaDecoderState>),
	Image(Box<crate::codecs::image::ImageDecoderState>),
	Pgs(Box<crate::codecs::subtitle::pgs::PgsDecoderState>),
	Dvb(Box<crate::codecs::subtitle::dvb::DvbDecoderState>),
	DvdSub(Box<crate::codecs::subtitle::dvd::DvdSubDecoderState>),
	Captions(Box<crate::codecs::captions::CaptionState>),
	#[cfg(feature = "av1")]
	Av1(Box<crate::codecs::av1::Av1DecoderState>),
	#[cfg(feature = "av1")]
	Av1Encoder(Box<crate::codecs::av1::encoder::Av1EncoderState>),
}

#[derive(Debug, Clone)]
pub struct AudioState {
	pub sample_rate: u32,
	pub channels: Channels,
	pub format: SampleFormat,
	pub layout: SampleLayout,
	pub frame_size: usize,
	pub codec_state: CodecState,

	pub samples_consumed: u64,
	pub samples_produced: u64,

	pub buffer: Vec<u8>,
	pub private: CodecPrivate,
}

/// State of a subtitle decoder: the codec header (ASS `[Script Info]`
/// and styles, WebVTT header), the last cue's timing and, for graphical
/// subtitles, the palettes, objects and regions carried between packets.
#[derive(Debug, Clone)]
pub struct SubtitleState {
	pub codec_state: CodecState,
	pub private: CodecPrivate,
}

#[derive(Debug, Clone)]
pub enum State {
	Audio(AudioState),
	Video(VideoState),
	Subtitle(SubtitleState),
}
