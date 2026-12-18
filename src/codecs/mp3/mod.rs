//! MPEG audio codec support: MP1, MP2 and MP3.
//!
//! * [`header`] — frame header parsing, shared with the MP3 container.
//! * [`decoder`] — Layer I, II and III decoder producing interleaved S16
//!   PCM; one decoder serves the `mp1`, `mp2` and `mp3` codec ids (MP4
//!   files label all three `mp3`, and a stream may in principle switch).
//! * [`encoder`] — MPEG-1 Layer III encoder (CBR, joint stereo).

mod bits;
pub mod decoder;
pub mod encoder;
pub mod header;
mod layer12;
mod layer3;
mod synth;
mod tables;

pub use decoder::{DecodedFrame, Mp3Decoder, Mp3DecoderState};
pub use header::{ChannelMode, FrameHeader, MpegVersion};
