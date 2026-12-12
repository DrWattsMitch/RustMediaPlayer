//! MPEG audio codec support: MP1, MP2 and MP3.
//!
//! * [`header`] — frame header parsing, shared with the MP3 container.
//! * [`decoder`] — Layer I, II and III decoder producing interleaved S16
//!   PCM; one decoder serves the `mp1`, `mp2` and `mp3` codec ids (MP4
//!   files label all three `mp3`, and a stream may in principle switch).
//!
//! Encoding is not implemented; MP3 output is supported by remuxing
//! already-encoded frames (see `container::mp3`).

mod bits;
pub mod decoder;
pub mod header;
mod layer12;
mod layer3;
mod synth;
mod tables;

pub use decoder::{DecodedFrame, Mp3Decoder, Mp3DecoderState};
pub use header::{ChannelMode, FrameHeader, MpegVersion};
