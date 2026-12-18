//! DTS Coherent Acoustics (`dts`) decoding: the core of DTS, DTS-ES and
//! DTS-HD streams.
//!
//! FFmpeg: `libavcodec/dcadec.c`, `dca_core.c`, `dcadsp.c`, `dcadct.c`.

mod core;
pub mod decoder;
pub mod header;
mod tables;

pub use decoder::{DtsDecoder, DtsDecoderState};
pub use header::FrameHeader;
