//! MLP (Meridian Lossless Packing) and Dolby TrueHD decoders, ported from
//! FFmpeg's `mlpdec.c`. Both are lossless, so output is bit-exact.

mod core;
pub mod decoder;
pub mod header;
mod tables;

pub use self::core::{Kind, MlpError};
pub use decoder::{MlpDecoder, MlpDecoderState};
pub use header::MajorSync;
