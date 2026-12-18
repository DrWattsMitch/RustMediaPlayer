//! Windows Media Audio v1 and v2 (`wmav1`, `wmav2`) decoders, ported from
//! FFmpeg's `wmadec.c`.

mod core;
pub mod decoder;
mod tables;

pub use self::core::WmaError;
pub use decoder::{WmaDecoder, WmaDecoderState};
