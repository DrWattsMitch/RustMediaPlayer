//! MPEG-2 video (ISO/IEC 13818-2, `mpeg2video`) and MPEG-1 video (ISO/IEC
//! 11172-2, `mpeg1video`) decoding: the video of DVDs, DVB/ATSC broadcast
//! transport streams, SVCDs and VCDs.
//!
//! * [`header`] — sequence/GOP/picture headers and extensions.
//! * [`slice`] — macroblock layer: VLCs, inverse quantisation, motion
//!   vectors, prediction and reconstruction.
//! * [`mc`] — half-sample motion compensation.
//! * [`idct`] — FFmpeg's simple IDCT, so output matches FFmpeg exactly.
//! * [`decoder`] — field pairing, references, display order, concealment.
//!
//! Supported: Simple, Main, High and 4:2:2 profiles (4:2:0, 4:2:2 and 4:4:4
//! chroma), frame and field pictures, every motion type (frame, field,
//! 16×8, dual prime), both quantiser scale types, alternate scan, custom
//! matrices, MPEG-1 streams with full-pel vectors. Not supported:
//! scalable extensions (SNR/spatial/temporal, which no broadcast or disc
//! format uses) and MPEG-1 D pictures (dropped). Pictures are output as
//! coded frames; `repeat_first_field` (3:2 pulldown) is reported, not
//! applied, as FFmpeg does by default.
//!
//! Performance: one allocation per frame, prediction into stack buffers,
//! no per-macroblock allocation; the frame output shares the decoder's
//! planes (no copy).

pub mod decoder;
pub mod header;
pub mod idct;
pub mod mc;
pub mod slice;
mod tables;

pub use decoder::{DecodedPicture, Mpeg2Decoder, Mpeg2DecoderState};
pub use header::{ChromaFormat, PictureType, Sequence};
