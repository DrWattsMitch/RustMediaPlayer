//! MPEG-4 Part 2 video (ISO/IEC 14496-2, `mpeg4`): DivX, Xvid, FFmpeg's
//! own `mpeg4` encoder, and the video of many cameras, phones and AVI
//! files of the 2000s.
//!
//! * [`header`] — VOL headers, encoder identification from user data.
//! * [`picture`] — macroblock layer: VLCs, DC/AC prediction, motion
//!   vectors, direct mode, reconstruction.
//! * [`mc`] — half- and quarter-sample motion compensation.
//! * [`gmc`] — global motion compensation (S-VOPs).
//! * [`idct`] — the simple IDCT and Xvid's IDCT, chosen as FFmpeg does.
//! * [`decoder`] — VOP headers and timing, references, display order,
//!   packed B-frames.
//!
//! Supported: Simple and Advanced Simple profiles — I/P/B/S VOPs,
//! quarter-sample motion, global motion compensation (1-3 warping
//! points), interlaced (field) prediction and field DCT, MPEG and H.263
//! quantisation with custom matrices, video packets (resync markers),
//! packed bitstreams, and FFmpeg's encoder-bug workarounds for old DivX,
//! Xvid and libavcodec files. Output matches FFmpeg's (`-cpuflags 0`)
//! bit for bit. Not supported: data partitioning / reversible VLCs,
//! arbitrary shapes, studio profile, and short-header (H.263) streams.

pub mod decoder;
pub mod gmc;
pub mod header;
pub mod idct;
pub mod mc;
pub mod picture;
mod tables;

pub use decoder::{DecodedPicture, Mpeg4Decoder, Mpeg4DecoderState};
