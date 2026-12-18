//! AVI (Audio Video Interleave, Microsoft's RIFF `AVI ` form) demuxing,
//! including OpenDML ("AVI 2.0") files larger than 1 GiB.
//!
//! FFmpeg: `libavformat/avidec.c`.

pub mod demuxer;
mod probe;

pub use demuxer::AviDemuxer;
pub use probe::AviProbe;
