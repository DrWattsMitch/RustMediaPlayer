//! Raw MLP (`.mlp`) and Dolby TrueHD (`.thd`) elementary streams: one
//! packet per access unit, timed from the major sync's access-unit size.
//!
//! FFmpeg: `libavformat/mlpdec.c` (probe, time base), `rawdec.c` with the
//! `mlp` parser (framing).

mod demuxer;
mod probe;

pub use demuxer::MlpDemuxer;
pub use probe::MlpProbe;
