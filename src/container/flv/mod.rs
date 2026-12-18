//! FLV (Flash Video) demuxing, including Enhanced FLV (HEVC, AV1 and VP9
//! signalled by FourCC).
//!
//! FFmpeg: `libavformat/flvdec.c`.

mod amf;
pub mod demuxer;
mod probe;

pub use demuxer::FlvDemuxer;
pub use probe::FlvProbe;
