//! Raw DTS (`.dts`, `.cpt`) elementary streams, in any of the four
//! packings (16- or 14-bit words, either byte order), with or without a
//! DTS-HD extension substream after each core frame.
//!
//! FFmpeg: `libavformat/dtsdec.c` (probe), `rawdec.c` with the `dca`
//! parser (framing).

mod demuxer;
mod probe;

pub use demuxer::DtsDemuxer;
pub use probe::DtsProbe;
