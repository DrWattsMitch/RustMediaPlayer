//! ASF (`.asf`, `.wma`, `.wmv`): Windows Media files. Header objects give
//! the streams (WAVEFORMATEX / BITMAPINFOHEADER) and metadata; data
//! packets carry payloads that may be fragmented, grouped ("compressed")
//! or audio-descrambled, reassembled here into whole media objects.
//!
//! FFmpeg: `libavformat/asfdec_f.c` (the default `asf` demuxer).

mod demuxer;
mod guid;
mod probe;

pub use demuxer::AsfDemuxer;
pub use probe::AsfProbe;
