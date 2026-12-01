//! The processing layer between decoders and encoders: what FFmpeg's
//! `libswresample` and `libswscale` do.
//!
//! * [`audio`] — sample format, layout, channel remix, sample rate.
//! * [`dither`] — dither and noise shaping when audio is rounded to integers.
//! * [`video`] — pixel format, colour matrix and range, scaling.
//! * [`filter`] — `libavfilter`'s crop, pad, yadif, fps, overlay and
//!   loudnorm, in FFmpeg's `-vf` / `-af` syntax.
//!
//! See `docs/MKV_FLAC_OPUS_PROCESSING.md` and `docs/FILTERS.md`.

pub mod audio;
pub mod dither;
pub mod filter;
pub mod video;

pub use audio::{AudioConverter, AudioSpec};
pub use dither::{Dither, DitherMethod};
pub use filter::{AudioChain, AudioFilter, VideoChain, VideoFilter, VideoLink};
pub use video::{ColorMatrix, Range, ScaleFilter, VideoConverter, VideoOptions, VideoSpec};
