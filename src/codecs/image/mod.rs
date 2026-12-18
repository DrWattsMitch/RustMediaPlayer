//! Still images: JPEG ([`jpeg`]) and PNG ([`png`]) decoding, for cover art
//! (ID3 `APIC`, MP4 `covr`, FLAC/Vorbis `PICTURE`, Matroska attachments,
//! all surfaced as [`crate::core::AttachedImage`]) and for Motion JPEG and
//! PNG video streams (`mjpeg`, `png`).
//!
//! [`decode`] sniffs the format and returns an [`Image`] in the file's own
//! layout (planar Y'CbCr for JPEG, RGB(A)/grey for PNG), which converts
//! to a [`VideoFrame`] without loss or to straight RGBA for display
//! ([`Image::to_rgba`]). A player showing cover art usually wants:
//!
//! ```no_run
//! # fn show(_: u32, _: u32, _: &[u8]) {}
//! # let metadata = rmp::core::Metadata::default();
//! if let Some(cover) = metadata.images.first() {
//!     if let Ok(image) = cover.decode() {
//!         show(image.width, image.height, &image.to_rgba());
//!     }
//! }
//! ```
//!
//! FFmpeg: `libavcodec/mjpegdec.c`, `libavcodec/pngdec.c`.

pub(crate) mod inflate;
pub mod jpeg;
pub mod png;

use crate::core::{
	self, CodecPrivate, CodecState, DecodeOut, Frame, Keyframe, Packet, Parameters, Pixel,
	PixelFormat, State, Time, VideoFrame, VideoState,
};
use std::collections::VecDeque;
use std::sync::mpsc;

use crate::codecs::threading::{WorkerPool, default_threads};
use crate::message::{Message, Result};

/// Sample layout of a decoded [`Image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
	/// 8-bit greyscale.
	Gray,
	/// 16-bit greyscale, little-endian.
	Gray16,
	/// Interleaved 8-bit R, G, B.
	Rgb,
	/// Interleaved 8-bit R, G, B, A (straight alpha).
	Rgba,
	/// Planar full-range (JFIF) Y'CbCr, chroma halved both ways.
	Yuv420,
	/// Chroma halved horizontally.
	Yuv422,
	/// Chroma at full resolution.
	Yuv444,
	/// Chroma quartered horizontally.
	Yuv411,
}

impl ImageFormat {
	/// Chroma subsampling shifts (x, y) of the planar formats.
	pub fn chroma_shift(self) -> (usize, usize) {
		match self {
			Self::Yuv420 => (1, 1),
			Self::Yuv422 => (1, 0),
			Self::Yuv411 => (2, 0),
			_ => (0, 0),
		}
	}

	/// The matching video pixel format.
	pub fn pixel(self) -> Pixel {
		let (depth, format) = match self {
			Self::Gray => (8, PixelFormat::Gray),
			Self::Gray16 => (16, PixelFormat::Gray),
			Self::Rgb => (8, PixelFormat::RGB24),
			Self::Rgba => (8, PixelFormat::RGBA),
			Self::Yuv420 => (8, PixelFormat::YUV420),
			Self::Yuv422 => (8, PixelFormat::YUV422),
			Self::Yuv444 => (8, PixelFormat::YUV444),
			Self::Yuv411 => (8, PixelFormat::YUV411),
		};
		Pixel { depth, format }
	}
}

/// A decoded still image: packed planes (planar formats) or interleaved
/// samples, no padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
	pub width: u32,
	pub height: u32,
	pub format: ImageFormat,
	pub data: Vec<u8>,
}

/// Which still-image format `data` is, by its signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
	Jpeg,
	Png,
}

pub fn sniff(data: &[u8]) -> Option<Kind> {
	if jpeg::is_jpeg(data) {
		Some(Kind::Jpeg)
	} else if png::is_png(data) {
		Some(Kind::Png)
	} else {
		None
	}
}

/// Decodes a JPEG or PNG file.
pub fn decode(data: &[u8]) -> Result<Image> {
	let result = match sniff(data) {
		Some(Kind::Jpeg) => jpeg::decode(data),
		Some(Kind::Png) => png::decode(data),
		None => return Err(Message::Unsupported("not a JPEG or PNG image".into())),
	};
	result.map_err(Message::Codec)
}

/// Full-range (JFIF) Y'CbCr to RGB, BT.601 coefficients, 16-bit fixed
/// point.
pub fn ycbcr_full_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
	let (y, cb, cr) = (i32::from(y) << 16, i32::from(cb) - 128, i32::from(cr) - 128);
	let c = |v: i32| ((v + (1 << 15)) >> 16).clamp(0, 255) as u8;
	[c(y + 91_881 * cr), c(y - 22_554 * cb - 46_802 * cr), c(y + 116_130 * cb)]
}

impl Image {
	/// The image as a [`VideoFrame`] (a key frame) in its own format. JPEG
	/// Y'CbCr planes are full range, like FFmpeg's `yuvj*` formats.
	pub fn to_frame(self, pts: Option<Time>) -> VideoFrame {
		let pixel = self.format.pixel();
		VideoFrame::from_packed(self.data, self.width, self.height, pixel, Keyframe::Key, pts)
	}

	/// The image as straight-alpha RGBA, 4 bytes per pixel (chroma is
	/// upsampled by sample replication; 16-bit grey keeps its high byte).
	pub fn to_rgba(&self) -> Vec<u8> {
		let (w, h) = (self.width as usize, self.height as usize);
		let mut out = Vec::with_capacity(w * h * 4);
		match self.format {
			ImageFormat::Gray => {
				self.data.iter().take(w * h).for_each(|&g| out.extend_from_slice(&[g, g, g, 255]))
			}
			ImageFormat::Gray16 => self
				.data
				.chunks_exact(2)
				.take(w * h)
				.for_each(|g| out.extend_from_slice(&[g[1], g[1], g[1], 255])),
			ImageFormat::Rgb => self
				.data
				.chunks_exact(3)
				.take(w * h)
				.for_each(|p| out.extend_from_slice(&[p[0], p[1], p[2], 255])),
			ImageFormat::Rgba => out.extend_from_slice(&self.data[..(w * h * 4).min(self.data.len())]),
			_ => {
				let (sx, sy) = self.format.chroma_shift();
				let (cw, ch) = (w.div_ceil(1 << sx), h.div_ceil(1 << sy));
				let (luma, chroma) = self.data.split_at((w * h).min(self.data.len()));
				let (cb, cr) = chroma.split_at((cw * ch).min(chroma.len()));
				for y in 0..h {
					for x in 0..w {
						let ci = (y >> sy) * cw + (x >> sx);
						let px = ycbcr_full_to_rgb(
							luma[y * w + x],
							cb.get(ci).copied().unwrap_or(128),
							cr.get(ci).copied().unwrap_or(128),
						);
						out.extend_from_slice(&[px[0], px[1], px[2], 255]);
					}
				}
			}
		}
		out
	}
}

impl core::AttachedImage {
	/// Decodes the image (JPEG or PNG, whatever its MIME type says).
	pub fn decode(&self) -> Result<Image> {
		decode(&self.data)
	}
}

/// [`core::Decoder`] for Motion JPEG (`mjpeg`) and PNG (`png`) video
/// streams, and attached-picture streams: each packet is one image.
#[derive(Debug, Clone, Default)]
pub struct ImageDecoder;

impl ImageDecoder {
	pub fn new() -> Self {
		Self
	}

	pub fn handles(codec: &str) -> bool {
		matches!(codec, "mjpeg" | "jpeg" | "jpg" | "png")
	}
}

/// Frame threads for image streams (Motion JPEG): every picture is
/// independent, so up to `threads` pictures are decoded at once on a
/// worker pool and come out in packet order, `threads - 1` packets late
/// (FFmpeg's frame threading for intra-only codecs). The first packet is
/// decoded at once, so a single still image comes out without a flush.
#[derive(Debug)]
pub struct ImageDecoderState {
	threads: usize,
	pool: Option<std::sync::Arc<WorkerPool>>,
	/// Pictures being decoded, oldest first, with their timestamps.
	pending: VecDeque<(mpsc::Receiver<Result<Image>>, Option<Time>)>,
	/// Packets decoded so far.
	packets: u64,
}

impl ImageDecoderState {
	pub fn new(threads: usize) -> Self {
		Self { threads: threads.max(1), pool: None, pending: VecDeque::new(), packets: 0 }
	}

	/// Starts decoding `data`; returns the oldest pictures whose turn has
	/// come (all of them when `threads` is 1).
	fn decode(&mut self, data: Vec<u8>, pts: Option<Time>) -> Vec<(Result<Image>, Option<Time>)> {
		self.packets += 1;
		if self.threads <= 1 || (self.packets == 1 && self.pending.is_empty()) {
			return vec![(decode(&data), pts)];
		}
		let threads = self.threads;
		let pool = self.pool.get_or_insert_with(|| WorkerPool::new(threads, "image"));
		let (tx, rx) = mpsc::sync_channel(1);
		pool.submit(move || {
			let _ = tx.send(decode(&data));
		});
		self.pending.push_back((rx, pts));
		let mut out = Vec::new();
		while self.pending.len() >= threads {
			out.extend(self.take_oldest());
		}
		out
	}

	/// Waits for the oldest picture in flight.
	fn take_oldest(&mut self) -> Option<(Result<Image>, Option<Time>)> {
		let (rx, pts) = self.pending.pop_front()?;
		// The job always sends unless it panicked, which aborts the process
		// (`panic = "abort"`).
		let result = rx.recv().unwrap_or(Err(Message::Codec("image: decoder thread failed")));
		Some((result, pts))
	}
}

impl Clone for ImageDecoderState {
	/// A fresh decoder with the same thread count (pictures in flight stay
	/// with the original).
	fn clone(&self) -> Self {
		Self::new(self.threads)
	}
}

fn emit(video: &mut VideoState, image: Image, pts: Option<Time>) -> Frame {
	video.width = image.width;
	video.height = image.height;
	video.pixel = image.format.pixel();
	video.has_keyframe = true;
	Frame::Video(image.to_frame(pts))
}

impl core::Decoder for ImageDecoder {
	fn create_state(&self, parameters: &Parameters) -> State {
		State::Video(VideoState {
			width: parameters.width.unwrap_or(0),
			height: parameters.height.unwrap_or(0),
			pixel: Pixel { depth: 8, format: PixelFormat::YUV420 },
			reorder: Vec::new(),
			has_keyframe: false,
			hdr: parameters.hdr,
			codec_state: CodecState {
				extradata: parameters.extradata.clone(),
				pts: None,
				dts: None,
				last_pts: None,
			},
			private: CodecPrivate::Image(Box::new(ImageDecoderState::new(default_threads()))),
		})
	}

	fn decode(&self, state: &mut State, packet: Packet) -> Result<DecodeOut> {
		let State::Video(video) = state else {
			return Err(Message::Codec("image decoder requires a video state"));
		};
		if !matches!(video.private, CodecPrivate::Image(_)) {
			video.private = CodecPrivate::Image(Box::new(ImageDecoderState::new(default_threads())));
		}
		let CodecPrivate::Image(dec) = &mut video.private else {
			return Err(Message::Codec("image decoder state missing"));
		};
		let done = dec.decode(packet.data, packet.pts);
		let mut frames = Vec::with_capacity(done.len());
		for (result, pts) in done {
			frames.push(emit(video, result?, pts));
		}
		Ok(DecodeOut { value: frames })
	}

	/// Returns the pictures still being decoded. One that failed is left
	/// out (its error can no longer be tied to a packet).
	fn flush(&self, state: &mut State) -> Result<DecodeOut> {
		let State::Video(video) = state else { return Ok(DecodeOut { value: Vec::new() }) };
		let mut done = Vec::new();
		if let CodecPrivate::Image(dec) = &mut video.private {
			while let Some(d) = dec.take_oldest() {
				done.push(d);
			}
			dec.packets = 0;
		}
		let frames =
			done.into_iter().filter_map(|(r, pts)| r.ok().map(|i| emit(video, i, pts))).collect();
		Ok(DecodeOut { value: frames })
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn full_range_conversion() {
		assert_eq!(ycbcr_full_to_rgb(0, 128, 128), [0, 0, 0]);
		assert_eq!(ycbcr_full_to_rgb(255, 128, 128), [255, 255, 255]);
		assert_eq!(ycbcr_full_to_rgb(76, 85, 255), [254, 0, 0]);
	}
}
