//! RMP for the web: a [`wasm_bindgen`] API over RMP's demuxers and software
//! decoders, reading media from memory ([`rmp::io::MemoryIo`]).
//!
//! ```js
//! import init, { Player } from './pkg/rmp_wasm.js';
//! await init();
//! const bytes = new Uint8Array(await (await fetch('clip.mp4')).arrayBuffer());
//! const player = new Player(bytes);
//! console.log(player.duration(), JSON.parse(player.streams()));
//! for (let f; (f = player.nextFrame()); f.free()) {
//!   if (f.kind === 'video') ctx.putImageData(new ImageData(new Uint8ClampedArray(f.rgba()), f.width, f.height), 0, 0);
//!   else if (f.kind === 'audio') queue(f.samples(), f.sampleRate, f.channels); // interleaved f32
//! }
//! ```
//!
//! Build with `wasm-pack build crates/rmp-wasm --target web` (add
//! `RUSTFLAGS="-C target-feature=+simd128"` for RMP's `simd128` kernels;
//! every current browser has it). The build is single-threaded, has no
//! network input (fetch the bytes in JS), and has no AV1, because rav1d
//! doesn't build for `wasm32-unknown-unknown` (it does for `wasm32-wasip1`:
//! enable the `av1` feature there).

use rmp::Message;
use rmp::core::Frame;
use wasm_bindgen::prelude::*;

mod engine;

pub use engine::Engine;

fn js(e: Message) -> JsError {
	JsError::new(&e.to_string())
}

/// A media file held in memory, demuxed and decoded on demand.
#[wasm_bindgen]
pub struct Player(Engine);

#[wasm_bindgen]
impl Player {
	/// Opens `data` (the whole file). Picks the first video, audio and
	/// subtitle stream that RMP can decode.
	#[wasm_bindgen(constructor)]
	pub fn new(data: Vec<u8>) -> std::result::Result<Player, JsError> {
		Engine::open(data).map(Player).map_err(js)
	}

	/// Length in seconds (0 when unknown).
	pub fn duration(&self) -> f64 {
		self.0.duration()
	}

	/// The streams as a JSON array of `{id, kind, codec, width, height,
	/// sampleRate, channels, decoding}`.
	pub fn streams(&self) -> String {
		self.0.streams_json()
	}

	/// The next decoded frame in decode order across the chosen streams,
	/// or `undefined` at the end.
	#[wasm_bindgen(js_name = nextFrame)]
	pub fn next_frame(&mut self) -> std::result::Result<Option<DecodedFrame>, JsError> {
		self.0.next_frame().map(|f| f.map(DecodedFrame)).map_err(js)
	}

	/// Seeks to `seconds` (to the keyframe at or before it, as the
	/// container allows) and resets the decoders.
	pub fn seek(&mut self, seconds: f64) -> std::result::Result<(), JsError> {
		self.0.seek(seconds).map_err(js)
	}
}

/// One decoded video picture, audio block or subtitle cue.
#[wasm_bindgen]
pub struct DecodedFrame(Frame);

#[wasm_bindgen]
impl DecodedFrame {
	/// `"video"`, `"audio"` or `"subtitle"`.
	#[wasm_bindgen(getter)]
	pub fn kind(&self) -> String {
		match &self.0 {
			Frame::Video(_) => "video",
			Frame::Audio(_) => "audio",
			Frame::Subtitle(_) => "subtitle",
		}
		.into()
	}

	/// Presentation time in seconds.
	#[wasm_bindgen(getter)]
	pub fn pts(&self) -> Option<f64> {
		let pts = match &self.0 {
			Frame::Video(v) => v.pts,
			Frame::Audio(a) => a.pts,
			Frame::Subtitle(s) => s.pts,
		};
		pts.map(|t| t.as_seconds())
	}

	#[wasm_bindgen(getter)]
	pub fn width(&self) -> u32 {
		if let Frame::Video(v) = &self.0 { v.width } else { 0 }
	}

	#[wasm_bindgen(getter)]
	pub fn height(&self) -> u32 {
		if let Frame::Video(v) = &self.0 { v.height } else { 0 }
	}

	/// The pixel format (`yuv420`, `nv12`, `rgba`, ...) of a video frame.
	#[wasm_bindgen(getter, js_name = pixelFormat)]
	pub fn pixel_format(&self) -> String {
		match &self.0 {
			Frame::Video(v) => format!("{:?}", v.pixel.format).to_ascii_lowercase(),
			_ => String::new(),
		}
	}

	/// Bits per sample of a video frame (8, 10, 12; samples deeper than 8
	/// bits take two little-endian bytes).
	#[wasm_bindgen(getter)]
	pub fn depth(&self) -> u8 {
		if let Frame::Video(v) = &self.0 { v.pixel.depth } else { 0 }
	}

	#[wasm_bindgen(getter, js_name = planeCount)]
	pub fn plane_count(&self) -> usize {
		if let Frame::Video(v) = &self.0 { v.plane_count() } else { 0 }
	}

	/// Plane `index`'s visible rows, packed with no padding (for a WebGL
	/// texture per plane).
	pub fn plane(&self, index: usize) -> Vec<u8> {
		engine::packed_plane(&self.0, index)
	}

	/// Bytes per row of [`Self::plane`].
	#[wasm_bindgen(js_name = planeRowBytes)]
	pub fn plane_row_bytes(&self, index: usize) -> usize {
		match &self.0 {
			Frame::Video(v) => v.plane(index).map_or(0, |p| p.row_bytes()),
			_ => 0,
		}
	}

	/// The picture as 8-bit RGBA, `width * height * 4` bytes (BT.601, the
	/// converter's default): ready for `ImageData`.
	pub fn rgba(&self) -> std::result::Result<Vec<u8>, JsError> {
		engine::rgba(&self.0).map_err(js)
	}

	/// Audio samples, interleaved `f32` in [-1, 1].
	pub fn samples(&self) -> std::result::Result<Vec<f32>, JsError> {
		engine::samples(&self.0).map_err(js)
	}

	#[wasm_bindgen(getter, js_name = sampleRate)]
	pub fn sample_rate(&self) -> u32 {
		if let Frame::Audio(a) = &self.0 { a.sample_rate } else { 0 }
	}

	#[wasm_bindgen(getter)]
	pub fn channels(&self) -> u8 {
		if let Frame::Audio(a) = &self.0 { a.channels.count() } else { 0 }
	}

	/// A subtitle cue's plain text.
	#[wasm_bindgen(getter)]
	pub fn text(&self) -> String {
		if let Frame::Subtitle(s) = &self.0 { s.text.clone() } else { String::new() }
	}

	/// A subtitle cue's duration in seconds.
	#[wasm_bindgen(getter)]
	pub fn duration(&self) -> Option<f64> {
		if let Frame::Subtitle(s) = &self.0 { s.duration.map(|t| t.as_seconds()) } else { None }
	}
}
