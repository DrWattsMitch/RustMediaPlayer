//! Decodes a raw Annex B H.264 or HEVC elementary stream (as the JVT and
//! JCT-VC conformance suites ship them) to planar YUV, like
//! `ffmpeg -f h264|hevc -i in -f rawvideo out.yuv`: 8-bit samples as bytes,
//! deeper samples as 16-bit little-endian.
//!
//! cargo run --release --example annexb_yuv -- h264|hevc in.bit out.yuv
//!
//! The thread count comes from `RMP_THREADS` (default: the CPU count).
//! Damaged pictures are output as decoded (no error policy), as FFmpeg does.
//! Used by `tools/conformance.sh`.
use std::io::Write;

use rmp::codecs::h264::H264DecoderState;
use rmp::codecs::hevc::HevcDecoderState;

pub fn main() -> rmp::Result<()> {
	let args: Vec<String> = std::env::args().skip(1).collect();
	let [codec, input, output] = &args[..] else {
		return Err("usage: annexb_yuv h264|hevc <in> <out.yuv>".into());
	};
	let threads = rmp::codecs::threading::default_threads();
	let data = std::fs::read(input)?;
	let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
	let mut n = 0usize;
	match codec.as_str() {
		"h264" => {
			let mut dec = H264DecoderState::with_threads(&[], threads);
			let mut pictures = dec.decode_packet(&data, None)?;
			pictures.extend(dec.flush());
			for p in &pictures {
				out.write_all(&p.data())?;
			}
			n = pictures.len();
		}
		"hevc" => {
			let mut dec = HevcDecoderState::with_threads(&[], threads);
			let mut pictures = dec.decode_packet(&data, None);
			pictures.extend(dec.drain());
			for p in &pictures {
				out.write_all(&p.data)?;
			}
			n += pictures.len();
		}
		_ => return Err("codec must be h264 or hevc".into()),
	}
	out.flush()?;
	eprintln!("{n} pictures");
	Ok(())
}
