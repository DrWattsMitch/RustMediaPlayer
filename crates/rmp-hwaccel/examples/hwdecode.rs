//! Decodes a file's video on the GPU, falling back to the software decoder.
//!
//! cargo run --release -p rmp-hwaccel --example hwdecode -- input.mp4 [--download]
//!
//! Lists the devices found, says which backend decodes the stream (or why
//! none could), and prints each frame's GPU handle. `--download` reads
//! every frame back, as a transcoder would, and reports the frame rate.
use std::time::Instant;

use rmp::Result;
use rmp::core::traits::*;
use rmp::core::{Resolver, StreamKind};
use rmp::hw::HwStreamConfig;
use rmp::io::Input;

fn main() -> Result<()> {
	let args: Vec<String> = std::env::args().collect();
	let path = args.get(1).ok_or("usage: hwdecode <input> [--download]")?;
	let download = args.iter().any(|a| a == "--download");

	let (devices, unavailable) = rmp_hwaccel::devices();
	for d in &devices {
		println!("device: {}", d.description());
	}
	for e in &unavailable {
		println!("unavailable: {e}");
	}

	let mut demuxer = Input::open(path)?;
	let stream = demuxer
		.streams()
		.iter()
		.find(|s| s.kind == StreamKind::Video)
		.cloned()
		.ok_or("no video stream")?;
	let config = HwStreamConfig::from_stream(&stream);
	if let Ok(c) = &config {
		println!(
			"stream: {} {}x{} profile {:?} {}-bit {:?}, {:?}",
			c.codec.id(),
			c.width,
			c.height,
			c.profile,
			c.bit_depth,
			c.chroma,
			c.packetization
		);
	}
	let mut hw = match config.and_then(|c| rmp::hw::open_first(&devices, &c)) {
		Ok(d) => {
			println!("decoding on {}", d.backend());
			Some(d)
		}
		Err(e) => {
			println!("software fallback: {e}");
			None
		}
	};
	let software = Resolver::new().decoder_for(&stream)?;
	let mut state = software.create_state(&stream.parameters);

	let start = Instant::now();
	let mut frames = 0usize;
	let show = |f: &rmp::hw::GpuFrame, frames: &mut usize| -> Result<()> {
		if *frames < 3 {
			println!(
				"frame {frames}: {}x{} {:?} pts {:?} {:?}",
				f.width,
				f.height,
				f.format,
				f.pts,
				f.native()
			);
		}
		if download {
			f.download()?;
		}
		*frames += 1;
		Ok(())
	};
	while let Some(packet) = demuxer.read()? {
		if packet.stream_id != stream.id {
			continue;
		}
		match hw.as_mut() {
			Some(d) => {
				for f in d.decode(&packet)? {
					show(&f, &mut frames)?;
				}
			}
			None => frames += software.decode(&mut state, packet)?.value.len(),
		}
	}
	match hw.as_mut() {
		Some(d) => {
			for f in d.flush()? {
				show(&f, &mut frames)?;
			}
		}
		None => frames += software.flush(&mut state)?.value.len(),
	}
	let secs = start.elapsed().as_secs_f64();
	println!("{frames} frames in {secs:.2}s ({:.0} fps)", frames as f64 / secs.max(1e-9));
	Ok(())
}
