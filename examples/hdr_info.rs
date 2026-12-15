//! Prints the HDR static metadata of the first video stream: what the
//! container declares, then what each decoded frame carries.
//!
//! cargo run --release --example hdr_info -- input.mkv
//!
//! Frame lines use the field names and order of
//! `ffprobe -show_frames -show_entries frame=key_frame:side_data -of compact`,
//! so the two can be diffed.
use rmp::Result;
use rmp::core::traits::*;
use rmp::core::{Frame, HdrMetadata, Ratio, Resolver, StreamKind};
use rmp::io::Input;

fn q(r: Ratio) -> String {
	format!("{}/{}", r.num, r.den)
}

fn describe(hdr: &HdrMetadata) -> String {
	let mut out = String::new();
	if let Some(m) = &hdr.mastering_display {
		out.push_str("|mastering_display");
		if let Some(p) = &m.primaries {
			for (name, c) in ["red", "green", "blue", "white_point"].iter().zip([
				p.rgb[0],
				p.rgb[1],
				p.rgb[2],
				p.white_point,
			]) {
				out.push_str(&format!("|{name}_x={}|{name}_y={}", q(c[0]), q(c[1])));
			}
		}
		if let Some(l) = &m.luminance {
			out.push_str(&format!("|min_luminance={}|max_luminance={}", q(l.min), q(l.max)));
		}
	}
	if let Some(c) = &hdr.content_light {
		out.push_str(&format!(
			"|content_light_level|max_content={}|max_average={}",
			c.max_cll, c.max_fall
		));
	}
	out
}

pub fn main() -> Result<()> {
	let input = std::env::args().nth(1).ok_or("usage: hdr_info <input>")?;
	let mut demuxer = Input::open(&input)?;
	let stream = demuxer
		.streams()
		.iter()
		.find(|s| s.kind == StreamKind::Video)
		.cloned()
		.ok_or("no video stream")?;
	println!("stream{}", describe(&stream.parameters.hdr));
	let decoder = Resolver::new().decoder_for(&stream)?;
	let mut state = decoder.create_state(&stream.parameters);
	let print = |frames: Vec<Frame>| {
		for f in frames {
			if let Frame::Video(v) = f {
				let key = u8::from(v.keyframe == rmp::core::Keyframe::Key);
				println!("frame|key_frame={key}{}", describe(&v.hdr));
			}
		}
	};
	while let Some(packet) = demuxer.read()? {
		if packet.stream_id == stream.id {
			print(decoder.decode(&mut state, packet)?.value);
		}
	}
	print(decoder.flush(&mut state)?.value);
	Ok(())
}
