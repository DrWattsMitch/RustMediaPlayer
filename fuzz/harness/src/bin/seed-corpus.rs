//! Builds seed corpora for every fuzz target from the test fixtures:
//!
//! ```text
//! cargo run --release --manifest-path fuzz/Cargo.toml -p rmp-fuzz-harness --bin seed-corpus -- \
//!     tests/fixtures fuzz/corpus
//! ```
//!
//! Container files go to their demuxer's corpus (and `detect` /
//! `pipeline`); their streams' extradata and first packets go, in the
//! decoder input layout, to the matching decoder's corpus. Seeds are named
//! after the fixture, so rerunning overwrites rather than duplicates.

use rmp_fuzz::{DecoderInput, decode_target_for, demux_target_for, encode_decoder_input};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Largest container file copied as a seed (bigger inputs slow every run).
const MAX_FILE: usize = 512 * 1024;
/// Packets and bytes taken per stream for decoder seeds.
const SEED_PACKETS: usize = 24;
const SEED_BYTES: usize = 128 * 1024;

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
	let Ok(entries) = std::fs::read_dir(dir) else { return };
	for entry in entries.flatten() {
		let path = entry.path();
		if path.is_dir() {
			walk(&path, out);
		} else {
			out.push(path);
		}
	}
}

fn write(corpus: &Path, target: &str, name: &str, data: &[u8]) {
	let dir = corpus.join(target);
	std::fs::create_dir_all(&dir).expect("create corpus directory");
	std::fs::write(dir.join(name), data).expect("write seed");
}

fn main() {
	let args: Vec<String> = std::env::args().skip(1).collect();
	let fixtures = Path::new(args.first().map_or("tests/fixtures", String::as_str));
	let corpus = Path::new(args.get(1).map_or("fuzz/corpus", String::as_str));
	let mut files = Vec::new();
	walk(fixtures, &mut files);
	files.sort();

	let mut counts: BTreeMap<String, usize> = BTreeMap::new();
	for path in files {
		let Ok(data) = std::fs::read(&path) else { continue };
		let name =
			path.strip_prefix(fixtures).unwrap_or(&path).to_string_lossy().replace(['/', '\\'], "_");
		let manifest = match path.extension().and_then(|e| e.to_str()) {
			Some("m3u8") => Some("hls_playlist"),
			Some("mpd") => Some("dash_manifest"),
			_ => None,
		};
		if let Some(target) = manifest {
			write(corpus, target, &name, &data);
			*counts.entry(target.into()).or_default() += 1;
			continue;
		}
		let Some(demuxer_target) = demux_target_for(&data) else { continue };
		if data.len() <= MAX_FILE {
			for target in [format!("demux_{demuxer_target}"), "detect".into(), "pipeline".into()] {
				write(corpus, &target, &name, &data);
				*counts.entry(target).or_default() += 1;
			}
		}

		let head = &data[..data.len().min(4096)];
		let Ok(mut demuxer) =
			rmp::container::detect(head, Box::new(rmp::io::MemoryIo::from_vec(data.clone())))
		else {
			continue;
		};
		let streams = demuxer.streams().streams.clone();
		let mut packets: Vec<Vec<Vec<u8>>> = vec![Vec::new(); streams.len()];
		let mut bytes = vec![0usize; streams.len()];
		for _ in 0..4096 {
			let Ok(Some(packet)) = demuxer.read() else { break };
			let i = packet.stream_id.0;
			if i < streams.len() && packets[i].len() < SEED_PACKETS && bytes[i] < SEED_BYTES {
				bytes[i] += packet.data.len();
				packets[i].push(packet.data);
			}
		}
		for (stream, packets) in streams.iter().zip(packets) {
			let p = &stream.parameters;
			let codec = match p.codec.id.as_str() {
				"rawvideo" => p.pixel_format.as_deref().unwrap_or("yuv420p"),
				id => id,
			};
			let Some((target, variant)) = decode_target_for(codec) else { continue };
			if packets.is_empty() {
				continue;
			}
			let input = DecoderInput {
				variant,
				width: p.width.and_then(|w| u16::try_from(w).ok()).unwrap_or(0),
				height: p.height.and_then(|h| u16::try_from(h).ok()).unwrap_or(0),
				sample_rate: p.sample_rate.unwrap_or(0),
				channels: p.channels.unwrap_or(0),
				bits_per_sample: p.bits_per_sample.unwrap_or(0),
				extradata: p.extradata.clone(),
				packets,
			};
			let target = format!("decode_{target}");
			write(corpus, &target, &format!("{name}.{}", stream.id.0), &encode_decoder_input(&input));
			*counts.entry(target).or_default() += 1;
		}
	}
	// VfW headers as FFmpeg writes them, for a few FourCCs.
	for fourcc in [*b"MPNG", *b"MJPG", *b"H264", *b"XVID"] {
		let header = rmp::container::vfw::put_header(64, 48, fourcc, &[1, 2, 3, 4]);
		write(corpus, "vfw_header", &String::from_utf8_lossy(&fourcc), &header);
		*counts.entry("vfw_header".into()).or_default() += 1;
	}
	for (target, count) in &counts {
		println!("{target:28} {count} seeds");
	}
	let missing: Vec<String> =
		rmp_fuzz::all_targets().into_iter().filter(|t| !counts.contains_key(t)).collect();
	if !missing.is_empty() {
		println!("no fixture seeds (fuzzing starts from scratch): {}", missing.join(", "));
	}
}
