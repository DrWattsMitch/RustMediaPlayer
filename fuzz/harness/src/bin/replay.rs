//! Runs saved fuzz inputs through the harness without libFuzzer, so crash
//! reproducers and corpora can be checked on stable Rust:
//!
//! ```text
//! cargo run --release --manifest-path fuzz/Cargo.toml -p rmp-fuzz-harness --bin replay -- <dir>...
//! ```
//!
//! Each `<dir>` holds one subdirectory per target (`fuzz/regressions`,
//! `fuzz/corpus`, `fuzz/artifacts`); every file in `<dir>/<target>/` is run
//! through that target. A panic aborts with the input's path on stderr.
//! `--check-targets <fuzz_targets dir>` instead verifies that every harness
//! target has a `cargo fuzz` target file and the reverse.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn files(dir: &Path) -> Vec<PathBuf> {
	let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
		.into_iter()
		.flatten()
		.flatten()
		.map(|e| e.path())
		.filter(|p| p.is_file())
		.collect();
	out.sort();
	out
}

fn check_targets(dir: &Path) -> ExitCode {
	let mut wanted = rmp_fuzz::all_targets();
	wanted.sort();
	let mut present: Vec<String> = files(dir)
		.iter()
		.filter(|p| p.extension().is_some_and(|e| e == "rs"))
		.filter_map(|p| Some(p.file_stem()?.to_str()?.to_string()))
		.collect();
	present.sort();
	if wanted == present {
		println!("{} fuzz targets, all present", wanted.len());
		return ExitCode::SUCCESS;
	}
	for name in wanted.iter().filter(|n| !present.contains(n)) {
		eprintln!("missing fuzz target file: {}/{name}.rs", dir.display());
	}
	for name in present.iter().filter(|n| !wanted.contains(n)) {
		eprintln!("fuzz target without a harness entry: {name}");
	}
	ExitCode::FAILURE
}

fn main() -> ExitCode {
	let args: Vec<String> = std::env::args().skip(1).collect();
	if args.first().map(String::as_str) == Some("--check-targets") {
		return check_targets(Path::new(args.get(1).map_or("fuzz/fuzz_targets", String::as_str)));
	}
	let targets = rmp_fuzz::all_targets();
	let (mut runs, mut unknown) = (0usize, 0usize);
	for root in &args {
		for target in &targets {
			for path in files(&Path::new(root).join(target)) {
				let Ok(data) = std::fs::read(&path) else { continue };
				// Printed first: under `panic = "abort"` this is the last line
				// before the crash.
				eprintln!("{target}: {}", path.display());
				rmp_fuzz::run(target, &data);
				runs += 1;
			}
		}
		for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
			let name = entry.file_name().to_string_lossy().into_owned();
			if entry.path().is_dir() && !targets.contains(&name) {
				eprintln!("warning: {root}/{name} is not a fuzz target");
				unknown += 1;
			}
		}
	}
	println!("replayed {runs} inputs without a panic");
	if unknown > 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}
