//! The cdylib is only meant for wasm, but `cargo test --workspace` links it
//! natively too. There, feature unification turns on rmp's `av1` (rav1d
//! with its asm), whose x86-64 objects reference rav1d's tables with
//! PC-relative relocations. Those only link into an ELF shared library
//! when its own symbols bind locally, hence `-Bsymbolic` there.
fn main() {
	let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
	if matches!(os.as_str(), "linux" | "android" | "freebsd") {
		println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");
	}
}
