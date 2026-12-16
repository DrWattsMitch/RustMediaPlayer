#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
	rmp_fuzz::run("dash_manifest", data);
});
