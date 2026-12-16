#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
	rmp_fuzz::run("decode_text_subtitle", data);
});
