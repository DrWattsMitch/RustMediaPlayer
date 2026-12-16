# RMP fuzz targets

`cargo fuzz` targets for every demuxer, decoder and manifest parser. RMP
builds with `panic = "abort"`, so any panic on untrusted input kills the
host application; these targets find them. Full guide:
[docs/FUZZING_IMAGE_VFW.md](../docs/FUZZING_IMAGE_VFW.md).

```bash
cargo install cargo-fuzz
cargo +nightly fuzz list
cargo run --release -p rmp-fuzz-harness --bin seed-corpus -- ../tests/fixtures corpus
LSAN_OPTIONS=suppressions=$PWD/lsan.supp cargo +nightly fuzz run demux_mkv -- -max_total_time=300

# stable Rust, no libFuzzer: replay reproducers and corpora
cargo run --release -p rmp-fuzz-harness --bin replay -- regressions corpus
```

Crash reproducers go in `regressions/<target>/`; CI replays them on every
push.
