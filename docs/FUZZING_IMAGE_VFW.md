# Fuzzing, still-image input and Matroska VfW tracks in RMP

This batch adds three things: `cargo fuzz` targets for every demuxer,
decoder and manifest parser, run in CI; a still-image demuxer, so
`rmp -i cover.jpg` works; and Matroska's Video for Windows compatibility
tracks (`V_MS/VFW/FOURCC`), which carry PNG and Motion JPEG from AVI
remuxes. Read it before changing `fuzz/`, `src/container/image.rs`,
`src/container/vfw.rs` or the VfW parts of `src/container/mkv/tracks.rs`.

---

## 1. What was added

| Area | Capability | Entry point |
| --- | --- | --- |
| **Fuzz targets** | 41 `cargo fuzz` targets: 17 demuxers, 19 decoders, the probe chain, demux→decode pipeline, HLS playlists, DASH manifests, `BITMAPINFOHEADER`s. | `fuzz/fuzz_targets/*.rs`, harness `fuzz/harness` (`rmp_fuzz`) |
| **Fuzz CI** | `replay` job (stable): target list check, committed crash reproducers, fixture seeds. `fuzz` job (nightly + ASan): 4 shards, 60 s per target on PRs/pushes, 10 min nightly, cached corpus, crash artifacts uploaded. | `.github/workflows/fuzz.yml` |
| **Seeds / replay** | `seed-corpus` turns `tests/fixtures` into per-target seeds (container files, and decoder inputs with real extradata and packets); `replay` runs saved inputs on stable Rust. | `fuzz/harness/src/bin/` |
| **Image input** | JPEG / PNG files as an input: one `mjpeg` / `png` video stream with the frame size from the header, one key-frame packet per image; back-to-back images split at 25 fps (FFmpeg's `jpeg_pipe` / `png_pipe`), junk between them skipped, frame seeking. | `container::image::{ImageDemuxer, ImageProbe}`, `container::detect` |
| **VfW in Matroska** | `V_MS/VFW/FOURCC` tracks are named by the `BITMAPINFOHEADER` FourCC (MJPEG, PNG, H.264, HEVC, VP8/9, AV1, MPEG-1/2, MPEG-4 Part 2), frame size taken from it when the track has none, extradata after its 40 bytes, `codec_tag` in stream metadata. Unknown FourCCs become the lower-cased tag. | `container::vfw`, `mkv::tracks::parse_entry` |
| **PNG into Matroska** | PNG has no native Matroska ID; the muxer writes it as FFmpeg does, a VfW track with an `MPNG` header. | `mkv::tracks::mux_codec` |

Bugs the first local fuzzing pass found and fixed (each has a unit test and
a reproducer in `fuzz/regressions/<target>/`):

| Target | Bug | Fix |
| --- | --- | --- |
| `decode_image` | JPEG `Huffman::new` checked over-subscription only after a whole code length, so a bad DHT indexed past the fast lookup table: **panic** (any JPEG cover art, any MJPEG stream). | The check runs before each code is used. |
| `hls_playlist` | `parse_iv` sliced the IV string by byte; a non-ASCII `IV=0x…` split a UTF-8 character: **panic** on a hostile playlist. | ASCII hex digits only. |
| `demux_ass` | `parse_time` multiplied a huge hour field: an overflow, i.e. a silently wrong cue time in release builds. | Checked arithmetic; the line is rejected. |
| `decode_av1`, `pipeline` | LeakSanitizer: rav1d 1.1.0's C API leaks ~48 bytes (an empty ITU-T T.35 `Arc`) per `dav1d_get_picture` and `dav1d_picture_unref`. Upstream, not RMP's glue. | Suppressed for those two functions only (`fuzz/lsan.supp`); remove when rav1d is upgraded. |

## 2. Fuzzing

### Why

The release profile has `panic = "abort"`. A slice index out of range, an
`unwrap` on bad data or an overflow in a debug build is not an error the
host app can handle: it ends the process. Every path that reads untrusted
bytes must return `Err` instead, and fuzzing is how we find the ones that
don't.

### Layout

```text
fuzz/
  Cargo.toml          cargo-fuzz crate, own workspace (excluded from RMP's)
  fuzz_targets/       one 3-line file per target: rmp_fuzz::run("<name>", data)
  harness/            rmp-fuzz-harness: all target logic (stable Rust)
    src/lib.rs        DEMUXERS, DECODERS, OTHERS tables and run()
    src/bin/replay.rs       runs saved inputs; --check-targets
    src/bin/seed-corpus.rs  fixtures → corpus/<target>/
  regressions/<target>/     crash reproducers, replayed in CI forever
  lsan.supp           LeakSanitizer suppressions (upstream leaks only)
```

All logic lives in the harness library so the same code runs under
libFuzzer (nightly) and under `replay` (stable, every PR). The fuzz crate
is its own workspace because libFuzzer needs nightly and sanitizer flags
the main build must not see.

### What each kind of target does

- **`demux_<name>`** opens the input with that demuxer directly (no
  probing, so a format's parser is reached even when its probe would
  reject the bytes), reads up to 512 packets, then seeks to 0.5 s, 0,
  10⁹ s and NaN, reading 16 packets after each successful seek.
- **`decode_<name>`** reads a 13-byte header (codec variant, width,
  height, sample rate, channels, bits per sample, extradata length), the
  extradata, then length-prefixed packets — see the `rmp_fuzz` crate docs.
  The fuzzer controls the stream parameters and configuration as well as
  the payload. Up to 64 packets are decoded, then `flush`; every output
  frame is read in full (planes row by row, `VideoFrame::data`), as a
  renderer would. Width and height are capped at 4096 so runs stay fast;
  oversized frames come from real containers in `pipeline`.
- **`detect`** runs `container::detect` on the first 4 KiB, then drives
  whichever demuxer it picks.
- **`pipeline`** probes, demuxes and decodes every stream with the
  resolver's decoder: parameter combinations only a container produces.
- **`hls_playlist`**, **`dash_manifest`**: the manifest parsers (the DASH
  segment expansion needs the network for `sidx` and is not covered).
- **`vfw_header`**: `BITMAPINFOHEADER` parsing.

### Adding a target

1. Add the demuxer to `DEMUXERS`, or the codec IDs to `DECODERS`, in
   `fuzz/harness/src/lib.rs` (and to `demux_target_for` /
   `decode_target_for` so seeds are generated).
2. Add `fuzz/fuzz_targets/<name>.rs` (copy any other) and its `[[bin]]`
   in `fuzz/Cargo.toml`.
3. `replay --check-targets` fails CI if 1 and 2 disagree.

### Running locally

```bash
rustup toolchain install nightly
cargo install cargo-fuzz
cd fuzz
cargo run --release -p rmp-fuzz-harness --bin seed-corpus -- ../tests/fixtures corpus
LSAN_OPTIONS=suppressions=$PWD/lsan.supp \
  cargo +nightly fuzz run decode_h264 -- -max_total_time=300 -rss_limit_mb=2560
```

The fuzz profile keeps **overflow checks on**: an overflow that wraps
silently in release usually becomes a wrong size and then a bad index.
Treat overflow reports as bugs (the ASS one above was one).

### When CI finds a crash

1. Download the `fuzz-artifacts-shard-N` artifact; the file is
   `<target>/crash-<hash>`.
2. Reproduce on stable: `cargo run --release --manifest-path fuzz/Cargo.toml
   -p rmp-fuzz-harness --bin replay -- <dir>` with the file in
   `<dir>/<target>/`, or `cargo +nightly fuzz run <target> <file>`.
3. Fix it to return `Err`, add a unit test next to the fix, and copy the
   input to `fuzz/regressions/<target>/` so the stable `replay` job keeps
   checking it.

`-rss_limit_mb=2560` and `-timeout=20` are part of the contract: an input
that makes RMP allocate gigabytes or spin for seconds hurts a host app as
much as a panic. Fix those by bounding sizes from the file (see
`MAX_IMAGE_BYTES` and `MAX_CODEC_PRIVATE` for the pattern).

## 3. Still-image input

FFmpeg: `img2dec.c` (`jpeg_pipe`, `png_pipe`), `mjpeg_parser.c`.

`container::detect` tries `ImageProbe` right after Y4M: a JPEG SOI followed
by a marker (`FF D8 FF`) or the 8-byte PNG signature. Neither is a valid
start for any later format.

The demuxer reads the input into a buffer and cuts one image at a time:

- **PNG**: chunk walk (`length`, `type`, data, CRC) up to and including
  `IEND`. Lengths over 2³¹−1 are invalid.
- **JPEG**: marker segments; after SOS the entropy-coded data is scanned
  for the next `FF xx` that is not stuffing (`FF 00`), a restart
  (`FF D0`–`D7`) or fill (`FF FF`); the image ends after EOI. A new SOI
  before EOI cuts the truncated image there.

When the end isn't buffered yet the buffer doubles (min 64 KiB), so the
re-scans stay linear; a single image over 256 MiB is an error. At end of
input a partial image is returned whole (the decoder reports the damage).
Bytes between images that don't start a new one are dropped.

Packets get pts `n` in a 1/25 time base (FFmpeg's default image rate).
Width and height come from `IHDR` or the first SOF marker. A file that is
exactly one image reports a one-frame duration. Seeking rewinds and skips
images, since there is no index.

`rmp -i cover.jpg` lists the stream; `rmp -i cover.jpg out.y4m` decodes it;
`rmp -i cover.png out.mkv` stream-copies it into Matroska (VfW, below).
Output to image files is not implemented.

## 4. Video for Windows tracks in Matroska

FFmpeg: `ff_get_bmp_header` / `ff_put_bmp_header`, `ff_codec_bmp_tags`
(`riff.c`), and the `V_MS/VFW/FOURCC` paths of `matroskadec.c` /
`matroskaenc.c`.

A `V_MS/VFW/FOURCC` track's `CodecPrivate` is a `BITMAPINFOHEADER`:
`biSize`, `biWidth`, `biHeight` (negative = top-down), `biPlanes`,
`biBitCount`, `biCompression` (the FourCC), and 20 more bytes; anything
after the 40 bytes is the codec's extradata. RMP:

- maps the FourCC through the subset of `ff_codec_bmp_tags` covering its
  decoders, exact first, then ignoring ASCII case (as `ff_codec_get_id`);
- uses `biWidth`/`|biHeight|` only when the track has no `PixelWidth` /
  `PixelHeight`;
- strips the header from the extradata and records the FourCC as
  `codec_tag` (and keeps `matroska_codec_id`);
- leaves the track playable but undecodable (named after the FourCC) when
  the FourCC is unknown, and keeps the old behaviour when the header is
  shorter than 40 bytes.

AVI Motion JPEG frames often omit their Huffman tables (`AVI1`); the JPEG
decoder already falls back to the standard tables. Interlaced AVI MJPEG
with two fields per packet decodes the first field only.

On output, codecs without a native Matroska ID that FFmpeg wraps — PNG,
with FourCC `MPNG` — get a `BITMAPINFOHEADER` (one plane, 24 bits, the
codec extradata after it). Motion JPEG keeps the native `V_MJPEG`. WebM
refuses both. FFmpeg reads RMP's PNG-in-Matroska output as `png` / `MPNG`.

### Tests

- `container::image` unit tests: single images, concatenated JPEGs/PNGs
  with junk, truncation, seeking. `container::vfw`: header round trip,
  FourCC case, top-down height, bad headers.
- `tests/container/mkv/demuxer_test.rs`: `png_vfw.mkv` (FFmpeg-made) packets
  match `ffprobe` and decode to FFmpeg's RGB; a synthetic mkvmerge-style
  MJPEG VfW track (no `Video` element, negative height, extradata);
  unknown FourCC.
- `tests/container/mkv/muxer_test.rs`: PNG round trip through the wrapper;
  a PNG file opened with the image demuxer muxes into Matroska.
- `tests/container/detect_test.rs`, `crates/rmp-cli/tests/cli.rs`: detection and
  `rmp -i` on images.
- Fixture commands are in `tools/make_fixtures.sh` (`png_vfw.mkv`).
