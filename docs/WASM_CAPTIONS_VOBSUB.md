# WebAssembly, closed captions and DVD subtitles

Three additions from the "extend player reach" work (hardware decoding is in
[HW_DECODING.md](HW_DECODING.md)): a wasm32 build with a JavaScript API,
CEA-608/708 closed captions, and DVD subpictures (VobSub).

## WebAssembly

RMP builds for `wasm32-unknown-unknown` (browsers) and `wasm32-wasip1`
(Node, wasmtime). What changed:

* **Features.** `default = ["av1", "http", "threads"]`. `http` gates
  reqwest (no sockets in wasm: fetch bytes in JS). `threads` gates the
  thread pools: `codecs::threading::THREADS` is false without the feature
  or on any wasm target, and `MAX_THREADS` is 1 there, so every
  slice/frame-threaded decoder and encoder runs inline. `crates/rmp-cli`
  forwards `http` and `threads` so the CLI keeps them when built alone.
* **rav1d.** Its asm feature is only enabled off wasm (a target-specific
  dependency entry in the root `Cargo.toml`). rav1d doesn't build for
  `wasm32-unknown-unknown` (its `libc` is empty there), so AV1 is off in
  the browser build. It builds and runs on `wasm32-wasip1`.
* **SIMD.** `src/simd/wasm.rs` is a `simd128` backend for the
  `simd::Backend` kernels (`core::arch::wasm32`), picked when the build
  has `-C target-feature=+simd128`. Without it the scalar kernels run.
* **`crates/rmp-wasm`.** A `wasm-bindgen` API over `MemoryIo`:
  `new Player(bytes)`, `duration()`, `streams()` (JSON), `nextFrame()`,
  `seek(seconds)`. A `DecodedFrame` gives `kind`, `pts`, `width`,
  `height`, `pixelFormat`, `depth`, `planeCount`, `plane(i)`,
  `planeRowBytes(i)`, `rgba()`, `samples()` (interleaved f32),
  `sampleRate`, `channels`, `text` and `duration`. The logic is plain Rust
  in `engine.rs`, so it is tested natively too.

Build and use:

```sh
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/rmp-wasm --target web --release
# or: cargo build -p rmp-wasm --target wasm32-unknown-unknown --release
#     wasm-bindgen --target web --out-dir pkg target/wasm32-unknown-unknown/release/rmp_wasm.wasm
```

The release module is about 2.8 MB. Running the library's own tests in
wasm uses Node's WASI:

```sh
rustup target add wasm32-wasip1
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings $PWD/tools/wasi-run.mjs" \
RUSTFLAGS="-C target-feature=+simd128" cargo test --release --lib --target wasm32-wasip1
```

Tests that spawn threads or rely on unwinding (`should_panic`, wasm is
`panic=abort`) are `#[ignore]`d on wasm. Checked so far: the whole lib
suite passes under WASI with simd128, and H.264, VP9 and HEVC output
through the wasm-bindgen `Player` in Node is bit-exact with native RMP.

`cargo test --workspace` links `rmp-wasm`'s cdylib natively, with AV1
switched on by feature unification. rav1d's x86-64 asm only links into an
ELF shared library with `-Bsymbolic`, which `crates/rmp-wasm/build.rs`
adds on Linux/BSD/Android.

## Closed captions (CEA-608 / CEA-708)

FFmpeg: `ccaption_dec.c` (608), the A/53 extraction in `h264_sei.c`,
`hevc_sei.c` and `mpeg12dec.c`, and `-f lavfi movie=...[out+subcc]`.

* **Where captions come from** (`codecs::captions::extract`): `cc_data`
  triplets in H.264 and HEVC SEI (ITU-T T.35, ATSC `GA94`), MPEG-2 user
  data (`GA94`, SCTE-20 and the DVD `CC` format), and MP4/MOV `c608` tracks
  (`cdat`/`cdt2` atoms).
* **`CaptionDemuxer`** (`container::captions`) wraps any demuxer. It looks
  at up to 600 video packets for captions and adds `eia_608` (CC1) and, when
  present, `eia_708` (service 1) streams. Captions are reordered from decode
  to presentation order (16-packet window). `::decoded` turns them into
  `subrip` streams instead, ready for `.srt`, `.vtt` or Matroska.
  `Input::with_captions()` and `with_decoded_captions()` are the entry points.
* **CEA-608** (`captions::cea608`) is a port of FFmpeg's decoder in its
  buffered mode: pop-on, roll-up 2/3/4, paint-on, PACs, mid-row codes,
  special, extended and tab characters, emitted as ASS (`{\an7}`, italics,
  underline, colours).
* **CEA-708** (`captions::cea708`) decodes DTVCC service 1 to plain text:
  the window commands (DFx, CWx, CLW, DSW, HDW, TGW, DLW, SPL, RST) and the
  G0/G1/G2 sets. Pen styling isn't rendered.
* **CLI:** `rmp -extract_cc -i in.mp4 out.srt` writes the decoded captions
  (FFmpeg needs the `movie=...[out+subcc]` lavfi trick for this). `.srt`,
  `.vtt` and `.ass` outputs take the first subtitle stream only.

Tests: `tests/fixtures/captions/` (see its README). Cue text and timing
equal FFmpeg's SRT for an H.264 stream with B-frames and for a `c608`
MOV, apart from FFmpeg's `<font face="Monospace">` wrapper and CRLF.

Known difference: for MPEG-TS input RMP keeps the stream's start time in
cue times (+1.467 s on the test file) where FFmpeg rebases to zero. That is
RMP's transcode behaviour in general (no start-time normalisation), not
something specific to captions.

## DVD subtitles (VobSub)

FFmpeg: `dvdsubdec.c`, and the `vobsub` demuxer in `mpeg.c`.

* **Decoder** (`codecs::subtitle::dvd`, `dvd_subtitle`): subpicture units
  with their two RLE fields, display control sequences (start/stop delay,
  colour and alpha maps, coordinates), the 16-colour palette from the
  extradata's `palette:` line (or FFmpeg's greyscale guess without one),
  the canvas from `size:`, and HD-DVD's 8-bit variant. Bitmaps are cropped to
  their visible pixels. SPUs split over several packets are joined, keeping
  the first piece's timestamp. Frames are `SubtitleFormat::Bitmap`, like
  PGS and DVB.
* **`.idx` + `.sub`** (`container::vobsub`): `Input::open("movie.idx")`
  recognises the index by its first line and opens `movie.sub` next to it
  (a local file or a URL). One stream per `id:` with timestamps, its
  language and `alt:` title, `delay:` applied, `langidx:` marked as the
  default. The header lines become the extradata. Each packet is one whole
  SPU gathered from the `.sub` file's private-stream-1 PES packets.
* **VOB / MPEG-PS**: private stream 1 sub-ids `0x20` to `0x3f` are now
  `dvd_subtitle` streams (before, they were dropped).
* **Matroska**: `S_VOBSUB` tracks with **zlib content compression**
  (`ContentCompAlgo` 0, what mkvmerge writes by default) are now read,
  frames and compressed `CodecPrivate` alike. Before, those tracks were
  skipped. This applies to any track type that uses zlib.

Tests (`tests/codecs/bitmap_subtitle_test.rs`): `tools/gen_vobsub.py`
writes a two-language `.idx`/`.sub` pair (an SPU split over packs,
translucent alpha, a margin to crop, a stop-only SPU, a negative `delay:`).
FFmpeg remuxed it to VOB and Matroska, and mkvmerge to zlib-compressed
Matroska. Each decoded subpicture, composited on black, equals FFmpeg's
`overlay` render byte for byte, from the `.idx`, from both Matroska files,
and through `Input::open`. The VOB has no palette (DVDs keep it in the
IFO), so only its timing and shapes are checked.
