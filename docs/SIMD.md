# SIMD in RMP

This document covers the batch that vectorised RMP's hot loops: a small
audited module of portable vector types (`src/simd/`), runtime CPU
dispatch, and SIMD versions of the H.264, VP9 and audio transform kernels.
Read it before writing a new kernel or touching `src/simd/`.

---

## 1. Design

### One audited module, safe kernels everywhere else

`src/simd/` is the **only** place in the crate that contains `unsafe`.
`lib.rs` sets `#![deny(unsafe_code)]` and allows it just for `mod simd`, so
the compiler enforces the boundary: a kernel cannot reach for an intrinsic
directly.

The module exposes four `Copy` vector types whose every method is a safe
function:

| type    | lanes      | x86_64 (SSE2) | aarch64 (NEON) | other targets |
|---------|------------|---------------|----------------|---------------|
| `U8x16` | 16 x `u8`  | `__m128i`     | `uint8x16_t`   | `[u8; 16]`    |
| `I16x8` | 8 x `i16`  | `__m128i`     | `int16x8_t`    | `[i16; 8]`    |
| `I32x4` | 4 x `i32`  | `__m128i`     | `int32x4_t`    | `[i32; 4]`    |
| `F32x4` | 4 x `f32`  | `__m128`      | `float32x4_t`  | `[f32; 4]`    |

plus `transpose8x8` (16-bit) and `transpose4x4` (32-bit). Kernels are
written once against these types and compile to SSE2, NEON or plain loops.

On x86_64 there are also three **256-bit** types in `simd::avx2`, for
kernels that work on 16- and 32-sample rows:

| type     | lanes      | register  |
|----------|------------|-----------|
| `U8x32`  | 32 x `u8`  | `__m256i` |
| `I16x16` | 16 x `i16` | `__m256i` |
| `I32x8`  | 8 x `i32`  | `__m256i` |

plus `transpose8x8x2` (two 16-bit 8x8 transposes, one per 128-bit half).
Lane-wise operations behave like the 128-bit ones. AVX2's unpack and pack
instructions work inside each 128-bit half, and the `zip_*` methods and
`I32x8::pack_i16` keep that: each half does exactly what the 128-bit method
of the same name does. That is the natural pairing for filters:
`zip_lo`/`zip_hi` → `madd` → `pack_i16` comes back in natural order.
`I16x16::pack_u8` and the widening loads cross halves and give natural
order. The 256-bit kernels use these types only through
[`avx2_kernel!`](#why-the-unsafe-is-sound) (below); there are no
NEON/scalar equivalents, and other targets keep the 128-bit kernels.

Semantics are fixed and identical on every backend: integer ops wrap unless
named `saturating_*`, shifts take a run-time count, comparisons return
all-ones masks, `select` blends by mask, and float ops are plain IEEE-754
per lane **with no fused multiply-add**. `scalar.rs` is the executable
specification: `src/simd/tests.rs` checks every native method lane for lane
against it on random and edge-case inputs (`i16::MIN`, `i32::MAX`, `-0.0`,
denormals...).

### Why the `unsafe` is sound

There are exactly three kinds of `unsafe` in `src/simd/`:

1. **Value intrinsics** (`_mm_add_epi16`, `vaddq_s16`, ...). They touch no
   memory and are `unsafe` only because they require a CPU feature. Each
   backend file is compiled only under `#[cfg(target_feature = "sse2")]` /
   `#[cfg(target_feature = "neon")]`, which are part of the x86_64 and
   aarch64 baselines, so the requirement is proven at compile time. These
   calls go through one macro per backend (`sse!` / `neon!`), documented
   once.
2. **Loads and stores.** Each re-slices its argument to the exact length it
   touches (`let s = &s[..16];`) before taking the pointer, so the bounds
   check runs in safe code: a short slice panics, it never reads out of
   bounds (tested). All are the unaligned variants.
3. **The AVX2 calls in `multiversion!` and `avx2_kernel!`**, made only
   when `level()` reports `Avx2`, which it does only after
   `is_x86_feature_detected!("avx2")`; `set_level` can lower the level but
   never raise it above the detected one.

The 256-bit types need no `unsafe` beyond their loads and stores. Every
method is a *safe* `#[target_feature(enable = "avx2")]` function (Rust's
`target_feature_11`), and the compiler lets safe code call one only from a
function that enables AVX2 too. So a 256-bit method can't be reached from
baseline code: that doesn't compile. The way in is `avx2_kernel!`, which
compiles the kernel body as a `#[target_feature(enable = "avx2")]`
function behind an entry point that takes an `simd::Avx2` token. Only
`simd::avx2()` hands out tokens, and only when `level()` is `Avx2`, so the
single `unsafe` call inside the macro is sound. Helpers the kernel calls are
`#[target_feature(enable = "avx2")]` functions too (closures inside them
inherit the feature), so everything inlines into the AVX2 body. The
callgrind profiles show no out-of-line vector method.

```rust
// Dispatcher (safe code): the token is the proof.
if w.is_multiple_of(16) && let Some(tok) = crate::simd::avx2() {
	return super::simd256::predict(tok, scratch, src, dst, /* ... */);
}
```

### Dispatch

`simd::level()` is detected once and cached in an atomic:

| level     | meaning                                                     |
|-----------|-------------------------------------------------------------|
| `Scalar`  | the original scalar code                                    |
| `Simd128` | the vector kernels (SSE2 on x86_64, NEON on aarch64)        |
| `Avx2`    | the same kernels recompiled with AVX2, plus the 256-bit kernels (x86_64, run-time) |

The `RMP_SIMD` environment variable caps it (`scalar`, `sse2`/`neon`,
`avx2`), and `simd::set_level` does the same from code. That is how the
scalar fallback is exercised on SIMD hardware.

Every public kernel entry point is a thin dispatcher in front of the
untouched scalar function, which was renamed `*_scalar`:

```rust
pub fn mc_luma(r: &Plane, /* ... */) {
	if crate::simd::enabled() && matches!(bw, 4 | 8 | 16) {
		super::simd::mc_luma(r, /* ... */)
	} else {
		mc_luma_scalar(r, /* ... */)
	}
}
```

`multiversion!` wraps a kernel so its body is compiled twice on x86_64,
once for SSE2 and once inside `#[target_feature(enable = "avx2")]`, and
picks one per call. Under AVX2 LLVM uses VEX three-operand encodings and
folds the SSE2 emulations (absolute value, 32-bit multiply, min/max) into
native instructions. For that to work the whole kernel has to inline into
the dispatched body. A closure or helper that LLVM keeps out of line is
compiled *without* AVX2. That is why the edge-emulation windows use a macro
rather than a closure.

## 2. Kernels

| Codec | Kernel | File | Notes |
|---|---|---|---|
| H.264 | luma 6-tap quarter-pel MC | `h264/simd.rs` | sliding row windows; centre tap in 32 bits via `madd`; reads straight from the reference plane, copying an edge-emulated window only when the block crosses the picture edge |
| H.264 | chroma bilinear MC | `h264/simd.rs` | 4- and 8-wide (2-wide stays scalar) |
| H.264 | prediction store: copy, average, explicit/implicit weighting | `h264/simd.rs` | bipred weights via `madd` in 32 bits; widths specialised at compile time |
| H.264 | deblocking edge filter (bS 1-4, luma and chroma) | `h264/simd.rs` | 8 lines per vector, per-lane bS/tc0; vertical edges via 8x8 transpose |
| H.264 | 4x4 / 8x8 inverse transform + add | `h264/simd.rs` | 32-bit lanes (exact for any coefficients) |
| VP9 | loop filter: 4-, 8- and 16-wide, both directions | `vp9/simd.rs` | mask/flat/flat2 per lane; 15-tap running sum |
| VP9 | 8-tap sub-pixel convolution (+ compound average) | `vp9/simd.rs` | tap pairs through `madd`; 16- and 8-wide paths |
| VP9 | DC-only inverse transform (`vpx_idctNxN_1_add`) | `vp9/transform.rs`, `vp9/simd.rs` | `eob == 1` shortcut, proven equal to the full transform |
| VP9 | **AVX2** 8-tap convolution, blocks 16, 32 and 64 wide (+ compound average) | `vp9/simd256.rs` | 16 outputs per `I16x16` (8 `vpmovzxbw` loads, 8 `madd`), rows written 32 pixels at a time; same edge emulation as `simd.rs` |
| VP9 | **AVX2** "dual" loop filters: two adjacent 8-pixel segments with the same filter length in one pass (16 lines) | `vp9/simd256.rs`, `vp9/loopfilter.rs` | per-half thresholds; vertical edges load rows `r` and `r + 8` into the two halves, so one `transpose8x8x2` turns both 8x8 blocks into lines. `filter_superblock` pairs vertical edges of two cell rows and horizontal edges of two cell columns (libvpx `filter_selectively_vert_row2` / `_horiz`) |
| VP9 | (10/12-bit streams and scaled references use the scalar code; the kernels above are 8-bit) | `vp9/pixel.rs` | `Px` picks the vector kernel for `u8` only |
| AAC, Vorbis | radix-2 FFT stages; IMDCT pre/post twiddle | `dsp/simd.rs` | shared `dsp::Imdct` (also the AAC encoder's MDCT) |
| Opus | CELT mixed-radix FFT combining loop | `opus/mdct.rs` | vectorised over `k`; twiddle table hoisted out of the loop |
| FLAC | LPC restore | `flac/decoder.rs` | scalar, monomorphised per order (see below) |
| HEVC | inverse DCT 8x8–32x32 | `hevc/simd.rs` (`idct16`) | 16-bit lanes; even/odd halves via `madd` on interleaved coefficient rows; `transpose8x8` between passes; the saturating pack is the spec's 16-bit clip |
| HEVC | residual add | `hevc/simd.rs` | 16-bit saturating add + clip, exact for every bit depth |
| HEVC | planar / angular intra prediction | `hevc/simd.rs` | `madd` on `(ref[i], ref[i+1])` pairs; horizontal modes transposed in registers; differential test over all 35 modes, 4 sizes, 3 bit depths |
| HEVC | **AVX2** luma 8-tap / chroma 4-tap interpolation and default-weighted uni/bi stores, widths 16, 32, 48, 64 | `hevc/simd256.rs` | 16 samples per vector at every bit depth; same arithmetic as `simd.rs` (including the `as i16` wrap of the second pass) |
| HEVC | **AVX2** luma deblocking, 16 lines (four 4-line segments) per call | `hevc/simd256.rs`, `hevc/filter.rs` | vertical edges pair rows `y` and `y + 8`, horizontal ones columns `x` and `x + 8`; HEVC luma edges 8 apart share no sample, so any grouping is exact. Up to 10 bits, as the 128-bit kernel |

Non-SIMD fixes made along the way, all exact:

- VP9 `decode_coefs` zeroed a 1 KB `token_cache` for every transform
  block (5% of the decoder's instructions, as `memset`). It is now a
  per-frame scratch: the context of a position reads only its two scan
  neighbours, which come earlier in the scan and so were written for the
  current block (libvpx leaves it uninitialised too).
- VP9 `inverse_transform_add` zeroed a 4 KB 32x32 scratch buffer for every
  block, including 4x4 ones. That was the decoder's largest `memset`. The
  scratch is now sized to the transform.
- After a DC-only block the VP9 decoder clears one coefficient instead of
  the whole block.
- Opus recomputed `(r·q·m) % len` twiddle indices for every butterfly term.
  They are now a per-call table.

### Deliberately not vectorised (yet)

- **VP9 inverse DCT/ADST.** RMP computes them in 64-bit with libvpx's
  32-bit wrap, so every conformant stream (whose intermediates may legally
  reach 24 bits) decodes exactly. A 32-bit-lane version would differ on
  such streams. A sound version needs either 64-bit lanes or a proven
  per-block range check. The DC-only shortcut already covers a large share
  of blocks.
- **FLAC LPC.** The recursion is serial (each sample needs the previous
  one), and an exact sum needs 64-bit accumulation for 16-bit audio with
  15-bit coefficients. SSE2 has no 64-bit multiply, so the gain is small.
  The order-specialised scalar loop is about 10% faster.
- **Intra prediction** in H.264, and the H.264 and HEVC boundary-strength
  computation, are scalar. (HEVC planar/angular intra is vectorised; DC
  stays scalar since it is a fill.)

## 3. Correctness

Every SIMD kernel must be **bit-exact** with the scalar code it replaces,
integer and float alike. That is enforced at three levels:

1. **Backend conformance** (`src/simd/tests.rs`): native vs `scalar.rs`
   model, every method, about 2000 random rounds each. The 256-bit types
   are checked half by half against the 128-bit backend (each half of a
   lane-wise or per-half method must equal the 128-bit method), and the
   cross-half ones (`pack_u8`, widening loads, `transpose8x8x2`) against
   plain arrays.
2. **Kernel differential tests**: each `*/simd.rs` (and the dsp/opus/flac
   modules) compares the vector kernel against its `*_scalar` original:
   every H.264 quarter-pel fraction x block size x position, including
   blocks hanging off every picture edge; all weightings and lists; deblock
   at random qp/alpha/beta/bS on blocky content (asserting that filtering
   actually happened); VP9 4/8/16-wide filters (with a test that the
   15-tap path really runs), all filter types/phases/sizes/compound; IDCTs
   with coefficients up to 2^20; FFT/DCT-IV/Opus FFT compared bit-for-bit
   on the `f32` bit patterns; FLAC orders 0-32 including wrapping inputs.
   The `simd256.rs` modules compare against the scalar code the same way:
   VP9 dual filters against two scalar edges (all three lengths, both
   directions, different levels per half, asserting that the 15-tap path
   ran), VP9 MC at 16/32/64 widths including blocks at and past every edge,
   HEVC interpolation for every fraction, width and bit depth (positions
   far outside the picture included), the stores with saturating inputs,
   and 16-line deblocking against four scalar segments.
3. **End to end**: the fixture suite (decoded output vs FFmpeg references)
   at every level, plus 720p H.264 High (B-frames, CABAC, 8x8) and VP9
   clips whose output is byte-identical at `scalar`, `sse2` and `avx2`, to
   the pre-SIMD build, and to FFmpeg.

The same tests were run on **aarch64/NEON** (cross-compiled, under qemu):
all lib, codec, container, io and process tests pass, and every benchmark
clip (video and all four audio codecs) decodes byte-identically at `neon`
and `scalar` to the x86 output. (`crates/rmp-cli/tests/cli.rs` spawns the `rmp` binary
directly, so it can't run under user-mode qemu in a container without
binfmt; the binary itself was checked through qemu by hand.)

To check a change yourself:

```sh
cargo test                                   # includes all differential tests
RMP_SIMD=scalar cargo run --release --example decode -- in.mp4 - a.yuv
cargo run --release --example decode -- in.mp4 - b.yuv
cmp a.yuv b.yuv                              # must be identical
```

## 4. Performance

Single-threaded decode to `/dev/null`, best of 5, 2-core Xeon @ 2.1 GHz
(AVX2), full-LTO release build. Clips: 720p H.264 High (crf 23, 3 B-frames,
6 s) and 720p VP9 (3 Mb/s, 4 s) of fractal content; 60 s of 48 kHz stereo
for each audio codec.

| clip | before | scalar now | SSE2 | AVX2 | FFmpeg 1 thread |
|---|---|---|---|---|---|
| H.264 720p | 3.53 s | 3.58 s | 2.10 s | **2.04 s** | 0.88 s |
| VP9 720p | 2.47 s | 2.42 s | 1.27 s | **1.26 s** | 0.69 s |
| Opus | 0.41 s | 0.34 s | 0.30 s | **0.31 s** | 0.35 s |
| FLAC | 0.17 s | 0.15 s | 0.15 s | 0.15 s | 0.16 s |
| AAC | 0.14 s | 0.14 s | 0.14 s | 0.14 s | 0.26 s |
| Vorbis | 0.15 s | 0.16 s | 0.15 s | 0.15 s | 0.26 s |

The video gap to FFmpeg went from about 4.0x to 2.3x (H.264) and from
3.6x to 1.8x (VP9). Instruction counts (callgrind, 1 s of each clip) fell
from 6.2 G to 3.2 G for H.264 and from 8.9 G to under 3.3 G for VP9. The
audio times are mostly process start-up and I/O. The IMDCT used to be
30-55% of the audio decoders' instructions.

The AVX2 recompile is worth about 3-12% on H.264 depending on the run
(it is what keeps the luma MC loop in registers) and nothing measurable on
VP9 yet. Real 256-bit kernels (16- and 32-wide VP9 MC and loop filter
rows) are where it would pay.

### 256-bit kernels (follow-up)

Same 2-vCPU Xeon (noisy: interleaved runs, best of 5), single thread,
decode to null. VP9: 1080p30 `testsrc2` + noise (4 Mb/s, one tile column,
120 frames) and 720p `mandelbrot` (3 Mb/s, 120 frames). HEVC: 1080p30
`testsrc2` + noise, x265 medium CRF 26 (12.6 Mb/s, 150 frames).

| clip | before (128-bit kernels, AVX2 recompile) | now, `RMP_SIMD=sse2` | now, AVX2 | FFmpeg 6.1, 1 thread |
|---|---|---|---|---|
| VP9 1080p | 1.17 s | 1.21 s | **1.09 s** | 0.86 s |
| VP9 720p | 0.61 s | 0.64 s | **0.56 s** | 0.37 s |
| HEVC 8-bit 1080p | 4.90 s | | **4.82 s** | 2.97 s |
| HEVC 10-bit 1080p | 5.51 s | | **5.32 s** | 3.67 s |

The 256-bit kernels are worth 10-11% on VP9 against the 128-bit ones at
`sse2` (7-8% against the old AVX2 recompile). On these HEVC clips they cut
instructions by 8% (callgrind, 20 frames: 7.39 G -> 6.84 G at 10 bits),
but wall time only by 2-3%: at 12.6 Mb/s HEVC is dominated by CABAC and
residual decoding, and MC was already vectorised. Output is byte-identical
at `scalar`, `sse2` and `avx2`, with every thread count, and to FFmpeg.

### H.264 entropy, bS and MC overhead (follow-up)

Three items from the profile below, all bit-exact (fixtures, and the
720p clips at `scalar` and `avx2` against FFmpeg):

- **CABAC engine** (`h264/cabac.rs`): now FFmpeg's `CABAC_BITS == 16`
  design. `codIOffset` is kept scaled by 2^17 with up to 16 pre-loaded
  bits and a sentinel bit below it, so bins only touch the bitstream once
  per two bytes. One table load (`LPS_RANGE[(range & 0xC0) << 1 | state]`)
  covers the range quantisation and the context. The MPS/LPS choice is a
  mask, the next state comes from FFmpeg's `mlps_state` layout (indexed by
  `state ^ mask`), and renormalisation is one shift by `lzcnt(range) - 23`.
  Tables are built at compile time. The bit position (for I_PCM and
  `overrun`) is recovered from the sentinel. Tested by a round trip of
  random bins, I_PCM resumes included, through the encoder's
  `CabacWriter`.
- **Boundary strength** (`h264/simd.rs::edge_strengths`): the four edges
  of a macroblock in one direction at once, four blocks per vector
  (FFmpeg `h264_loopfilter_strength`). Columns come from a 4x4 transpose
  of the `(x, y)` pairs. The motion test is FFmpeg's `check_mv` pairing
  (straight or crossed (ref, mv) match), which covers every case of
  8.7.2.1 without branches. Intra macroblocks and frame/field-mixed edges
  keep the scalar rules. A differential test compares 800k random edge
  sets with the scalar code.
- **`mc_rect`**: the two-list luma and chroma prediction buffers (1 KiB,
  2 KiB at high bit depth) are a per-slice scratch (`McBuf`) instead of
  zero-filled arrays on every call.

Instructions for 1 s of the 720p clip: 3.32 G -> 2.97 G (-10.5%). Best
single-thread wall time (2-vCPU box, noisy): 2.29 -> 2.07-2.17 s against
FFmpeg's 0.79-0.83 s, and 1.72 -> 1.46-1.64 s against 0.50 s on a
`testsrc2` clip. These three items were about 20% of the profile, so they
don't close the gap on their own. What remains:

- **MC**: `mc_luma`/`mc_chroma`/`store_prediction` and their slice bounds
  checks are about 30% of instructions. FFmpeg writes the prediction
  straight into the frame for single-list blocks (`put_` vs `avg_`
  pixels), where RMP always goes through the scratch and a store pass.
- **Direct prediction** (`predict_direct`, about 10%) and neighbour
  lookups (`mv_nb_row`, `nb_mb`) recompute per block what FFmpeg keeps
  in `mv_cache`/`ref_cache`.
- **CABAC residual parsing**: the per-coefficient context selection in
  `Cabac::residual` (FFmpeg specialises `decode_cabac_residual` per
  category with `significant_coeff_ctx_base` pointers).
- The deblocking filter itself (`filter_edge`) and the per-frame clear in
  `VecPool::take_filled`.

### What's left in the profiles (before the follow-up above)

- **H.264:** CABAC decoding and macroblock parsing (about 15%), the scalar
  deblocking boundary-strength computation (about 10%), and per-call
  overhead in `mc_rect` (zeroed prediction buffers, three planes x two
  lists).
- **VP9:** MC per-call overhead and bounds checks on small blocks, the
  64-bit transforms, and token decoding.
- Both: no frame/slice threading. FFmpeg's single-thread numbers above
  are the fair comparison.

## 5. Writing a new kernel

1. Keep the scalar function as `*_scalar` and make the public name a
   dispatcher on `crate::simd::enabled()` (plus any shape it can't take).
2. Write the vector version in the codec's `simd.rs` with the
   `crate::simd` types, inside `multiversion!` if it's hot. Keep the
   scalar operation order, and keep closures out of the hot loop (or make
   sure they inline).
3. If a type needs an operation it doesn't have, add it to **all three**
   backends and to `src/simd/tests.rs`.
4. Add a differential test against `*_scalar`, including the edges, and
   assert that the interesting path actually ran.
5. Check end to end with `RMP_SIMD=scalar` vs default, and build for
   aarch64 (`cargo clippy --target aarch64-unknown-linux-gnu`).
6. For a 256-bit version, put it in the codec's `simd256.rs` (compiled on
   x86_64 only) as an `avx2_kernel!`, with its helpers marked
   `#[target_feature(enable = "avx2")] #[inline]`. Dispatch on
   `crate::simd::avx2()` in front of the 128-bit kernel, under
   `#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]`, and
   give it its own differential test (skipped when the CPU has no AVX2).
