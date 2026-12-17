# Decoder speed work, December 2026

Speed work on the decoders furthest behind FFmpeg in the Dec 14 analysis.
Every change is bit-exact: all test clips decode to the same YUV as FFmpeg 6.1.1
at 1 and 3 threads, on the AVX2 path and on the 128-bit path (`RMP_SIMD=simd`,
the same kernels NEON runs). No new `unsafe` outside `src/simd`.

## Results

Release build, x86-64 VM (Xeon 2.3 GHz, 4 vCPU, AVX2), best of 7 interleaved
runs, decode to null, vs FFmpeg 6.1.1. Times vary by about 15% between runs
on this VM; ratios come from the same pass.

| clip | threads | before | after | FFmpeg | before / FFmpeg | after / FFmpeg |
|---|---|---|---|---|---|---|
| H.264 High 1080p, 6 Mb/s | 1 | 2.68 s | 2.02 s | 1.01 s | 2.66× | 2.01× |
| H.264 High 1080p, 6 Mb/s | 2 | 1.56 s | 1.16 s | 0.59 s | 2.63× | 1.96× |
| H.264 High 1080p, ~30 Mb/s | 1 | 2.72 s | 2.35 s | 1.52 s | 1.79× | 1.55× |
| MPEG-2 1080i, 15 Mb/s | 1 | 0.65 s | 0.55 s | 0.38 s | 1.72× | 1.46× |
| MPEG-2 1080i, 15 Mb/s | 2 | 0.64 s | 0.32 s | 0.25 s | 2.60× | 1.30× |
| Motion JPEG 1080p | 1 | 2.08 s | 1.55 s | 1.13 s | 1.84× | 1.37× |
| Motion JPEG 1080p | 2 | 2.12 s | 0.79 s | 1.11 s | 1.91× | 0.71× |

HEVC is unchanged within noise (1.5–1.7×).

## What changed

**H.264** (`inter.rs`, `simd.rs`). At typical bitrates motion compensation was
half the decode time and deblocking a fifth; the inverse transform was minor.
- Prediction goes straight into the picture (`mc_luma_to`, `mc_chroma_to`):
  list 0 is written, list 1 averaged in, as FFmpeg's `put_`/`avg_` qpel
  functions do. No scratch buffer and no separate store pass for default
  weighting (`mc_rect_direct`).
- Weights that change nothing (`1 << log_wd`, offset 0, including implicit
  32/32) are treated as default weighting. x264 signals them on most P and B
  slices, so most blocks now take the direct path. 8-270 and 8-301 reduce
  exactly to the default formulas.
- One luma kernel per quarter-sample position (const generics), and each
  window row is loaded once as 16 bytes and shifted for the six taps
  (`U8x16::shift_down`, FFmpeg's `palignr`). Chroma rows likewise.
- B_Skip/B_Direct macroblocks whose 8x8 blocks share references and vectors
  are predicted as one 16x16 block (FFmpeg sets `MB_TYPE_16x16` there).
- Luma deblocking edges are filtered 16 lines at a time with AVX2 (the same
  filter, written once as a macro for `I16x8` and `I16x16`).
- Instruction count on the 6 Mb/s clip: 35.7 → 25.0 billion.

**HEVC** (`ctu.rs`, `simd.rs`, `transform.rs`). DCT blocks of 8x8 and up are
transformed and added to the prediction in one step (`idct16_add`, `dc_add`),
without the 32-bit residual in between. Small at typical bitrates: there MC
dominates. A rewrite of the vertical interpolation (one row load per output
row) cut instructions 7% but not wall time, so it was left out.

**MPEG-2** (`decoder.rs`, `slice.rs`).
- Slice threads: a picture's slices are buffered, split into runs of about
  equal size, and decoded in parallel. The first run decodes into the
  picture; the others decode into reused scratch frames and their
  macroblocks are copied in, in slice order (`copy_macroblocks`). Output is
  identical at any thread count. Pictures that read their own frame (P second
  fields, missing references) still decode one slice at a time.
- The simple IDCT is vectorised (`idct.rs`): FFmpeg's SSE2 layout, `madd`
  on coefficient pairs, with the row pass's DC shortcut kept per row. A test
  checks 20,000 random blocks, including overflowing ones, against the
  scalar code.

**Motion JPEG** (`image/mod.rs`). Uses the faster IDCT, and frame threads:
pictures are decoded on a worker pool and returned in order, `threads - 1`
packets late (the first packet comes out at once, so a single still image
needs no flush). FFmpeg 6.1 doesn't thread MJPEG, so RMP is now faster at two
threads. A picture that fails to decode during `flush` is dropped.

## Next

- H.264: CABAC residual decoding (7–20% depending on bitrate), direct
  prediction and boundary strengths are the largest remaining items.
- HEVC: MC is about half the time at typical bitrates. The decoder also copies
  each finished CTB row into the shared picture (`publish`, ~5%) and keeps
  8-bit samples in `u16` planes, which doubles memory traffic.

## Round 2 (Dec 17): HEVC and H.264 single-thread

Profiled with a wall-clock sampler (`samply`, cpu-clock events), not
instruction counts: the last round showed instruction counts don't track
wall time for HEVC.

| Clip (1 thread)    | Before | After | FFmpeg 6.1.1 = 1.00× |
|--------------------|-------:|------:|----------------------|
| HEVC 8-bit (high)  | 1.65×  | 1.52× | |
| HEVC 10-bit        | 1.55×  | 1.50× | |
| HEVC 4 Mb/s        | 1.69×  | 1.71× | no change within noise |
| H.264 6 Mb/s       | 2.10×  | 2.03× | |
| H.264 High 30 Mb/s | 1.61×  | 1.52× | |

Best of 7 interleaved runs on a noisy 4-core cloud box (about ±5%). Output is
bit-exact with FFmpeg on all nine test clips at 1 and 3 threads, and corrupted
HEVC streams decode exactly as before.

**HEVC.**
- Picture planes are recycled (`PlanePool`): a dropped `RefPic` returns its
  planes, and new pictures take them instead of allocating and filling
  ~8 MB each. Recycled planes aren't pre-filled; each CTB is filled
  mid-grey just before it decodes (`prepare_ctb`), and CTBs never decoded
  are filled at the end (`fill_missing`), so damaged pictures look exactly as
  before.
- The output copy (`crop_samples`) is a plain zipped loop that vectorises.
- 8-bit interpolation filters run in 16-bit lanes (`taps8_8bit`,
  `taps16_8bit`): no partial sum can overflow (they stay between −4080 and
  20400), so it equals the 32-bit `madd` path with half the work. The
  second pass of 2-D interpolation still uses 32 bits, as FFmpeg does.

**H.264.**
- Significance-map contexts come from per-category tables, so the
  coefficient loop has no per-coefficient branch on the block category.
- Dequantisation runs every coefficient through the same straight-line code
  (zero stays zero), which vectorises.
- Tried and dropped: keeping the CABAC engine in locals inside the residual
  loop (1.3% fewer instructions, no wall-time change).

**What's left.** Both decoders are now limited by work FFmpeg does in
hand-written assembly or avoids by design:
- HEVC keeps 8-bit samples in `u16` planes. Every pass over a picture moves
  twice the bytes FFmpeg does, and that shows up as cache misses spread over
  prediction, filtering and output. Going to `u8` storage for 8-bit streams is
  the biggest remaining lever, but it touches nearly every HEVC file.
- H.264 CABAC residual decoding is 15–43% of the time depending on bitrate,
  at about 50 instructions per bin. The engine is already FFmpeg's branchless
  form; FFmpeg's remaining edge here is x86 assembly for the significance map.
