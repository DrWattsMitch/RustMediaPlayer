# Encoders, filter graphs, tone mapping and subtitle burn-in

This round adds H.264 slice threads, HEVC, MP3 and Vorbis encoders, and a
general video filter graph with scaling, tone mapping and subtitle burn-in.

## H.264 encoder: slice threads (`-slices`, `-threads`)

Pictures are split into horizontal slices that are coded in parallel, as
x264's `--slices` / FFmpeg's `-slices`. Each slice is a separate NAL with
its own CABAC/CAVLC state; macroblocks outside a slice are unavailable for
prediction, so slices are independent.

* `-slices N` (1-32). Default (`0`): one slice per 8 macroblock rows, at
  most 8 (`auto_slices`). The slice count never depends on `-threads`, so
  **the output is byte-identical at any thread count** (a transcode test
  checks this).
* The lookahead (scene cut and B-frame decisions) caches frame costs and
  computes them on worker threads; half-pel planes are filtered in bands.
* Cost: about 1% larger at 1080p with auto slices.

Measured on a 4-vCPU cloud box, 1080p `testsrc2`, 30 frames:
1 thread 8.45 s, 4 threads 4.0 s (identical output). x264 is still about
5x faster per thread; that is per-macroblock speed, not threading.

## MP3 encoder (`-c:a mp3`, `libmp3lame`, `libshine`)

`src/codecs/mp3/encoder/`. MPEG-1 Layer III, CBR, 32/44.1/48 kHz, mono or
joint stereo. ISO 11172-3 Annex C structure (as LAME and shine):

* `filterbank.rs`: polyphase analysis + MDCT, measured as the exact
  transposes of RMP's decoder (no copied window tables).
* `psy.rs`: per-band allowed noise from Bark spreading, tonality (spectral
  flatness) and the threshold in quiet; LAME's lowpass table by bit rate.
* `quantize.rs`: inner (rate) and outer (noise) loops; exhaustive Huffman
  table and region split; count1 table choice; `preflag`.
* `mod.rs`: mid/side per frame, bit reservoir (`main_data_begin` <= 511)
  driven by perceptual entropy, frame packing.
* `huffman.rs`: codes derived from the decoder's tables by running its
  lookup on every bit pattern.

Gapless: 1152 samples of priming; `encoder_delay` metadata, written by the
MP3 muxer as a LAME tag (delay 623 + decoder 529) and by MP4 as an edit
list. FFmpeg and RMP both decode exactly the input length.

Default 128 kb/s; `-b:a` picks the nearest MPEG-1 rate. Test signal at
128k: 25.7 dB SNR (LAME 22.4 dB, which shapes noise rather than
minimising it). Not implemented: short blocks, intensity stereo, `scfsi`,
VBR, MPEG-2/2.5 rates.

## Vorbis encoder (`-c:a vorbis`, `libvorbis`)

`src/codecs/vorbis/encoder/`. Structure of FFmpeg's native `vorbisenc.c`:
long blocks (2048), floor 1, residue type 2 with cascaded lattice VQ books,
square-polar coupling for stereo. The setup header is generated:

* 34 floor posts coded by bisection; Huffman lengths for every book come
  from a simple model of its values (`books.rs`), codewords from the
  decoder's own assignment.
* Floor = allowed step: masking spread across Bark, SNR target between a
  noise and a tone value by spectral flatness, threshold in quiet.
* `-q:a` 0-10 (default 3). On the test music signal q3 gives 109 kb/s
  stereo, the same as libvorbis q3. `-b:a` runs an average bit rate loop.
* Ogg end granule trims the last packet; the first packet primes.

Not implemented: short blocks, noise normalisation, point stereo, trained
books.

## Filter graph (`-vf`, `-filter_complex`)

`src/process/filter/graph.rs`. FFmpeg graph syntax: `;`-separated chains,
`[label]`s, `[0:v]`/`[N:v]` inputs (up to 9 `-i`), `split`, `overlay`,
`hstack`, `vstack`. Frames of extra inputs are pulled on demand;
overlay/stack wait for matching frames like FFmpeg's framesync.

New filters: `scale` (expressions, `-1`/`-2`, flags), `format`, `hflip`,
`vflip`, `tonemap`, `subtitles`.

### Tone mapping (`tonemap`)

`src/process/filter/tonemap.rs`: FFmpeg `vf_tonemap` curves (none, linear,
gamma, clip, reinhard, hable, mobius) with `param`, `desat`, `peak`, plus
the conversion FFmpeg needs `zscale` for: PQ/HLG to linear, BT.2020 to
BT.709 primaries, BT.1886 output, Y'CbCr. Compared against
`zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,
zscale=t=bt709:m=bt709:r=tv,format=yuv420p`: grey ramp identical,
pictures ~44 dB Y / 52 dB U / 49 dB V.

### Subtitle burn-in (`subtitles`)

`src/process/filter/subtitles.rs` and `font.rs`: SRT/ASS/WebVTT text and
bitmap subtitles RMP decodes (PGS, DVB, ...) drawn onto the video. Text uses RMP's own
TrueType rasteriser (system fonts or `fontfile=`, `RMP_FONT`), ASS styles,
`force_style`, alignment, outline and shadow, FFmpeg's default style.
No complex text shaping (right-to-left, ligatures) and no ASS animation
tags.

## HEVC encoder (`-c:v hevc`, `libx265`)

`src/codecs/hevc/encoder/`. Main profile, 8-bit 4:2:0, IDR + P pictures
(one reference, no reordering), so packets come out as soon as each frame
is coded.

* `syntax.rs`: CABAC slice data. The arithmetic coder is the H.264
  encoder's (`h264/encoder/cabac.rs`, now generic over the number of
  contexts): HEVC keeps H.264's engine and state machine. Residual coding
  (last position, sub-block flags, significance contexts, greater1/2,
  Rice remainders), intra modes with the MPM list, merge / AMVP motion.
* `pred.rs`: forward DCT (even-odd butterflies, HM's shifts), HM
  quantisation (dead zone 1/3 intra, 1/6 inter, no RDOQ), and the
  decoder's own dequantisation, inverse transforms and intra predictor;
  8-tap / 4-tap interpolation; half-sample search planes; SATD.
* `ctu.rs`: per 32x32 CTU, an analysis pass picks the quadtree (32 to 8),
  intra or inter and a motion vector (hexagon search, half/quarter
  refinement, early skip), then the coding pass picks the final intra mode
  from reconstructed samples, chooses skip / merge / AMVP with the real
  candidate lists, codes and reconstructs.
* `mod.rs`: VPS/SPS/PPS, slice headers, `hvcC`, rate control (`-qp`,
  default 28 for P and 25 for IDR; `-b:v` average rate), `-g`, `-slices`.

Slices are coded in parallel like the H.264 encoder's: default one slice
per 4 CTU rows (128 lines), at most 8; the output is byte-identical at any
`-threads`.

Checks: RMP's decoder reproduces the encoder's reconstruction bit for bit
(tests at several sizes, QP 0-51, slices, threads, ABR), and FFmpeg
decodes the streams to the same pictures as RMP.

Measured on the 4-vCPU cloud box, 1080p, 30 frames of the clean test clip,
`-qp 28` (1.12 MB) against x265 at the same bit rate:

| | 1 thread | 4 threads | PSNR |
|---|---|---|---|
| RMP | 4.2 s | 1.6 s | 44.8 dB |
| x265 ultrafast | 2.0 s | 0.63 s | 43.5 dB |
| x265 medium | 5.2 s | 1.9 s | 47.9 dB |

On a very noisy 1080p clip (68 Mb/s at QP 28) RMP takes 0.83 s per frame
on one thread (x265 ultrafast 0.23 s, medium 1.4 s).

Not used yet (where the remaining compression gap to x265 is): deblocking
and SAO (disabled in the PPS), RDOQ / rate-distortion mode decision, B
pictures, more than one reference, AMP and non-square partitions,
transform splits, sign hiding, TMVP, more merge candidates; no 10-bit.

## Not done yet

Deblocking/SAO, B pictures and RDO in the HEVC encoder (see above).
