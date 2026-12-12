# MPEG-1/2 video, MP1/MP2 audio, PGS/DVB subtitles, JPEG/PNG in RMP

This batch makes broadcast transport streams and DVDs playable end to end
(MPEG-2 video, MPEG-1 Layer I/II audio, a program-stream demuxer for
`.vob`/`.mpg`) and adds the bitmap subtitles of Blu-ray (PGS) and DVB, and
JPEG/PNG decoding for cover art and Motion JPEG. Read it before changing
`src/codecs/mpeg2/`, `src/codecs/mp3/layer12.rs`, `src/codecs/subtitle/{pgs,dvb,bitmap}.rs`,
`src/codecs/image/`, `src/container/mpegps/` or `src/container/sup.rs`.

---

## 1. What was added

| Area | Capability | Entry point |
| --- | --- | --- |
| **MPEG-2 / MPEG-1 video** | Every Simple/Main/High/4:2:2-profile feature: 4:2:0, 4:2:2, 4:4:4; frame and field pictures; frame, field, 16×8 and dual-prime prediction; field DCT; alternate scan; both quantiser scales; custom matrices; MPEG-1 incl. full-pel vectors. **Bit-exact with FFmpeg** (C IDCT). Slice-level concealment. | `codecs::mpeg2::{Mpeg2Decoder, Mpeg2DecoderState}` |
| **MP1 / MP2 audio** | MPEG-1/2 Layer I and II, all allocation tables (incl. MPEG-2 LSF), joint stereo, CRC. Within ±1 LSB of FFmpeg's float decoder. Same decoder as MP3 (`mp1`/`mp2`/`mp3`). | `codecs::mp3::{Mp3Decoder, Mp3DecoderState}` |
| **Program streams** | DVD `.vob`, VCD/SVCD `.mpg`, MPEG-1 system streams: MPEG video, MPEG audio, AC-3 and 16-bit LPCM; packets identical to `ffprobe`; duration and GOP seeking. | `container::mpegps::PsDemuxer` |
| **Raw MPEG video** | `.m2v`/`.m1v`/`.mpv` elementary streams with display timestamps from `temporal_reference`. | `container::mpegps::MpegVideoDemuxer` |
| **PGS subtitles** | Blu-ray presentation graphics from M2TS, Matroska `S_HDMV/PGS` and `.sup`; palettes, fragmented objects, cropping, forced flag, epochs. Matches FFmpeg's rendering exactly. | `codecs::subtitle::pgs`, `container::sup::SupDemuxer` |
| **DVB subtitles** | EN 300 743 pages, regions, CLUTs (2/4/8-bit), objects with field data and map tables, display definition, time-outs. Matches FFmpeg's rendering exactly. | `codecs::subtitle::dvb` |
| **Bitmap subtitle frames** | `SubtitleFrame` gains `bitmaps` (`SubtitleBitmap`: indices + RGBA palette + position) and `canvas`; `SubtitleFormat::Bitmap`. | `core::{SubtitleBitmap, SubtitleFrame}` |
| **JPEG** | Baseline, extended and progressive Huffman JPEG, restart intervals, any sampling, grey/Y'CbCr/RGB/CMYK/YCCK, standard tables for MJPEG. Planes **bit-exact with FFmpeg**. | `codecs::image::jpeg` |
| **PNG** | All colour types and depths, `tRNS`, Adam7, CRCs; a bounded inflate (no zip bombs). Pixels identical to libpng/Pillow. | `codecs::image::png` |
| **Cover art** | `AttachedImage::decode()` → `Image` (`to_rgba()` for display, `to_frame()` for a `VideoFrame`); `mjpeg`/`png` video streams through the resolver. | `codecs::image::{decode, Image, ImageDecoder}` |

All decoders are registered in `core::Resolver` (`decoder_for`,
`has_decoder`, the CLI, the examples). `container::detect` recognises
program streams (pack header), raw MPEG video (sequence header) and `.sup`
files (`PG` segments). The MPEG-TS demuxer already classified MPEG-2 video,
MP2, DVB and HDMV PGS streams; they now decode.

## 2. MPEG-2 video (`src/codecs/mpeg2/`)

### Layout

| File | Role |
| --- | --- |
| `header.rs` | Start codes, sequence header + sequence/quant-matrix extensions, GOP, picture header + coding extension. Matrices stored in raster order. |
| `tables.rs` | VLC tables generated from FFmpeg's `mpeg12data.c` (B.1, B.9, B.10, B.12–B.15), default matrix, non-linear qscale, scans. |
| `slice.rs` | Macroblock layer: modes, motion vectors and their predictors, cbp, coefficients, dequantisation + mismatch control, prediction, reconstruction, concealment copy. |
| `mc.rs` | Half-sample prediction from a frame or one field, put or average, with edge replication. |
| `idct.rs` | FFmpeg's simple IDCT (8-bit), rows then all eight columns at once. |
| `decoder.rs` | Field pairing, references, display order, dropping undecodable pictures, concealment policy, the `Decoder` impl. |

### Decisions

- **Bit-exactness.** Dequantisation, mismatch control, chroma vector
  derivation (`mv / 2` truncating, then `>> 1`), dual-prime vector
  arithmetic, field-select rules for second fields, B-skip vector reuse and
  the IDCT all follow FFmpeg's `mpeg12dec.c` / `mpegvideo_motion.c`, so
  every test stream equals `ffmpeg -cpuflags 0 -idct simple` frame for
  frame. (FFmpeg's x86 SIMD IDCT differs from its C one in the last bit;
  any IEEE 1180 IDCT is conformant.)
- **Coefficient saturation.** Levels are clamped to [-2048, 2047] as the
  standard says; FFmpeg stores the unclamped value into 16 bits. Valid
  streams never differ.
- **Display order.** References are shown one reference late (FFmpeg's
  `slice_end` delay), B pictures at once, `low_delay` sequences at once.
  Field pairs are one frame; the frame's pts is the first field's packet's.
- **Dropped pictures.** P pictures before the first I picture and B
  pictures of an open GOP whose forward reference precedes the stream are
  not decoded (FFmpeg's `skip_frame` logic). Seeking flushes the decoder,
  so decoding resumes at the next I picture.
- **Concealment.** A damaged slice loses only its macroblocks, which are
  copied from the newest reference (FFmpeg's error resilience guesses
  motion; this is simpler and never worse than grey). The frame is marked
  `corrupt`. `ErrorPolicy::Strict` returns the slice error instead. A
  missing second field is filled by repeating the first field's lines.
- **Out-of-picture vectors** read replicated edge samples. FFmpeg skips
  such predictions entirely (leaving stale samples); valid streams never
  have them.
- **Not supported:** scalable extensions (SNR/spatial/temporal; no disc or
  broadcast format uses them), MPEG-1 D pictures (dropped). 3:2 pulldown
  flags are reported (`top_field_first`, `progressive` on
  `DecodedPicture`), not applied, as FFmpeg outputs coded frames.

### Performance

Measured on 1080i (200 frames, 15 Mbit/s, single thread):

| Decoder | Time |
| --- | --- |
| RMP | 0.62 s |
| FFmpeg, C only (`-cpuflags 0`) | 0.49–0.56 s |
| FFmpeg, SIMD | 0.38 s |

What got it there (from 1.04 s): fixed-width, mode-specialised
interpolation loops that vectorise; the IDCT column pass over all eight
columns as lanes (the sparse-column skips of the reference don't change
results, so dropping them keeps bit-exactness); coefficient blocks
cleared after use instead of zeroing twelve per macroblock; prediction
written straight into the frame unless the frame itself is a source (a
second field predicting from its first); recycling evicted reference
frames. The remaining gap is mostly coefficient VLC decoding (a combined
run/level table like FFmpeg's `RL_VLC` would be the next step) and SIMD
IDCT/MC, which `src/simd/` could host.

## 3. MP1 / MP2 (`src/codecs/mp3/layer12.rs`)

Layer I/II frames go through the same header parser and synthesis
filterbank as Layer III. Bit allocation tables are FFmpeg's
`ff_mpa_alloc_tables` in minimp3's compact form (selected by
`ff_mpa_l2_select_table`); a sample of an `n`-level quantiser becomes
`(s - (n-1)/2) · 2/n · 2^(1 - index/3)`, with scalefactor fractions and the
output scale folded into one table. Bands above the joint-stereo bound
share channel 0's samples and keep their own scalefactors. A frame whose
data runs past its end is concealed with silence (no bit reservoir in
these layers). The synthesis now takes any even number of time slots (12
per Layer I frame / Layer II part).

`tools/gen_layer1_stream.py` writes random but valid Layer I frames: FFmpeg
has no Layer I encoder, and random allocations exercise every code path.

## 4. Program streams (`src/container/mpegps/`)

- Packs (MPEG-1 and MPEG-2 pack headers), system headers and PES packets;
  resynchronises on the next start code after damage.
- Private stream 1 sub-streams: AC-3 (`0x80`–`0x87`) and LPCM (`0xA0`–`0xA7`,
  16-bit only, passed on as `pcm_s16be`). DTS, 20/24-bit LPCM, subpictures
  and navigation packets are skipped.
- Video access units (`video.rs`) are split at picture boundaries with field
  pairs kept together, as FFmpeg's `mpegvideo` parser does; a PES
  timestamp goes to the first picture starting in that PES (13818-1
  §2.4.3.7). Audio frames get the PES time of the frame starting in it and
  interpolated times after, like the TS demuxer.
- Seeking bisects on the reference stream's PES timestamps and backs up to
  a video PES holding a sequence or GOP header.
- Raw elementary streams (`elementary.rs`) carry no timestamps: pts = frames
  before the GOP + `temporal_reference`, in frame periods; duration and
  seeking use the sequence header's bit rate.

## 5. Bitmap subtitles

`SubtitleFrame::bitmaps` holds one `SubtitleBitmap` per region/object:
palette indices, an RGBA palette (straight alpha), the position on a
`canvas` of the authored video size, and the PGS forced flag.
`to_rgba()` expands one bitmap. A bitmap frame without bitmaps clears the
screen. Palettes convert studio-range Y'CbCr with FFmpeg's fixed-point
formulas (`bitmap.rs`): BT.709 for PGS canvases taller than 576 lines,
BT.601 otherwise and for DVB.

**PGS** (`pgs.rs`): segments are processed as they come, so packets may hold
one segment (M2TS, `.sup`) or a display set (Matroska). An epoch start
clears palettes and objects; an end-of-display-set outputs the last
composition with the pts of its composition segment's packet.

**DVB** (`dvb.rs`): the `0x20 0x00` PES header is optional (FFmpeg's parser
strips it, RMP's TS demuxer doesn't). A display set is output at its
end segment, or when page, region, CLUT and object segments all arrived
without one (FFmpeg's behaviour). The page time-out is the duration.
Differences from FFmpeg: non-modifying-colour pixels really leave the
pixel unchanged (FFmpeg forgets to advance its write pointer); regions on
the default CLUT keep the spec's default colours (FFmpeg guesses a
palette from the picture); character-coded objects are ignored (as FFmpeg).

Verification: `tools/gen_pgs_sup.py` writes a `.sup` with several objects
and translucent colours; FFmpeg transcodes it to DVB (`-c:s dvbsub`). Each
decoded page composited on black equals FFmpeg's
`overlay=format=rgb` render of the same stream byte for byte.

## 6. JPEG and PNG (`src/codecs/image/`)

- **JPEG**: a 9-bit Huffman lookup with canonical fallback; coefficients
  of all scans are kept (progressive) and transformed at the end with
  FFmpeg's simple IDCT, DC predictor starting at 1024 — FFmpeg's `mjpegdec`
  arrangement, so `yuvj*`/`gray` planes equal FFmpeg's C decode. Y'CbCr
  with 4:2:0/4:2:2/4:4:4/4:1:1 sampling keeps its planes; other samplings
  are replicated to 4:4:4; Adobe RGB/CMYK/YCCK become RGB. Damaged scans
  keep what decoded (the rest is grey), like FFmpeg. Not supported:
  arithmetic coding, lossless/hierarchical, 12-bit.
- **PNG**: chunk CRCs (critical chunks must pass, ancillary ones are
  skipped), inflate bounded by the exact unfiltered size, Adam7, all
  filters. 16-bit greyscale stays 16-bit (`gray16`, little-endian); 16-bit
  colour keeps its high bytes (RMP has no 48/64-bit RGB format). Palette
  images become `rgb24`, or `rgba` when `tRNS` makes an entry transparent.
- **`Image::to_rgba`** converts any layout to RGBA for display (JFIF
  full-range BT.601, chroma replicated). Pillow interpolates chroma
  instead, so subsampled JPEGs differ from it at colour edges.

## 7. Tests and fixtures

| Test | What it checks |
| --- | --- |
| `tests/codecs/mp2_decoder_test.rs` | Layer II (joint stereo, LSF, low-rate table) and Layer I within ±1 LSB of FFmpeg; demux + resolve. |
| `tests/codecs/mpeg2_decoder_test.rs` | `framecrc` equality with FFmpeg for progressive, interlaced 4:2:2, field pictures with B fields, dual prime (frame and field), MPEG-1, TS; flush/seek; corruption; strict policy. |
| `tests/container/mpegps/demuxer_test.rs` | Packets equal `ffprobe` for VOB (AC-3, LPCM) and MPEG-1 system streams; LPCM audio equals FFmpeg; raw `.m2v` timestamps; detection; seeking. |
| `tests/codecs/bitmap_subtitle_test.rs` | PGS (`.sup`, Matroska) and DVB (TS) pages equal FFmpeg's render. |
| `tests/codecs/image_decoder_test.rs` | JPEG planes equal FFmpeg; PNG pixels equal Pillow/FFmpeg; CMYK; cover art from M4A; MJPEG/PNG streams; damaged files. |
| `tests/container/robustness_test.rs` | Program streams, raw video and MPEG-2/MP2 TS survive corruption. |

The field-picture and dual-prime fixtures came from the MPEG Software
Simulation Group reference encoder (`mpeg2encode`), the only encoder at
hand that writes field pictures and dual prime (FFmpeg's and y262 do not;
mjpegtools' `mpeg2enc` crashes in field mode). They are cut to a few
frames with `ffmpeg -c copy`. Everything else is in
`tools/make_fixtures.sh`.

**Not verified against an encoder:** MPEG-2 4:4:4 (no available encoder
writes it; the block layout follows FFmpeg's `mpv_reconstruct_mb`) and
concealment motion vectors in intra macroblocks (parsed as FFmpeg does).
