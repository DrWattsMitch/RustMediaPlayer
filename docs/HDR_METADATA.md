# HDR static metadata in RMP

This document covers how RMP carries HDR static metadata from the
bitstream and the container to every decoded frame. That metadata is the
mastering display colour volume (SMPTE ST 2086) and the content light
level (CTA-861.3 MaxCLL / MaxFALL). The document explains the design, how
each part maps to FFmpeg and the specifications, and how the work was
verified. Read it before changing `src/core/frame/video/hdr.rs`,
`src/codecs/sei.rs`, or the HDR parts of the H.264, HEVC and AV1 decoders
and the MP4 and Matroska containers.

---

## 1. What was added

| Area | Capability | Entry point |
| --- | --- | --- |
| **Types** | `MasteringDisplay` (primaries + white point, luminance range; either half optional), `ContentLight`, `HdrMetadata`, exact `Ratio` values | `core::frame::video::hdr` |
| **Frames** | `VideoFrame::hdr` (FFmpeg's `AV_FRAME_DATA_MASTERING_DISPLAY_METADATA` and `AV_FRAME_DATA_CONTENT_LIGHT_LEVEL`); `GpuFrame::hdr`, carried through `download()` | `core::VideoFrame`, `hw::GpuFrame` |
| **Streams** | `Parameters::hdr`: what the container declares (FFmpeg's stream side data). `VideoState::hdr` holds it for the decoder | `core::Parameters` |
| **H.264 / HEVC** | SEI payloads 137 and 144, with their persistence; also read from `hvcC` SEI arrays and from Annex B extradata | `codecs::sei::HdrSei` |
| **AV1** | `METADATA_TYPE_HDR_MDCV` / `HDR_CLL` OBUs, read from rav1d's picture | `codecs::av1::dav1d` |
| **Matroska / WebM** | `Colour` → `MaxCLL`, `MaxFALL`, `MasteringMetadata`, read and written | `container::mkv::tracks::{parse_colour, put_colour}` |
| **MP4 / MOV** | `mdcv` and `clli` read and written; VP9's older `SmDm` and `CoLL` read | `container::mp4::codec::parse_hdr_boxes` |
| **Fallback** | Container metadata on every frame of H.264, HEVC, AV1, VP9, VP8, MPEG-2 and hardware readback, where the bitstream has none | `VideoState::attach_hdr` |
| **Example** | Prints stream and per-frame metadata in the format `ffprobe -show_frames` uses | `examples/hdr_info.rs` |

```bash
cargo run --release --example hdr_info -- input.mkv
```

---

## 2. Design

**Exact values.** Each `Ratio` keeps the fraction that was coded, as
FFmpeg's `AVRational` does:

- H.26x SEI and MP4 `mdcv` store chromaticity in units of 1/50000 and
  luminance in units of 1/10000 cd/m².
- AV1 and `SmDm` store chromaticity as 0.16 fixed point, maximum
  luminance as 24.8 and minimum luminance as 18.14.

Because the fraction is kept, the values can be written back without any
loss. `MasteringDisplay::to_st2086` rescales to the SEI/`mdcv` units with
rounding, as FFmpeg's `av_rescale_q` does. Primaries are always stored in
R, G, B order. The SEI and `mdcv` code them in G, B, R order, and the
parser reorders them using FFmpeg's `mapping = {2, 0, 1}`.

**Matroska floats.** Matroska stores these values as floats. RMP turns each
float into a fraction over the SEI denominators. FFmpeg uses `av_d2q`
instead (0.68 → 17/25), so the fractions differ but their values are equal.

**Precedence.** The decoder attaches the container's metadata to every
frame. Metadata from the bitstream then replaces it, one field at a time.
This matches the FFmpeg default (`side_data_prefer_packet` empty). For
example, a stream that codes only `content_light_level_info` in a
container that has `MasteringMetadata` produces frames with both: the
light level from the SEI and the mastering display from the container.

**SEI persistence** (`HdrSei`). Both SEI messages apply to the whole coded
video sequence (H.265 D.3.28 and D.3.35, H.264 D.2.29 and D.2.31):

- A message received in an access unit applies from that picture onward.
- An IDR, BLA, or IRAP with NoRaslOutputFlag starts a new sequence and
  clears the metadata first, so a new sequence without the SEI has none.
- A CRA in the middle of a stream does not start a new sequence.
- After a seek, `reset` drops any half-read access unit but keeps the
  sequence's metadata.

For HEVC this is exactly what FFmpeg does: it decrements `present` at
each IRAP that has NoRaslOutputFlag.

**AV1.** dav1d already attaches the most recent metadata OBUs to every
picture, so the only change is in `copy_picture`. It reads the two
pointers while the picture reference is still held, inside the existing
`unsafe` wrapper.

---

## 3. Differences from FFmpeg 6.1

- **H.264 persistence.** FFmpeg attaches the SEI only to the access unit
  that carries it: with x264's SEI on IDRs, the frames between IDRs get
  nothing. RMP follows the specification and keeps the metadata for the
  whole sequence, which is also how FFmpeg's HEVC decoder behaves. To
  match FFmpeg exactly, call `HdrSei::start_picture(true)` for every H.264
  picture.
- **Matroska fractions.** As described in §2, the values are equal but the
  fractions are written differently.

---

## 4. Verification

Fixtures are in `tests/fixtures/hdr`. They are 64×64, 10-bit, and were
made with FFmpeg 6.1:

| Fixture | Source |
| --- | --- |
| `hevc_hdr10.mp4` | libx265 `master-display`, `max-cll`, keyint 3 |
| `h264_hdr10.mp4` | libx264 `mastering-display`, `cll`, keyint 3 |
| `av1_hdr10.mp4` | SVT-AV1 `mastering-display`, `content-light` |
| `hevc_cll_only.mp4` | libx265 `max-cll` only |
| `vp9_ffmpeg_mdcv.mp4` | VP9 tagged by RMP's MKV muxer, remuxed by FFmpeg (its `mdcv`/`clli`) |
| `vp9_ffmpeg_mastering.mkv` | the above, remuxed by FFmpeg to Matroska (its `MasteringMetadata`) |

The stream and per-frame output of `hdr_info` was compared with
`ffprobe -show_frames -show_streams` side data, comparing values as
fractions:

| Fixture | Result |
| --- | --- |
| HEVC, AV1, HEVC CLL-only, VP9 MP4, VP9 MKV | identical on every frame and the stream |
| H.264 | identical on IDR frames; RMP also fills the 4 frames between (§3) |

Container round trips were checked in both directions:

- **RMP writes, FFmpeg reads.** FFmpeg reads the MKV and MP4 files that
  RMP's muxers write with the same values RMP wrote.
- **FFmpeg writes, RMP reads.** RMP reads the MKV and MP4 files that
  FFmpeg remuxes from them with the same values.

Tests: `tests/codecs/hdr_metadata_test.rs` (decoders, precedence,
FFmpeg-written containers, muxer round trips), plus unit tests in
`hdr.rs`, `sei.rs`, `mkv/tracks.rs` and `mp4/codec.rs` (byte layouts,
reordering, persistence, SEI framing, validation, `SmDm`/`CoLL`).

---

## 5. Not covered yet

- **Colour description** (primaries, transfer, matrix, range from the VUI,
  the AV1 sequence header, or the container). This is what tells a
  renderer that a stream is PQ or HLG. It is the next step, and it can use
  the same `Parameters` → `VideoState` → frame path.
- **Dynamic metadata** (HDR10+ SMPTE 2094-40 in T.35 SEI/OBUs, Dolby
  Vision RPUs).
- **Encoders.** RMP's H.264, VP9 and AV1 encoders do not write HDR SEI or
  OBUs, and a transcode does not copy the source's metadata to the output
  stream. Stream copy keeps it.
- **Hardware backends.** `GpuFrame::hdr` exists, but the backends leave it
  empty. `ReadbackDecoder` falls back to the stream's metadata.
- **MPEG-TS** has no container-level HDR, so TS streams rely on the
  bitstream SEI. Those are read.
