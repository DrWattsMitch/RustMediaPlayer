# Decoder error policy: conceal, mark corrupt, resync at a key frame

A damaged packet used to stop decoding: VP9 and AV1 returned the error and
the transcode or playback ended there. Now the video decoders follow an
**error policy**. By default a bad packet is **concealed**: the decoder
shows the last picture it decoded in its place, marks that picture
**corrupt**, and **resyncs at the next key frame**. This is what FFmpeg
does by default with libvpx and libdav1d. `-xerror` gives back the old
behaviour. VP9, AV1, H.264 and HEVC have it. All of it is safe Rust; the
AV1 side adds no `unsafe` beyond the existing `dav1d.rs` wrapper. H.264 and
HEVC reorder pictures, so they go through `ReorderRecovery`, which judges
pictures in display order (see [H.264 and HEVC](#h264-and-hevc)).

Around the decoders, filters that build new pictures keep the `corrupt`
flag ([Filters](#filters-keep-corrupt)), and the MP4 demuxer opens files
whose `moov` is damaged ([Damaged MP4 `moov`](#damaged-mp4-moov)).

## Pieces

| RMP | FFmpeg | Where |
| --- | --- | --- |
| `ErrorPolicy::{Conceal, Strict}` | default / `-xerror`, `err_detect=explode` | `codecs/resilience.rs` |
| `default_error_policy`, `set_default_error_policy`, `with_default_error_policy`, `RMP_ERROR_POLICY=conceal\|strict` | global options | `codecs/resilience.rs` |
| `Recovery`: policy, last good picture, resync flag, `ErrorStats` | `ERContext` / the player repeating a frame | `codecs/resilience.rs` |
| `VideoFrame::corrupt` | `AV_FRAME_FLAG_CORRUPT` | `core/frame/video/video.rs` |
| `vp9::header::is_key_frame` (first bytes of a packet) | `vp9_parser` key-frame flag | `codecs/vp9/header.rs` |
| `is_key_temporal_unit` (OBU headers + first frame-header bits) | `av1_parser` / `ff_av1_*` | `codecs/av1/mod.rs` |
| `ReorderRecovery`: damage by packet, pictures judged in display order | `H264Picture.recovered`, `HEVCContext.no_rasl_output_flag` | `codecs/resilience.rs` |
| H.264 resync points: IDR, recovery point SEI (`DecodedPicture::resync`) | `h->recovery_frame`, `frame_recovered` | `codecs/h264/decoder.rs` |
| HEVC resync points: IRAP (IDR, CRA, BLA) | `IS_IRAP` | `codecs/hevc/decoder.rs` |
| `Vp9Decoder`, `Av1Decoder`, `H264Decoder`, `HevcDecoder` `::with_error_policy` | `AVCodecContext.err_recognition` | the decoders |
| `Options::error_policy` (`-xerror`) | `-xerror` | `transcode.rs`, `main.rs` |
| `VideoFrame::with_corrupt`, set by the converter, overlay, crop, pad, yadif | `av_frame_copy_props` | `process/video.rs`, `process/filter/` |
| `boxes::walk`: clamp, skip damage, resync on a known box type | `mov_read_default` | `container/mp4/boxes.rs` |
| `Mp4Demuxer::damage()` → `MoovDamage` | the `mov.c` warnings | `container/mp4/demuxer.rs` |

## What happens to a packet

```
packet ──► resyncing and not a key frame? ──yes──► skip: repeat last good (corrupt)
              │ no
              ▼
           decode ──ok──► pictures out; key frame ⇒ resync done; remember last
              │ error
              ▼
   Strict: return the error
   Conceal: drop references ─► repeat last good (corrupt) ─► resyncing = true
```

* **One picture per lost packet.** The bad packet and every packet up to the
  next key frame each yield one copy of the last good picture. The copy
  has the packet's `pts`, `Keyframe::NonKey` and `corrupt = true`. Frame
  count and timing stay intact, so A/V sync survives. The copy shares the
  original's samples (an `Arc` clone), so concealing costs nothing per frame.
* **Nothing to repeat, nothing shown.** If the stream fails before any
  picture was decoded (it starts mid-GOP, or the first key frame is
  damaged), packets yield no pictures until a key frame decodes. They do
  not yield errors. `Strict` still errors, as before.
* **Frame-level, not block-level.** VP9 and AV1 predict from whole reference
  pictures, so after a loss every inter frame until the next key frame
  inherits the damage. Block concealment (H.264-style `error_resilience.c`)
  would show smeared garbage for the rest of the GOP. Repeating a clean
  picture is the better trade for these codecs.
* **Only bitstream errors are concealed.** An unsupported output layout
  (VP9 4:4:0, 10/12-bit sRGB) or failing to open rav1d is still an error
  under every policy. Concealing those would repeat a frame forever.
* **The state API is unchanged.** `Vp9DecoderState::decode_packet` /
  `Av1DecoderState::decode_packet` still return errors, and the H.264 /
  HEVC ones still return every picture as decoded (now tagged with `seq`,
  `damaged` and the resync flag). The policy applies at the
  `core::Decoder` level, which the pipeline and players use.

### VP9

On an error, `Vp9DecoderState::drop_references` brings the decoder back to
fresh. It clears the reference slots, probability contexts, segmentation
maps and previous motion vectors. It keeps the thread setting and the
picture/tile **pools**, so resyncing allocates nothing. A failed frame never
reached the slots: they are refreshed only at the end of a successful
frame. Clearing everything is still necessary, because the uncompressed
header may already have updated the persistent loop-filter/segmentation
state. `is_key_frame` reads the first frame of a superframe: frame marker,
profile, `show_existing_frame`, `frame_type` and the sync code. Intra-only
frames are *not* resync points, because later inter frames can still
reference slots they didn't refresh. `reset()` (seek) now also forgets the
last good picture, so a picture from before the seek is never repeated
after it.

### AV1

dav1d keeps a failed context's references and may hold a cached error, so
the context is **closed** and reopened at the key frame. The `av1C`
sequence header is re-sent first. Before closing it, `salvage()` drains the
frame threads. The pictures of earlier, good packets that were still in
flight come out ahead of the concealed one, so nothing good is lost with
`-threads` > 1. This needed a fix in `Context::flush_out`. The first
`dav1d_get_picture` after a send only *arms* drain mode, and normally the
decode loop's own call had armed it. After a failed send nothing had, so
`flush_out` stopped one round early and dropped a picture. It now stops
after two empty rounds. The key-frame test walks the OBUs (header,
extension, LEB128 size) to the first `OBU_FRAME` / `OBU_FRAME_HEADER`. A
key frame is `show_existing_frame = 0, frame_type = KEY_FRAME`, or any
frame of a `reduced_still_picture_header` sequence (tracked from sequence
headers, `av1C` included). An error that frame threads report only at
`flush` has no later packet to conceal for, so the queued pictures are
dropped.

### H.264 and HEVC

These decoders already conceal damaged macroblocks / CTBs themselves and
never stopped on damage, but nothing was marked corrupt, `-xerror` had no
effect, and the garbage spread to the end of the GOP. The VP9 model
(skip packets until a key frame, one copy per packet) doesn't fit them:
pictures come out in display order, B-frames decoded *after* a damaged
picture can be shown *before* it, and frame threads finish pictures up to
`threads - 1` packets late. So:

* **The decoder keeps decoding every packet.** POC, frame_num, the RPS and
  the DPB stay consistent, which a clean resync needs. Nothing is skipped
  (`ErrorStats::skipped` stays 0).
* **Damage is recorded by packet.** Each picture carries `seq`, the
  packet that started it. Damage comes from: slices whose header or
  reference lists fail, slice data that fails, macroblocks / CTBs no slice
  covered (lost slices, a lost field), H.264 frame_num gaps the SPS doesn't
  allow, HEVC reference pictures missing from the DPB, and packets cut short
  (a length prefix that no longer fits) or with no NAL units at all.
* **Pictures are judged in display order** (`ReorderRecovery::picture`).
  A picture from a packet before the first damaged one is shown as decoded,
  even if it is shown after a concealed one. Every picture from the
  damaged packet on is replaced by a corrupt copy of the last good one,
  with its own pts. This continues until an undamaged **resync point**
  decoded after the damage is *shown*. Its leading pictures (decoded after
  it, shown before it: HEVC RASL, H.264 open-GOP B-frames) are still
  replaced, because they predict from before it. One picture still comes
  out per picture decoded, in display order, so frame count and pts order
  survive B-frames.
* **Leading pictures' damage is forgotten at the resync point.** Trailing
  pictures never predict from RASL/RADL pictures (H.265 8.3.2). Every
  leading picture precedes every trailing one in decoding order, so the
  damage of packets up to the latest one shown is dropped. Otherwise a
  RASL picture whose references were lost would restart the loss after the
  CRA.
* **Ordering contract.** The decoder reports the damage of every packet up
  to `s` before it returns a picture of packet `s`. When a picture leaves,
  the pictures in flight decoded up to it are retired first. They are
  done or nearly done, because the picture waited for them. This is what
  makes the output identical for every thread count.
* **Resync points.** H.264: IDR pictures, and the picture a **recovery
  point SEI** names (its frame_num plus `recovery_frame_cnt`, reference
  pictures only, as FFmpeg's `recovery_frame`). Without the SEI, a stream
  with a single IDR (broadcast open GOPs, x264 `--intra-refresh`) would
  freeze for good after one loss. HEVC: IRAP pictures (IDR, CRA, BLA).
  A mid-stream CRA keeps NoRaslOutputFlag = 0, so its RASL pictures are
  decoded from damaged references and then hidden by the rule above.
* **After a seek** (`reset()`), nothing is shown until a resync point, and
  nothing from before the seek is repeated.
* **Strict.** The error comes from the call that finds the damage. With
  frame threads, slice-data damage is found when the picture's job is
  retired, at most `threads - 1` packets later.
* **Unsupported features stay errors.** As before, a packet that decodes
  nothing because of an unsupported feature (4:4:4 H.264, FMO, SP/SI
  slices...) errors under every policy. A damaged slice header no longer
  sets H.264's sticky `unsupported` (it used to make later empty packets
  fail with "truncated slice header").
* **Undetectable damage stays undetected.** Scrambled CABAC data can
  decode into a wrong picture without any syntax error, so the policy
  never sees it. FFmpeg has the same blind spot. The tests allow at most
  one damaged packet in eight to go unnoticed this way.

## Filters keep `corrupt`

A filter that outputs a new picture used to drop the flag, because
`VideoFrame::from_packed` / `from_planes` start with `corrupt = false`. Now
every one of them passes it on with `VideoFrame::with_corrupt`, as FFmpeg
filters do with `av_frame_copy_props`:

| Filter | Output is corrupt when |
| --- | --- |
| `VideoConverter` (scaling, pixel format, range; also `-s` / `-pix_fmt` in a transcode) | the input is |
| `crop`, `pad` | the input is |
| `overlay` | the main picture **or** the overlay picture drawn on it is |
| `yadif` | any of the previous, current and next pictures is |
| `fps`, `null`, identity conversion | unchanged: they pass or clone the input |

Overlay and yadif are stricter than FFmpeg, which copies the props of the
main / current picture only. Their output does contain pixels from the
other inputs, so a concealed one makes it wrong too. A player that dims or
counts concealed frames can read the flag after the filter graph.

## Damaged MP4 `moov`

`Mp4Demuxer::new` used to fail on most damage in `moov`: a box smaller than
its header stopped the walk (every track after it was lost), a size that
ran past its parent swallowed the boxes after it, a missing `mvhd` or a
`moov` cut short by the end of the file failed the open, and a sample table
shorter than its count dropped the track. Now the file opens as long as one
track can be read. Only "no `moov`" and "no playable track" remain errors.

* **`moov` cut short.** It is read as far as the file goes (FFmpeg reads
  it the same way). The last boxes are clamped to what's there.
* **Damaged boxes are skipped.** `boxes::walk` (used by `find`, so by every
  lookup in `moov`) treats as damage a box smaller than its header, a type
  that isn't printable, and an *unknown* type that runs past its parent. It
  then scans forward for the next header of a known box type (a list from
  ISO/IEC 14496-12, its codec bindings and QuickTime) and carries on. A
  *known* type that runs past its parent is clamped, as FFmpeg does. FFmpeg
  stops the walk at an undersized box; RMP resyncs instead, so the tracks
  after it survive.
* **A size damaged upwards.** A `trak` (or `mdia`, `stbl`, `moov`, `moof`
  and the other containers that can't hold their own type) that runs past
  its parent ends at the first nested box of its own type: that's where
  its siblings start. This scan is one level deep, so hostile nesting
  can't recurse.
* **Tracks.** A `trak` that fails to parse (no usable `mdhd`, `stsd`,
  `stsz`/`stz2` or `stco`/`co64`) is dropped and the others are kept. A
  damaged `tkhd` only loses the track id, which fragments need.
* **Sample tables cut short.** A count larger than its box is clamped to
  the entries present. The index keeps the samples all tables describe:
  missing `stts` deltas repeat the last one, missing `ctts` offsets are 0,
  samples past a cut `stss` are not key frames.
* **No `mvhd`.** The movie timescale is unknown, so edit lists give no
  empty-edit delay and the duration is the longest track's.
* **Reporting.** `Mp4Demuxer::damage()` returns `MoovDamage { truncated,
  skipped_boxes, dropped_tracks, cut_tracks, bad_mvhd }`, empty for an
  intact file. A damaged file also logs one line on open:
  `mp4: damaged moov (truncated, 1 track(s) dropped); playing the 1
  readable track(s)`.

Intact files walk exactly as before: every header is valid, so nothing is
skipped and no scan runs. The resync scan only runs after damage and moves
forward, so the walk stays linear.

## Choosing the policy

```rust
// Per decoder
let dec = Vp9Decoder::with_error_policy(ErrorPolicy::Strict);
let dec = Av1Decoder::with_threads(4).with_error_policy(ErrorPolicy::Conceal);
let dec = H264Decoder::with_error_policy(ErrorPolicy::Strict);
let dec = HevcDecoder::with_error_policy(ErrorPolicy::Conceal);

// Default for decoders created on this thread / process
with_default_error_policy(Some(ErrorPolicy::Strict), || transcode(...));
set_default_error_policy(Some(ErrorPolicy::Strict));
```

```
rmp -i damaged.webm out.y4m            # conceals; logs once per loss:
                                        # "vp9: ...; concealing until the next key frame"
rmp -xerror -i damaged.webm out.y4m    # stops at the first error
RMP_ERROR_POLICY=strict rmp -i ...     # same, from the environment
```

A decoder resolves its policy when its state is created, in this order:
explicit `with_error_policy`, `with_default_error_policy` on this thread,
`set_default_error_policy`, `RMP_ERROR_POLICY`, `Conceal`.
`error_stats()` on `Vp9DecoderState`, `Av1DecoderState`,
`H264DecoderState` and `HevcDecoderState` counts errors (damaged packets
for H.264/HEVC), skipped packets and concealed pictures.

## Tests

* `codecs::resilience::tests`: conceal/strict/restart logic, policy names
  and the thread-local override. `ReorderRecovery` gets B-frame
  interleaving, leading pictures, damage reported before a resync point
  that belongs after it, a damaged resync point, seeks, and Strict.
* `vp9_decoder_test::error_policy`: the fixture stream is decoded twice in
  a row, with packet 3 truncated, for `altref_176x144` (superframes, hidden
  alt-refs), `tiles_512x128` and `p2_420_12bit_99x61`. Up to packet 3 and
  from the second key frame on, the pictures are bit-identical to a clean
  decode. Between them, each packet yields exactly one corrupt copy of the
  last good picture with that packet's pts. `Strict` errors. A stream that
  starts mid-GOP yields nothing until its key frame. `is_key_frame` agrees
  with the stream.
* `av1_decoder_test::error_policy`: the same with `aom_96x64.mp4` (a key
  frame every 5 temporal units), with 1 and 3 rav1d threads. The frame
  count is kept and the decode is bit-exact after the resync.
* `h264_decoder_test::error_policy` / `hevc_decoder_test::error_policy`:
  open-GOP fixtures from x264 / x265 (`keyint=8:open-gop=1:bframes=3`,
  128x96, 24 frames; `h264_open_gop.mp4` has recovery point SEIs,
  `hevc_open_gop.mp4` has mid-stream CRAs with RASL pictures). Both are
  bit-exact against FFmpeg's framecrc. Every packet in turn has its second
  half scrambled. The output is checked against the policy's definition,
  written separately in `tests/common::check_reorder_concealment`. Pictures
  from earlier packets, and from the next resync point shown on, are
  bit-identical. Everything else is a corrupt copy of the last good
  picture with its own pts. The output is identical with 1, 3 and 8
  threads. Also tested: a closed-GOP H.264 stream (twice in a row), a
  truncated packet, Strict, and a seek. Clean H.264 fixtures never trip
  the policy.
* `filter_test::filters_that_build_new_frames_keep_the_corrupt_flag`:
  crop, pad, a crop+pad chain, yadif (picture *k* is corrupt iff *k*−1,
  *k* or *k*+1 is), overlay with a corrupt main picture and with a corrupt
  logo, and the converter for downscale + RGB, 4:4:4, upscale and
  identity.
* `boxes::tests::walk_*`: resync past an undersized box and an
  unprintable type, an oversized `trak` cut at its sibling, an unknown
  type that overruns treated as damage, and 200 000 nested oversized
  containers (no deep recursion).
* `mp4_demuxer_test::damaged_moov` (on `h264_bframes_aac.mp4`, `moov` at
  the end): an oversized and an undersized video `trak`, a zero `mdhd`
  timescale, a destroyed `mvhd`, and the file cut inside the audio
  `stco` and before the audio `stsz`. Every surviving track's packets
  (pts and bytes) match the intact file's, the cut track gives a prefix
  of them, and `damage()` reports each case. A file cut before any track
  is complete is still an error. `robustness_test` passes with
  `RMP_FUZZ_ROUNDS=3000`.
* The HEVC range-extension fixtures (`rext_*`, random CABAC slice data)
  are damage by construction: every picture ends without
  `end_of_slice_segment_flag`. Their bit-exactness test decodes below the
  policy, through `HevcDecoderState`.

## Next

The same `Recovery` drops into VP8 (`is_key_frame` is bit 0 of the frame
tag). For H.264/HEVC, an `ErrorPolicy` that shows the decoder's own
block-concealed pictures (flagged corrupt) instead of repeating the last
good one would match FFmpeg's default for those codecs. The filters that
keep `corrupt` still drop `hdr` (crop and pad could keep it as is). The MP4
demuxer doesn't look for a `moov` past a damaged top-level box (a damaged
`mdat` size before a trailing `moov` still fails); a scan for `moov` would
fix that at the cost of reading the file. Packets read through a damaged
`moov` carry no flag of their own.
