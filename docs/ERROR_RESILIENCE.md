# Decoder error policy: conceal, mark corrupt, resync at a key frame

A damaged packet used to stop decoding: VP9 and AV1 returned the error and
the transcode or playback ended there. Now the video decoders follow an
**error policy**. By default a bad packet is **concealed**: the decoder
shows the last picture it decoded in its place, marks that picture
**corrupt**, and **resyncs at the next key frame**. This is what FFmpeg
does by default with libvpx and libdav1d. `-xerror` gives back the old
behaviour. VP9 and AV1 have it so far. All of it is safe Rust; the AV1
side adds no `unsafe` beyond the existing `dav1d.rs` wrapper.

## Pieces

| RMP | FFmpeg | Where |
| --- | --- | --- |
| `ErrorPolicy::{Conceal, Strict}` | default / `-xerror`, `err_detect=explode` | `codecs/resilience.rs` |
| `default_error_policy`, `set_default_error_policy`, `with_default_error_policy`, `RMP_ERROR_POLICY=conceal\|strict` | global options | `codecs/resilience.rs` |
| `Recovery`: policy, last good picture, resync flag, `ErrorStats` | `ERContext` / the player repeating a frame | `codecs/resilience.rs` |
| `VideoFrame::corrupt` | `AV_FRAME_FLAG_CORRUPT` | `core/frame/video/video.rs` |
| `vp9::header::is_key_frame` (first bytes of a packet) | `vp9_parser` key-frame flag | `codecs/vp9/header.rs` |
| `is_key_temporal_unit` (OBU headers + first frame-header bits) | `av1_parser` / `ff_av1_*` | `codecs/av1/mod.rs` |
| `Vp9Decoder::with_error_policy`, `Av1Decoder::with_error_policy` | `AVCodecContext.err_recognition` | the decoders |
| `Options::error_policy` (`-xerror`) | `-xerror` | `transcode.rs`, `main.rs` |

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
  `Av1DecoderState::decode_packet` still return errors. The policy applies
  at the `core::Decoder` level, which the pipeline and players use.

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

## Choosing the policy

```rust
// Per decoder
let dec = Vp9Decoder::with_error_policy(ErrorPolicy::Strict);
let dec = Av1Decoder::with_threads(4).with_error_policy(ErrorPolicy::Conceal);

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
`Vp9DecoderState::error_stats()` / `Av1DecoderState::error_stats()` count
errors, skipped packets and concealed pictures.

## Tests

* `codecs::resilience::tests`: conceal/strict/restart logic, policy names
  and the thread-local override.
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

## Next

The same `Recovery` drops into the other video decoders: VP8 (`is_key_frame`
is bit 0 of the frame tag), H.264 and HEVC (IDR/CRA/BLA as resync points;
HEVC already logs and carries on after some errors), and H.264's
`error_resilience.c`-style block concealment if wanted. Filters that build
new frames (scaling, pixel conversion, overlay) don't carry `corrupt`
forward yet. A
player that wants to dim or count concealed frames should read the flag
from the decoder output.
