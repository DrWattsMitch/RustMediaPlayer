# Hardware decoding: `HwDecoder`, GPU frames and the `rmp-hwaccel` crate

RMP can decode video on the GPU. Frames stay in video memory as textures:
a player binds them directly, without a download or an upload. This is the
job of FFmpeg's `AVHWAccel` (`-hwaccel`), `AVHWDeviceContext`,
`AVHWFramesContext` and `-hwaccel_output_format`.

The work is split across two crates so the core stays free of `unsafe`:

| Crate | What it has | `unsafe` |
| --- | --- | --- |
| `rmp` (`src/hw/`) | The `HwDecoder` / `HwDevice` traits, `GpuFrame`, stream description, bitstream conversion, a slice-level H.264 front end, surface pools, display reordering, a readback adapter | none (`#![deny(unsafe_code)]` covers it) |
| `rmp-hwaccel` (`crates/rmp-hwaccel/`) | One backend per platform API, each implementing the `rmp::hw` traits | all of it, each block with a `SAFETY:` comment |

`rmp` doesn't depend on `rmp-hwaccel`. An application depends on both. So
does the `rmp` command-line tool, which lives in its own crate
(`crates/rmp-cli/`) for that reason; see [The CLI: `-hwaccel`](#the-cli--hwaccel).

## Backends

| Platform | Backend | Codecs | Frame (`NativeSurface`) | Readback |
| --- | --- | --- | --- | --- |
| macOS, iOS | VideoToolbox | H.264, HEVC (8/10-bit), AV1 (Apple M3 and later) | IOSurface-backed, Metal-compatible `CVPixelBuffer` (`420v` NV12 / `x420` 10-bit); `MetalTextureCache` wraps it as `MTLTexture`s | yes |
| Linux, BSD | VAAPI | H.264 (Constrained Baseline, Main, High, High 10) | VA surface; `GpuFrame::dma_buf()` exports DRM PRIME (DMA-BUF + modifier) for Vulkan, EGL or wgpu | yes |
| Windows | D3D11VA | H.264 (8-bit Baseline/Main/High) | One slice of an `ID3D11Texture2D` NV12 array (`D3D11_BIND_DECODER`, plus `SHADER_RESOURCE` where the driver allows it) | yes |
| Android | MediaCodec | H.264, HEVC, VP8, VP9, AV1 (whatever hardware codecs the device has) | `AHardwareBuffer` from an `AImageReader` (`AIMAGE_FORMAT_PRIVATE`, `GPU_SAMPLED_IMAGE`) | no (driver-private layout) |

VAAPI is loaded with `dlopen` at run time, so a Linux build with VAAPI
support still runs on machines without libva. Vulkan Video isn't
implemented yet. Its slice-level model fits behind the same H.264 front end
as VAAPI and D3D11VA (see "Not done").

## Using it

```rust
let stream = demuxer.streams().iter().find(|s| s.kind == StreamKind::Video).unwrap().clone();
match rmp_hwaccel::open(&stream) {
    Ok(mut hw) => {
        while let Some(packet) = demuxer.read()? {
            for frame in hw.decode(&packet)? {        // display order
                match frame.native() {
                    NativeSurface::CvPixelBuffer { pixel_buffer, .. } => { /* Metal */ }
                    NativeSurface::VaSurface { .. } => { let dmabuf = frame.dma_buf(); /* Vulkan/EGL import */ }
                    NativeSurface::D3d11Texture { texture, array_index, .. } => { /* SRV per plane */ }
                    NativeSurface::AHardwareBuffer { buffer } => { /* external image */ }
                    _ => {}
                }
            }
        }
        hw.flush()?;
    }
    // Every device's reason is in the message: log it, use software.
    Err(why) => { let decoder = Resolver::new().decoder_for(&stream)?; /* ... */ }
}
```

* `rmp_hwaccel::devices()` lists the platform's devices, and the reasons
  the others couldn't be opened. `rmp::hw::open_first(&devices, &config)`
  picks the first one whose `probe` accepts the stream.
* `HwStreamConfig::from_stream` gets codec, size, bit depth, chroma,
  profile/level, parameter sets, NAL framing and reorder depth from the
  container's `Parameters`. It reads `avcC`, `hvcC` and `av1C`, and Annex B
  extradata. Set `extra_surfaces` (FFmpeg's `extra_hw_frames`, default 6)
  to the number of frames the renderer keeps (swapchain + queue).
* A `GpuFrame` holds its surface until the frame is dropped. Surfaces come
  from a fixed pool. When the application holds more frames than the pool
  allows, `decode` fails with "surface pool exhausted" instead of reusing a
  surface the renderer may still be reading. The decoder's state is left
  untouched, so the same packet can be sent again after frames are
  released.
* `RawHandle`s are borrowed from the frame. They stay valid while the
  frame lives. Retain them with the platform call (`CFRetain`, `AddRef`,
  `AHardwareBuffer_acquire`) to keep them longer.
* `reset()` after a seek: output resumes at the next random access point.
* `ReadbackDecoder` wraps an `HwDecoder` as a regular `core::Decoder` that
  downloads each frame (NV12, or 10-bit planar 4:2:0). Use it for
  transcoding pipelines, not players.
* `cargo run --release -p rmp-hwaccel --example hwdecode -- file.mp4
  [--download]` shows the devices, the decision and the first frames'
  handles.

## How the backends differ

**Bitstream decoders: VideoToolbox, MediaCodec.** The platform parses the
stream. RMP converts the framing: VideoToolbox gets 4-byte length prefixes
and a `CMVideoFormatDescription` built from the parameter sets, and
MediaCodec gets Annex B plus `csd-0`/`csd-1`. RMP also collects in-band
SPS/PPS for MPEG-TS streams and reopens the session when they change.
VideoToolbox returns pictures in decode order, so
`ReorderQueue` puts them in presentation order, with the depth taken from
the SPS (`max_num_reorder_frames` / `sps_max_num_reorder_pics`). Each
frame's timestamp and key-frame flag travel with it through the frame
refcon (VideoToolbox) or `presentationTimeUs` (MediaCodec). Only hardware
MediaCodec codecs are used: `c2.android.*` and `OMX.google.*` are software,
and RMP's own decoders beat them.

**Slice-level accelerators: VAAPI, D3D11VA (and Vulkan Video).** These
APIs only reconstruct macroblocks. Everything around them is
`rmp::hw::h264::H264AccelDecoder`, in safe Rust. It is FFmpeg's
`h264dec.c` + `h264_refs.c` driving an `AVHWAccel`:

* SPS/PPS and slice headers are parsed with RMP's own parsers
  (`codecs::h264::params`, `slice`), POCs with `dpb::PocState`.
* Picture boundaries follow 7.4.1.2.4. Redundant slices are dropped.
* A frame-only DPB with sliding window, MMCO 1-6, long-term references,
  `max_long_term_frame_idx`, and "non-existing" frames for `frame_num`
  gaps.
* RefPicList0/1 per slice: initial ordering by PicNum or POC, the
  L1 = L0 swap, then modification. The lists are indices into the DPB that
  the picture sees.
* Output order by POC, with the SPS reorder depth. Output is flushed at IDR
  and at MMCO 5.
* Each picture goes to an `H264Accel` as one `H264Picture`: SPS, PPS,
  target surface, POCs, the reference set, and per slice the escaped NAL,
  parsed header, `slice_data_bit_offset` and lists. That holds everything
  that `VAPictureParameterBufferH264` + `VASliceParameterBufferH264` +
  `VAIQMatrixBufferH264` and `DXVA_PicParams_H264` + `DXVA_Qmatrix_H264` +
  `DXVA_Slice_H264_Short` take. Scaling lists are given in zig-zag order.
  That is what FFmpeg, Mesa and the Intel drivers use, even though `va.h`
  says "raster".

The front end refuses interlaced streams (`frame_mbs_only_flag = 0`: PAFF
and MBAFF) in `probe`. A player falls back to the software decoder, which
handles them.

D3D11VA uses the "short" slice format (`ConfigBitstreamRaw = 2`): the
driver parses the slice headers. Slices are sent as Annex B, padded to 128
bytes as FFmpeg does. `DecoderBeginFrame` is retried on `E_PENDING`.

## FFmpeg correspondence

| RMP | FFmpeg |
| --- | --- |
| `HwDevice` (`VaapiDevice`, `D3d11vaDevice`, ...) | `AVHWDeviceContext` (`av_hwdevice_ctx_create`) |
| `HwDecoder` | a decoder with `hw_device_ctx` + `get_format` choosing the hw pixel format |
| `GpuFrame`, `GpuTexture::native` | `AVFrame` with `AV_PIX_FMT_VAAPI` / `D3D11` / `VIDEOTOOLBOX` / `MEDIACODEC` |
| `SlotPool`, `Slot` | `AVHWFramesContext` with `initial_pool_size` |
| `HwStreamConfig::extra_surfaces` | `extra_hw_frames` |
| `H264Accel` | `AVHWAccel` (`start_frame` / `decode_slice` / `end_frame`) |
| `GpuFrame::download`, `ReadbackDecoder` | `av_hwframe_transfer_data`, `-hwaccel X` without an output format |
| `GpuFrame::dma_buf` | `av_hwframe_map` to `AV_PIX_FMT_DRM_PRIME` |
| `bitstream::to_annex_b` / `to_length_prefixed` | `h264_mp4toannexb` / `hevc_mp4toannexb` |

## Tests

Runs everywhere (CI has no GPU):

* `hw::tests::h264_front_end_matches_software_*`: a mock accelerator
  records the reference lists of every slice, as (POC, long-term) pairs,
  and the output order. They must equal those of RMP's software H.264
  decoder, which is bit-exact with FFmpeg. The decoder gets a test-only
  trace hook for this (`decoder::ref_list_trace`, `#[cfg(test)]`). The
  streams are:
  * `mp4/h264_hw_refs.mp4`, new: x264, 6 refs, B-pyramid with MMCO 1,
    `weightp=2` with duplicated references and list modification, weighted
    B, two slices per picture.
  * the existing `h264_high_tools` (scaling matrices, temporal direct,
    implicit weights), `h264_cavlc_baseline` and `h264_bframes_aac`.
* The same stream as Annex B with in-band SPS/PPS and no extradata
  (MPEG-TS style).
* Surface accounting: a small pool lasts forever when frames are dropped.
  Holding every frame makes the pool run out with an error, and no surface
  is ever handed out twice while it is held.
* `reset()` into the middle of a GOP resumes at the next IDR with no
  corrupt frames.
* 20 rounds of lost packets, flipped bits and truncated packets: no panic,
  no spurious "unsupported", no leaked surfaces. 500 rounds were run once
  in release.
* Interlaced streams are refused. Annex B and length-prefix round trips.
  Reorder queue. `open_first` reports every refusal. `avcC`/`av1C`
  descriptions.
* `rmp-hwaccel`: VA bitfield packing, profile mapping, NV12 readback
  cropping, and the VA structure layouts and constants compared with
  the installed `va.h` (libva 1.20) through a generated C program. DXVA
  layouts are asserted at compile time and checked against mingw-w64's
  `dxva.h` with `crates/rmp-hwaccel/tools/check_dxva_layout.sh`.

Needs a GPU:

* `crates/rmp-hwaccel/tests/matches_software.rs` decodes the four H.264
  fixtures on whatever device `rmp_hwaccel::open` finds, reads every frame
  back, and requires it to equal the software decoder byte for byte, in
  the same order. Where no device takes a stream, it prints why and skips
  it.

Build checks: `rmp-hwaccel` type-checks (`cargo check` / `clippy
--all-targets`, no warnings) for `aarch64-apple-darwin`,
`x86_64-pc-windows-msvc`, `aarch64-linux-android` and
`x86_64-unknown-linux-gnu`.

**Not yet run on real hardware.** The work was done on a Linux machine
with no GPU, so none of the four backends has decoded a frame. Run
`cargo test -p rmp-hwaccel -- --nocapture` on a Mac (VideoToolbox), a
Linux box with `/dev/dri/renderD128` (VAAPI) and a Windows PC (D3D11VA) to
check them. Android needs an APK or `cargo ndk` + `adb`.

## The CLI: `-hwaccel`

`rmp -hwaccel <method>` decodes video on the GPU when a transcode re-encodes
it, with FFmpeg's meanings:

| Value | Behavior |
| --- | --- |
| `none` (default) | Software decoding; no device is opened |
| `auto` | The first device (`rmp_hwaccel::devices()` order) that probes and opens the stream. Otherwise software, with a warning that gives each device's reason |
| `videotoolbox`, `vaapi`, `d3d11va`, `mediacodec` | That backend. If its device can't be opened the command fails (FFmpeg's "Device creation failed"). If it opens but refuses the stream (codec, profile, bit depth, size), decoding falls back to software with a warning |

`vulkan` is refused because the backend doesn't exist yet, and FFmpeg-only
names (`cuda`, `qsv`, `dxva2`, ...) say they aren't supported by RMP.
`rmp -hwaccels` lists the devices this machine has and why the others
couldn't be opened. The stream summary ends in `(decoded on videotoolbox)`
or `(decoded in software)` whenever `-hwaccel` is given, and fallbacks print
`rmp: <input>: warning: ...` on stderr. Stream copies and the overlay
input never use the GPU.

How it fits together:

* `rmp::hw::HwAccel` is the parsed value and `rmp::transcode::Options`
  carries it (`Options::apply("-hwaccel", ...)`).
* `rmp::hw::HwDevices` is how a caller hands `rmp` its devices without a
  dependency on `rmp-hwaccel`: a function that opens them on demand. The
  CLI passes `rmp_hwaccel::devices`; a library caller that sets none gets
  software decoding under `auto` and an error for a named backend.
* `rmp::hw::choose` applies the rules above for one stream, and
  `HwChoice::into_decoder` wraps a hardware decoder in `ReadbackDecoder`
  so frames enter the filters and encoder like software ones.
* The binary moved from `src/main.rs` to `crates/rmp-cli/` (package
  `rmp-cli`, binary still `rmp`), with its tests in
  `crates/rmp-cli/tests/cli.rs`. The workspace's `default-members` keeps
  `cargo build`, `run` and `test` at the root covering it.

Tests: `src/hw/select.rs` checks the selection rules with fake devices,
and a full transcode whose "hardware" decoder wraps the software one must
give byte-identical output. `crates/rmp-cli/tests/cli.rs` runs the binary
(`-hwaccels`, `-hwaccel auto` working or warning, unknown and foreign
backends refused). On a Mac, `rmp -hwaccel videotoolbox -i in.mp4 out.y4m`
is the first real-hardware check of the CLI path.

## Not done

* **Vulkan Video** (`VK_KHR_video_decode_h264/h265/av1`). The H.264 front
  end already produces what `StdVideoDecodeH264PictureInfo` and the DPB
  slot setup need. What's missing is the session, the parameter objects,
  the DPB images, the bitstream buffer and the queries, in `ash`.
* **HEVC, VP9 and AV1 on VAAPI and D3D11VA.** Each needs its own
  slice-level front end, as H.264 has here. RMP's HEVC and VP9 parsers
  already exist (`codecs::hevc::ps` / `slice`, `codecs::vp9::header`),
  and AV1 would need an OBU header parser.
* **Interlaced H.264** (PAFF/MBAFF) in the front end: field pictures,
  field reference lists, second-field pairing. It falls back to software.
* **VP8/VP9 on VideoToolbox** (`VTRegisterSupplementalVideoDecoderIfAvailable`
  plus a `vpcC` atom).
* **Long-format DXVA slices** (`ConfigBitstreamRaw = 1`), which some old
  drivers offer as their only option.
* **Color metadata.** `GpuFrame::color` is left unspecified. VideoToolbox
  attaches it to the pixel buffer itself.
* **`-hwaccel_device`** (pick a VAAPI render node or a GPU by index) and
  **`-hwaccel_output_format`** (keep frames on the GPU through a GPU
  encoder). RMP's encoders are software, so frames are always read back.
* **Falling back mid-stream.** As in FFmpeg, the choice is made when the
  stream is opened; a hardware decode error later ends the transcode.
