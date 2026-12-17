# Filters: crop, pad, yadif, fps, overlay and loudnorm

`rmp::process::filter` is RMP's counterpart to FFmpeg's `libavfilter` for
the filters people use most between decoding and encoding. Before it,
`process/` could resample, remix, scale and dither (`libswresample` and
`libswscale`); these filters fill the rest of the everyday `-vf` / `-af`
toolbox.

| Filter | FFmpeg | Kind | Parity with FFmpeg 6.1 |
| --- | --- | --- | --- |
| `crop` | `vf_crop` | video, zero-copy | bit-exact |
| `pad` | `vf_pad` | video | bit-exact (8 and 10-bit tested) |
| `yadif` | `vf_yadif` | video, temporal | bit-exact, all four modes, both parities, 8 and 10 bits |
| `fps` | `vf_fps` | video timing | bit-exact frame selection and timestamps |
| `overlay` | `vf_overlay` | two video inputs | bit-exact for 8-bit 4:2:0 and 4:4:4 main video; within 2 codes at 10 bits |
| `loudnorm` | `af_loudnorm` | audio, EBU R128 | same algorithm; output loudness within ~0.05 LU of FFmpeg's on the test material |

`null` and `anull` (pass-through) are accepted too. Scaling and pixel
formats stay with `-s` / `-pix_fmt` / `-sws_flags`, which run after the
chain like FFmpeg's implicit final `scale`.

## Command line

```bash
rmp -i in.mp4 -vf "crop=iw/2:ih/2:iw/4:ih/4" out.mp4        # centre quarter
rmp -i in.mp4 -vf "pad=ih*16/9:ih:(ow-iw)/2:0" wide.mp4       # pillarbox to 16:9
rmp -i in.ts -vf yadif=send_field out.mp4                     # deinterlace, 50i -> 50p
rmp -i in.mp4 -r 24 out.mp4                                   # -r is an fps filter
rmp -i in.mp4 -i logo.y4m -vf "overlay=W-w-10:H-h-10" out.mp4 # bottom-right logo
rmp -i in.mp4 -i pip.mp4 -filter_complex "[0:v][1:v]overlay=10:10" out.mp4
rmp -i talk.wav -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json talk.flac
```

Options:

- `-vf`, `-filter:v`, `-filter_complex`, `-lavfi`: the video chain.
  `-filter_complex` accepts a single linear chain; link labels such as
  `[0:v][1:v]` and `[out]` are accepted and ignored.
- `-af`, `-filter:a`: the audio chain.
- `-r <rate>`: appends `fps=<rate>` to the video chain. (FFmpeg's own `-r`
  goes through its vsync logic and can differ from `fps` by a frame at the
  ends of the stream; RMP's is exactly the `fps` filter.)
- A second `-i`: the overlay input. It is decoded on its own thread
  (`rmp-overlay`), so the main pipeline never waits on its demuxer.

Any filter, or `-r`, makes the stream re-encode (as `-s` does), and the
encoder is set up for the filtered size and frame rate. Chains are parsed
and checked when the option is read, so a typo fails before any work is
done. `loudnorm`'s report (with `print_format=summary|json`) is printed
after the stream lines.

## Syntax

FFmpeg's: filters separated by `,`; options after `=`, separated by `:`;
each either positional, in the filter's option order, or `key=value`.
Positional options come first (`pad=640:480:y=10`, not `pad=640:y=10:480`).
`'quoted'` text and `\`-escaped characters are literal. As a convenience
beyond FFmpeg, `,` and `:` inside parentheses do not split, so
`crop=min(iw,ih):min(iw,ih)` works without escaping.

Size and position options are expressions (`expr.rs`, after
`libavutil/eval`): numbers, `+ - * / ^`, parentheses, the filter's
variables, `PI`, `E`, `PHI`, `NAN`, `INF`, and the functions `abs min max
floor ceil round trunc sqrt pow exp log sin cos tan mod clip between if
ifnot lt lte gt gte eq not`.

## The filters

### crop

`crop=w:h:x:y[:keep_aspect][:exact]`, defaults `iw:ih:(in_w-out_w)/2:(in_h-out_h)/2`.
Variables: `in_w`/`iw`, `in_h`/`ih`, `out_w`/`ow`, `out_h`/`oh`, `a`, `sar`,
`dar`, `hsub`, `vsub`; `x` and `y` also `x`, `y`, `n`, `t`, `pos` and are
re-evaluated every frame (a moving crop: `crop=320:240:x=n*2`).

As in FFmpeg: `w`, then `h`, then `w` again are evaluated (so each may use
the other); values round to nearest (ties to even, `lrint`); the window is
clamped into the picture; without `exact=1`, size and position are rounded
down to the chroma subsampling. `keep_aspect` is accepted with no effect,
since RMP frames carry no sample aspect ratio.

Cropping copies nothing: the output frame's `PlaneRef`s point into the
input's buffers at an offset, exactly as FFmpeg moves `data[]` pointers
(see [ZERO_COPY.md](ZERO_COPY.md)).

### pad

`pad=w:h:x:y:color`, defaults `iw:ih:0:0:black`, variables as crop's (no
`n`/`t`). FFmpeg's rules: a size of 0 means the input's; `h` is evaluated
after `w`, then `w` again (so `pad=ih*16/9:ih` works); a negative or
overflowing `x`/`y` centres the picture (`pad=iw+20:ih+20:-1:-1`); sizes
and offsets round down to the chroma subsampling. Only `eval=init` is
supported.

Colours: names (`black`, `white`, `red`, `navy`, `gray`, ... 31 of FFmpeg's),
`#RRGGBB[AA]` or `0xRRGGBB[AA]`, optionally `@alpha` (`white@0.5`). In YUV
they are converted as `ff_draw_color` does: BT.601, limited range,
normalised and scaled to the output depth (white is 943 at 10 bits, not
`235 << 2`). Alpha is written only to formats that have it.

### yadif

`yadif=mode:parity:deint`. `mode`: `send_frame` (0, default),
`send_field` (1, doubles the frame rate), `send_frame_nospatial` (2),
`send_field_nospatial` (3). `parity`: `auto` (default; top field first,
since RMP frames carry no field-order flag), `tff`, `bff`. `deint`: `all`
or `interlaced` (the same here, for the same reason).

A port of FFmpeg's `filter_line_c` / `filter_edges` / `filter_slice`: for
each sample of the field being rebuilt, a spatial prediction (the best of
five edge directions through the lines above and below, compared over
three pixels, skipped within 3 pixels of the left/right edges), clamped to
what the temporal neighbours allow (previous and next frame, with the
"spatial interlacing check" over two lines unless a `nospatial` mode or the
second/second-to-last line). Integer arithmetic throughout, so output is
bit-exact with FFmpeg for every mode, parity and bit depth tested.

Timing follows `yadif_common.c`: the first frame is output when the second
arrives, the last at the end of the stream with a copy of itself as "next"
(stamped one frame later); in `send_field` modes the second field is
stamped halfway between frames, in a time base of twice the resolution.

Large planes are split into bands of rows across threads (`-threads`), as
FFmpeg's slice threading. The code is safe scalar Rust (no SIMD yet): on
the test machine about 26 ms per 1080p frame per core, against about 6 ms
for FFmpeg's single-threaded SIMD.

Beyond FFmpeg, yadif here also runs on NV12 and packed RGB (each
interleaved component filtered on its own), so a chain never has to
convert first.

### fps

`fps=fps:start_time:round:eof_action`, defaults `25`, none, `near`,
`round`. Rates: `30`, `29.97` (= 2997/100, as `av_parse_video_rate`),
`30000/1001`, `ntsc`, `pal`, `film`, `ntsc-film`, `qntsc`, `qpal`.

`vf_fps.c`'s algorithm: input timestamps are rescaled into `1/fps` with the
rounding mode (FFmpeg's `av_rescale_q_rnd`, halves away from zero for
`near`); with two frames buffered, the first is dropped if the second is
due by the next output tick, otherwise output (stamped with the tick) and
the tick advances. At the end, the last frame repeats up to its end time,
taken as its timestamp plus the interval since the frame before (FFmpeg
has the frame duration; for constant-rate input they are the same).
Frames without a timestamp pass through.

### overlay

`overlay=x:y:eof_action:eval:shortest:format:repeatlast:alpha`. Variables
for `x`/`y`: `main_w`/`W`, `main_h`/`H`, `overlay_w`/`w`, `overlay_h`/`h`,
`hsub`, `vsub`, `x`, `y`, `n`, `t`, `pos`. A `NaN` position hides the
overlay, so `x='if(gte(t,2),10,NAN)'` shows it from 2 s.

- Timing (framesync): each main frame takes the latest overlay frame stamped
  at or before it; main frames before the first overlay frame pass through.
  `eof_action=repeat` (default) keeps the last overlay frame,
  `endall`/`shortest=1` ends the output with the overlay, `pass`/
  `repeatlast=0` returns to the main video alone.
- Blending: the overlay is converted (by the existing `VideoConverter`) to
  YUVA 4:4:4, or RGBA for RGB main video, then mixed as
  `main·(1−α) + overlay·α` with rounding. Subsampled chroma uses the mean
  alpha over the chroma block and the alpha-weighted mean overlay chroma.
  Main alpha becomes `α + main_α·(1−α)`. Positions round down to the chroma
  subsampling, as FFmpeg's `normalize_xy`.
- Unlike FFmpeg, whose `format` option (default `yuv420`) converts the main
  video before blending, RMP always blends in the main video's own format
  and keeps it. `format` is accepted and ignored; `alpha=premultiplied` is
  not supported. Against FFmpeg with the matching `format`, the output is
  identical for 8-bit 4:2:0 / 4:4:4 and within 2 codes for 10-bit (where
  FFmpeg converts the 8-bit overlay to 10 bits with swscale).

### loudnorm (and the EBU R128 meter)

`ebur128.rs` is a meter after `libebur128` (which FFmpeg embeds): BS.1770-4
K-weighting with coefficients derived for the actual rate, channel weights
(L/R/C 1.0, surrounds 1.41, LFE 0, libebur128's default channel order, dual
mono option), momentary (400 ms) and short-term (3 s) loudness, gated
integrated loudness (-70 LUFS absolute, -10 LU relative, 400 ms blocks
every 100 ms), loudness range (3 s blocks every second, -20 LU relative
gate, 10th-95th percentile) and true peak (49-tap Hann-windowed sinc, 4x
below 96 kHz). Its integrated loudness matches FFmpeg's `ebur128` filter.

`loudnorm=I:LRA:TP:measured_I:measured_LRA:measured_TP:measured_thresh:offset:linear:dual_mono:print_format`,
FFmpeg's names, defaults (-24 LUFS, 7 LU, -2 dBTP) and ranges.

- **Linear mode** (second pass): when all four `measured_*` values are
  given, `linear=1`, and a constant gain of `I − measured_I` keeps the true
  peak under `TP` and `measured_LRA ≤ LRA`, the whole input gets that one
  gain, with no delay. Inputs shorter than 3 s are normalised linearly too,
  with the gain capped so the peak stays under `TP` (FFmpeg's fallback).
- **Dynamic mode**: FFmpeg's algorithm. The input is delayed by 3 s; every
  100 ms the short-term loudness of the newest 3 s sets a gain toward `I`,
  keeping the deviation from the integrated loudness within `LRA/2`; quiet
  passages under the relative gate hold the previous gain (rising 0.5 % per
  frame until the output reaches the target); gains are smoothed by a
  21-tap Gaussian (σ = 3.5) and interpolated per sample. The buffer
  positions (210 ms lead, Gaussian centred 10 frames ahead) mirror
  FFmpeg's, so the gain curve is the same.
- **Limiter**: a look-ahead true-peak limiter keeps the output under `TP`:
  sliding minimum of the required gain over a 10 ms window, smoothed by a
  10 ms box filter (so the gain is always at or below what each sample
  needs), 100 ms linear release, detection on the 4x-oversampled peak, and
  a final hard clip at the ceiling.

Differences from FFmpeg, on purpose: FFmpeg runs dynamic mode at 192 kHz
(it inserts a resampler so sample peak approximates true peak, and outputs
192 kHz unless `-ar` follows); RMP keeps the input rate and oversamples
only the peak detector. FFmpeg's limiter is a hand-rolled state machine;
RMP's is the min/box design above. The output is interleaved `f64`
(FFmpeg's `dbl`) with exactly as many samples as the input, continuing the
input's timestamps; the usual converter (with dither) takes it to the
encoder's format.

The report's `input_*` values are this meter's measurement of the input at
its own rate; FFmpeg's are measured on the 192 kHz resampled input with
libebur128's histogram mode and can differ by a few tenths of a LU (the
meter here agrees with FFmpeg's `ebur128` filter). Output loudness agrees:
on the 25 s two-level test programme, FFmpeg and RMP both measure
-16.15 LUFS for `I=-16`.

## Library

```rust
use rmp::process::{VideoChain, AudioChain, VideoLink};
use rmp::process::filter::overlay::FrameList;

let mut video = VideoChain::parse("yadif,crop=iw-16:ih-16,pad=iw+16:ih+16:8:8")?;
let link = video.configure(&VideoLink::new(1920, 1080, pixel, Some(frame_tb)))?; // output size / rate
for frame in decoded { for out in video.push(frame)? { /* encode */ } }
for out in video.flush()? { /* encode */ }

let mut logo = VideoChain::parse("overlay=W-w-10:10")?;
logo.set_source(Box::new(FrameList::new([logo_frame])));   // any VideoSource

let mut audio = AudioChain::parse("loudnorm=I=-16:print_format=json")?;
// push / flush the same way; audio.reports() after flush
```

Each filter implements `VideoFilter` or `AudioFilter` (`configure`,
`filter`, `flush`), and can be built directly (`Crop::new`, `Yadif::new`,
`Fps::new`, `Loudnorm::new(...).with_measured(...)`, ...). A chain
configures itself from the first frame if `configure` wasn't called, and
reconfigures if the input size or format changes.

## Tests

- Unit tests in each module (parsing, expressions, every filter's edge
  cases).
- `tests/process/filter_test.rs`: crop, pad, yadif (8-bit 4:2:0 in three
  modes, 10-bit 4:2:2 `send_field` bff), fps and a filter chain, compared
  byte for byte with FFmpeg 6.1's output (fixtures in
  `tests/fixtures/process/filters`, made by `tools/make_fixtures.sh`);
  overlay with an alpha logo, also byte for byte; crop's buffer sharing; an
  EBU Tech 3341-style gating case; loudnorm against FFmpeg's result on the
  same programme.
- `crates/rmp-cli/tests/cli.rs`: filters from the command line into H.264/AAC and Y4M,
  the overlay's second `-i` through `-filter_complex`, and option errors.
