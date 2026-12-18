# AV1 fixtures

* `*.mp4` / `*.mkv`: libaom and SVT-AV1 encodes (8 and 10-bit, alt-ref
  with film grain and tiles, global motion with loop restoration).
* `*.framecrc`: FFmpeg's decoded-frame checksums, for the software decoder.
* `*.headers`: per-frame header fields as printed by FFmpeg's
  `trace_headers` bitstream filter, one line per frame header. They are the
  golden data for `av1_headers_match_ffmpeg_trace_headers` in
  `src/hw/tests_codecs.rs`, which checks `codecs::av1_headers` (the OBU,
  sequence and frame header parser behind the hardware AV1 front end).
  Regenerate with:

      python3 tools/av1_golden.py tests/fixtures/av1/svt_10bit.mp4 tests/fixtures/av1/svt_10bit.headers

  (which runs `ffmpeg -i IN -c copy -bsf:v trace_headers -f null -`).
