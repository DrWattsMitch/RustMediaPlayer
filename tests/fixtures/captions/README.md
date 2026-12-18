# Closed caption fixtures

* `h264_a53_bframes.mp4`: 11 s of 64x48 H.264 with B-frames (decode order
  differs from presentation order) whose pictures carry ATSC A/53 `cc_data`
  in SEI: a CEA-608 field-1 pair per picture (pop-on, special and extended
  characters, mid-row underline, roll-up, paint-on with tab offsets) and three
  CEA-708 service-1 packets. Made with `tools/make_cc_fixture.py` from an
  x264 encode:

      ffmpeg -f lavfi -i testsrc=size=64x48:rate=30 -t 11 -c:v libx264 -bf 2 -g 30 \
        -pix_fmt yuv420p -preset ultrafast -tune zerolatency -x264-params bframes=2:b-adapt=0 src.mp4
      python3 tools/make_cc_fixture.py src.mp4 h264_a53_bframes.mp4

* `h264_a53_bframes.ffmpeg.srt`: FFmpeg 6.1.1's CEA-608 decode of it,
  `ffmpeg -f lavfi -i "movie=h264_a53_bframes.mp4[out+subcc]" -map 0:1 ref.srt`,
  with the `<font face="Monospace">` wrapper and CRLF line breaks removed.
* `c608.mov`: the same captions as an MP4 `c608` track (FFmpeg: SCC from
  the `subcc` output, then `-c copy` into MOV, which retimes it to SCC
  frame times); `c608.ffmpeg.srt` is FFmpeg's decode of it
  (`ffmpeg -i c608.mov -map 0:1 ref.srt`), cleaned up the same way.

FFmpeg has no CEA-708 decoder; the expected 708 cues in the tests follow
from the packets the script writes.
