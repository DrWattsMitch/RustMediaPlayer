#!/usr/bin/env python3
"""Writes the per-frame AV1 header fields that FFmpeg's trace_headers bitstream
filter prints, one line per frame header, as golden data for
src/hw/tests_codecs.rs (av1_headers_match_ffmpeg_trace_headers).

usage: av1_golden.py IN.mp4 OUT.headers
"""
import re, subprocess, sys
src, out = sys.argv[1], sys.argv[2]
keys = ["show_existing_frame","frame_to_show_map_idx","frame_type","show_frame","showable_frame","error_resilient_mode",
 "order_hint","primary_ref_frame","refresh_frame_flags","base_q_idx","loop_filter_level[0]","loop_filter_level[1]",
 "loop_filter_sharpness","cdef_bits","cdef_damping_minus_3","reference_select","skip_mode_present","allow_warped_motion",
 "reduced_tx_set","apply_grain","grain_seed","update_grain","num_y_points","uniform_tile_spacing_flag","delta_q_present",
 "tx_mode_select","segmentation_enabled","interpolation_filter","is_filter_switchable","lr_type[0]","lr_unit_shift",
 "is_global[1]","is_global[2]","is_global[3]","is_global[4]","is_global[5]","is_global[6]","is_global[7]","tile_size_minus_1",
 "frame_refs_short_signaling","use_ref_frame_mvs","allow_high_precision_mv"]
p = subprocess.run(["ffmpeg","-hide_banner","-i",src,"-c","copy","-bsf:v","trace_headers","-f","null","-"],capture_output=True,text=True)
frames=[]; cur=None
for line in p.stderr.splitlines():
    m = re.search(r"\] (Frame Header|Tile Group|Sequence Header|Temporal Delimiter|Frame)\s*$", line)
    if m:
        if m.group(1)=="Frame Header":
            cur=[]; frames.append(cur)
        continue
    m = re.search(r"\]\s+\d+\s+(\S+)\s+\S+ = (-?\d+)\s*$", line)
    if m and cur is not None:
        k, v = m.group(1), m.group(2)
        k2 = re.sub(r"\[\d+\]$","",k) if k.startswith("tile_size_minus_1") else k
        if k2 in keys:
            cur.append(f"{k2}={v}")
open(out,"w").write("\n".join(" ".join(f) for f in frames)+"\n")
print(len(frames), "frames")
