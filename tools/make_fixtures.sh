#!/usr/bin/env bash
# Regenerates the test fixtures with FFmpeg (built with libmp3lame, libx264,
# libvpx, libopus and libvorbis). Fixture byte counts are asserted in tests, so if you change a
# command here, update the expected packet counts (see `ffprobe -count_packets`).
set -euo pipefail
cd "$(dirname "$0")/../tests/fixtures"
mkdir -p mp3 mp4
ff() { ffmpeg -hide_banner -loglevel error -y "$@"; }

ff -f lavfi -i "aevalsrc='0.4*sin(2*PI*440*t)+0.1*sin(2*PI*2500*t)*lt(mod(t,0.25),0.02)|0.4*sin(2*PI*660*t)':s=44100:d=1" \
	-c:a libmp3lame -b:a 128k -metadata title="RMP Fixture" -metadata artist="RMP Tests" -metadata album="Fixtures" \
	-metadata track="3/7" -metadata genre="Electronic" -metadata date=2026 -metadata comment="cbr fixture" \
	-id3v2_version 4 mp3/cbr_44k_stereo_tagged.mp3
ff -f lavfi -i "aevalsrc='0.4*sin(2*PI*440*t)|0.3*sin(2*PI*330*t)':s=44100:d=1" -c:a libmp3lame -q:a 4 \
	-id3v2_version 3 -write_id3v1 1 -metadata title="VBR" mp3/vbr_44k_xing_id3v1.mp3
ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*300*t)+0.2*sin(2*PI*1700*t)':s=22050:d=1" -ac 1 -c:a libmp3lame -b:a 32k \
	-write_xing 0 -id3v2_version 0 mp3/mpeg2_22k_mono_raw.mp3
# Reference decode, without gapless trimming, for the decoder accuracy test.
ff -flags2 +skip_manual -i mp3/mpeg2_22k_mono_raw.mp3 -f s16le -c:a pcm_s16le mp3/mpeg2_22k_mono_raw.ffmpeg.s16le

ff -f lavfi -i testsrc2=s=64x48:r=25:d=1 -f lavfi -i "sine=f=440:d=1:sample_rate=48000" -c:v libx264 -preset veryfast \
	-bf 2 -g 10 -pix_fmt yuv420p -c:a aac -b:a 48k -metadata title="Clip" -metadata artist="RMP Tests" mp4/h264_bframes_aac.mp4
ff -f lavfi -i color=blue:s=16x16:d=1 -frames:v 1 /tmp/rmp_cover.png
ff -f lavfi -i "sine=f=440:d=1:sample_rate=44100" -i /tmp/rmp_cover.png -map 0 -map 1 -c:a aac -b:a 48k -c:v copy \
	-disposition:v attached_pic -metadata title="Song" -metadata artist="Band" -metadata album="Record" \
	-metadata track="2/9" -metadata disc="1/2" -metadata genre="Jazz" -metadata date=2023 -metadata comment="m4a fixture" \
	mp4/aac_tagged_cover.m4a

# --- MPEG audio Layer I/II (needs libtwolame for joint stereo) ---
mkdir -p mp2
ff -f lavfi -i "aevalsrc='0.4*sin(2*PI*440*t)+0.1*sin(2*PI*5000*t)|0.3*sin(2*PI*660*t)+0.05*sin(2*PI*9000*t)':s=48000:d=0.25" \
	-c:a libtwolame -b:a 128k -mode joint_stereo mp2/joint_48k.mp2
# twolame's first frame is joint stereo, the rest plain stereo until the last;
# FFmpeg's demuxer discards such a first frame as junk, so drop it here.
tail -c +385 mp2/joint_48k.mp2 > mp2/joint_48k.tmp && mv mp2/joint_48k.tmp mp2/joint_48k.mp2
ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*300*t)+0.2*sin(2*PI*1700*t)':s=24000:d=0.25" -ac 2 -c:a mp2 -b:a 64k mp2/lsf_24k.mp2
ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*300*t)':s=32000:d=0.25" -ac 1 -c:a mp2 -b:a 48k mp2/lowrate_32k_mono.mp2
# FFmpeg has no Layer I encoder: random valid frames exercise every code path.
python3 ../../tools/gen_layer1_stream.py mp2/random_layer1_joint.mp1 joint 8 7
for f in mp2/*.mp2 mp2/*.mp1; do ff -c:a "${f##*.}float" -i "$f" -f s16le "${f%.*}.ffmpeg.s16le"; done

# --- WAV (PCM layouts, ADPCM) and Y4M: need only FFmpeg's built-in codecs. ---
mkdir -p wav/pcm wav/adpcm y4m
# One 16-bit source; every PCM layout is FFmpeg's encode of it, so the PCM
# tests check both directions (decode -> reference, encode source -> fixture).
ff -f lavfi -i "aevalsrc='0.9*sin(2*PI*440*t)+0.1*sin(2*PI*3000*t)':s=8000:d=0.1" -c:a pcm_s16le wav/pcm/s16le.wav
for codec in u8 s24le s32le s64le f32le f64le alaw mulaw; do
	ff -i wav/pcm/s16le.wav -c:a pcm_$codec wav/pcm/$codec.wav
done
for f in wav/pcm/*.wav; do ff -i "$f" -f s16le "${f%.wav}.ffmpeg.s16le"; done

ff -f lavfi -i "aevalsrc='0.6*sin(2*PI*440*t)+0.2*sin(2*PI*2500*t)*lt(mod(t,0.1),0.02)|0.5*sin(2*PI*660*t)':s=22050:d=0.25" \
	-c:a adpcm_ima_wav wav/adpcm/ima_stereo_22k.wav
ff -f lavfi -i "aevalsrc='0.7*sin(2*PI*300*t)+0.2*sin(2*PI*1900*t)':s=8000:d=0.5" -c:a adpcm_ms -block_size 256 \
	wav/adpcm/ms_mono_8k.wav
ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*500*t)|0.5*sin(2*PI*750*t)':s=11025:d=0.3" -c:a adpcm_ms wav/adpcm/ms_stereo_11k.wav
for f in wav/adpcm/*.wav; do ff -i "$f" -f s16le "${f%.wav}.ffmpeg.s16le"; done

ff -f lavfi -i testsrc2=s=34x18:r=30000/1001 -frames:v 3 -pix_fmt yuv420p y4m/yuv420p_34x18.y4m
ff -f lavfi -i testsrc2=s=16x8:r=25 -frames:v 2 -pix_fmt yuv422p10le -strict -1 y4m/yuv422p10_16x8.y4m
for f in y4m/*.y4m; do ff -i "$f" -f rawvideo -c:v rawvideo "${f%.y4m}.ffmpeg.yuv"; done

# --- Matroska / WebM, FLAC, Ogg, Opus and the processing layer ------------
# Needs FFmpeg with libx264, libvpx, libopus and libvorbis. References
# (`*.packets.csv`, `*.ffmpeg.*`) are derived from the fixtures themselves,
# so after re-encoding a fixture, rerun its reference line too. A few tests
# also assert sample counts, sizes or tags, which follow from these commands.
mkdir -p mkv flac ogg opus process
packets() { ffprobe -v error -show_packets -show_data_hash adler32 -of csv=p=0 \
	-show_entries packet=stream_index,pts,duration,size,flags,data_hash "$1" > "${1%.*}.packets.csv"; }
printf '1\n00:00:00,100 --> 00:00:00,500\nBonjour\n\n2\n00:00:00,600 --> 00:00:01,000\nAu revoir\n' > /tmp/rmp.srt
printf 'WEBVTT\n\n00:00:00.100 --> 00:00:00.500\nHello\n\n00:00:00.600 --> 00:00:01.000\nBye\n' > /tmp/rmp.vtt

ff -i mp4/h264_bframes_aac.mp4 -c copy mkv/h264_aac.mkv
ff -f lavfi -i testsrc2=s=64x48:r=25:d=2 -f lavfi -i "sine=f=330:d=2:sample_rate=44100" -i /tmp/rmp.srt \
	-map 0 -map 1 -map 2 -c:v libx264 -preset veryfast -c:a flac -c:s srt -metadata:s:a:0 language=fra \
	-metadata title="MKV Song" -metadata artist="RMP Tests" -metadata album="Fixtures" mkv/h264_flac_srt.mkv
ff -f lavfi -i testsrc2=s=64x48:r=25:d=1 -f lavfi -i "sine=f=440:d=1" -i /tmp/rmp.vtt -map 0 -map 1 -map 2 \
	-c:v libvpx-vp9 -deadline realtime -c:a libopus -ac 1 -b:a 32k -c:s webvtt -metadata title="WebM clip" mkv/vp9_opus_vtt.webm
# Live WebM: unknown element sizes, no cues or duration.
ff -f lavfi -i testsrc2=s=64x48:r=25:d=1 -f lavfi -i "sine=f=440:d=1" -c:v libvpx-vp9 -deadline realtime \
	-c:a libopus -ac 1 -b:a 32k -metadata title="WebM clip" -f webm -live 1 mkv/live_vp9_opus.webm
# PNG has no native Matroska ID: FFmpeg writes a V_MS/VFW/FOURCC track
# (BITMAPINFOHEADER, FourCC MPNG).
ff -f lavfi -i testsrc2=s=64x48:r=5 -frames:v 3 -c:v png -pix_fmt rgb24 mkv/png_vfw.mkv
ff -i mkv/png_vfw.mkv -f rawvideo -pix_fmt rgb24 mkv/png_vfw.ffmpeg.rgb24
for f in mkv/*.mkv mkv/*.webm; do packets "$f"; done

ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*440*t)|0.4*sin(2*PI*554*t)':s=44100:d=0.5" -c:a flac \
	-metadata title="FLAC Song" -metadata artist="RMP Tests" -metadata album="Fixtures" -metadata track="4/12" \
	-metadata genre="Ambient" -metadata date=2025 flac/s16_stereo_44k.flac
# Nearly identical channels (mid/side), level 8.
ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*300*t)|0.5*sin(2*PI*300*t)+0.01*sin(2*PI*5000*t)':s=48000:d=0.3" \
	-c:a flac -compression_level 8 flac/s16_ms_48k_lvl8.flac
ff -f lavfi -i "anoisesrc=d=0.2:a=0.5:r=22050" -c:a flac flac/noise_22k.flac
# Samples that are multiples of 128 (7 wasted bits), level 0.
ff -f lavfi -i "aevalsrc='floor(0.5*sin(2*PI*200*t)*256)/256':s=8000:d=0.5" -c:a flac -compression_level 0 \
	flac/wasted_mono_8k_lvl0.flac
ff -f lavfi -i "aevalsrc='0.3*sin(2*PI*440*t)|0.3*sin(2*PI*550*t)|0.3*sin(2*PI*660*t)|0.1*sin(2*PI*60*t)|0.2*sin(2*PI*880*t)|0.2*sin(2*PI*990*t)':s=96000:d=0.06" \
	-c:a flac -sample_fmt s32 -bits_per_raw_sample 24 -compression_level 12 flac/s24_51_96k_lvl12.flac
ff -f lavfi -i "aevalsrc='0.6*sin(2*PI*700*t)|-0.6*sin(2*PI*700*t)+0.05*sin(2*PI*90*t)':s=32000:d=0.2" \
	-c:a flac -sample_fmt s32 -bits_per_raw_sample 24 flac/s24_rs_32k.flac
for f in flac/s16*.flac flac/noise_22k.flac flac/wasted*.flac; do ff -i "$f" -f s16le "${f%.flac}.ffmpeg.s16le"; done
for f in flac/s24*.flac; do ff -i "$f" -f s32le "${f%.flac}.ffmpeg.s32le"; done

# Ogg: Opus (tags, a METADATA_BLOCK_PICTURE cover, 5.1), FLAC and Vorbis.
ff -f lavfi -i "sine=f=220:d=4" -f lavfi -i "anoisesrc=d=4:a=0.05" -filter_complex "[0][1]amix=2,volume=2" -ar 48000 /tmp/rmp_voice_mono.wav
ff -f lavfi -i "sine=f=300:d=4" -f lavfi -i "sine=f=450:d=4" -f lavfi -i "anoisesrc=d=4:a=0.03" \
	-filter_complex "[0][2]amix=2[l];[1][2]amix=2[r];[l][r]join=inputs=2:channel_layout=stereo" -ar 48000 /tmp/rmp_voice_st.wav
cover=$(python3 -c "
import struct, base64
img = open('/tmp/rmp_cover.png', 'rb').read(); mime = b'image/png'; d = b'Cover'
print(base64.b64encode(struct.pack('>II', 3, len(mime)) + mime + struct.pack('>I', len(d)) + d
	+ struct.pack('>IIIII', 16, 16, 24, 0, len(img)) + img).decode())")
ff -i /tmp/rmp_voice_mono.wav -t 2 -c:a libopus -b:a 12k -metadata title="Ogg Test" -metadata artist="RMP" ogg/mono.opus
ff -i /tmp/rmp_voice_st.wav -t 3 -c:a libopus -b:a 48k -metadata album=Album -metadata METADATA_BLOCK_PICTURE="$cover" ogg/st_cover.opus
ff -f lavfi -i "sine=f=440:d=1.5" -af "aformat=channel_layouts=5.1" -c:a libopus -b:a 96k ogg/51.opus
ff -i /tmp/rmp_voice_st.wav -t 2 -ar 44100 -c:a flac -metadata title=FlacOgg ogg/flac.oga
ff -i /tmp/rmp_voice_st.wav -t 2 -c:a libvorbis -q:a 2 ogg/vorbis.ogg
for f in ogg/*.opus ogg/*.oga ogg/*.ogg; do packets "$f"; done

# Vorbis decoder references: FFmpeg's native float decoder (first-packet
# priming and Ogg end trimming applied, as RMP does).
mkdir -p vorbis
ff -i /tmp/rmp_voice_mono.wav -t 1 -ar 22050 -c:a libvorbis -q:a -1 vorbis/mono_22k_q-1.ogg
ff -i /tmp/rmp_voice_st.wav -t 0.8 -ar 44100 -c:a libvorbis -q:a 8 vorbis/st_44k_q8.webm
ff -f lavfi -i "aevalsrc='0.3*sin(2*PI*300*t)|0.3*sin(2*PI*500*t)|0.3*sin(2*PI*700*t)|0.2*sin(2*PI*90*t)|0.3*sin(2*PI*1100*t)|0.3*sin(2*PI*1300*t):s=22050:d=0.5:c=5.1'" \
	-c:a libvorbis -q:a 3 vorbis/51_22k.ogg
for f in vorbis/*.ogg vorbis/*.webm; do ff -c:a vorbis -i "$f" -f s16le "${f%.*}.ffmpeg.s16le"; done

# VP9 decoder references: per-frame adler32 (framecrc) of FFmpeg's decode.
mkdir -p vp9
ff -f lavfi -i testsrc2=s=176x144:r=25:d=1 -c:v libvpx-vp9 -b:v 150k -g 25 -auto-alt-ref 1 -lag-in-frames 10 vp9/altref_176x144.webm
ff -f lavfi -i "mandelbrot=s=99x61:r=25" -t 0.6 -c:v libvpx-vp9 -crf 40 -b:v 0 vp9/odd_444_99x61.webm
ff -f lavfi -i testsrc2=s=64x48:r=25:d=0.4 -c:v libvpx-vp9 -lossless 1 vp9/lossless_64x48.webm
ff -f lavfi -i testsrc2=s=512x128:r=25:d=0.4 -c:v libvpx-vp9 -b:v 200k -tile-columns 1 -tile-rows 2 vp9/tiles_512x128.webm
ff -f lavfi -i testsrc2=s=96x64:r=25:d=0.6 -pix_fmt yuv422p -c:v libvpx-vp9 -b:v 100k vp9/p1_422_96x64.webm
ff -f lavfi -i "testsrc2=s=160x96:r=30:d=0.8,noise=alls=12:allf=t" -c:v libvpx-vp9 -deadline realtime -cpu-used 8 \
	-aq-mode 3 -error-resilient 1 -b:v 150k vp9/rt_aq_errres_160x96.webm
ff -f lavfi -i "mandelbrot=s=128x72:r=30" -t 0.6 -pix_fmt yuv420p -c:v libvpx-vp9 -frame-parallel 1 -b:v 120k vp9/frame_parallel_128x72.webm

# VP9 profiles 2/3 and scaled references (docs/VP9_HIGH_BITDEPTH_SCALING.md).
# The libvpx behind FFmpeg must be built with high bit depth.
ff -f lavfi -i testsrc2=s=176x144:r=25:d=1 -pix_fmt yuv420p10le -c:v libvpx-vp9 -b:v 200k -g 25 -auto-alt-ref 1 -lag-in-frames 10 vp9/p2_420_10bit_176x144.webm
ff -f lavfi -i "mandelbrot=s=99x61:r=25" -t 0.6 -pix_fmt yuv420p12le -c:v libvpx-vp9 -crf 30 -b:v 0 vp9/p2_420_12bit_99x61.webm
ff -f lavfi -i testsrc2=s=96x64:r=25:d=0.6 -pix_fmt yuv444p10le -c:v libvpx-vp9 -b:v 150k vp9/p3_444_10bit_96x64.webm
ff -f lavfi -i "testsrc2=s=96x64:r=25:d=0.6,noise=alls=10:allf=t" -pix_fmt yuv422p12le -c:v libvpx-vp9 -b:v 300k vp9/p3_422_12bit_96x64.webm
ff -f lavfi -i testsrc2=s=64x48:r=25:d=0.4 -pix_fmt yuv420p10le -c:v libvpx-vp9 -lossless 1 vp9/lossless_10bit_64x48.webm
ff -f lavfi -i testsrc2=s=512x128:r=25:d=0.4 -pix_fmt yuv420p10le -c:v libvpx-vp9 -b:v 300k -tile-columns 1 -tile-rows 1 vp9/tiles_10bit_512x128.webm
# Size changes without key frames: libvpx's encoder API driven directly
# ($LIBVPX: a libvpx.so; PyAV's bundled one is 8-bit only, so the 10-bit
# stream needs a high-bit-depth build such as Debian/Ubuntu's libvpx).
raw() { ff -f lavfi -i "testsrc2=s=$1:r=25:d=1$3" -pix_fmt "$2" -f rawvideo "/tmp/rmp_rz_$1_$2.yuv"; }
for s in 176x144 132x108 88x72 131x77; do raw $s yuv420p; done
for s in 128x96 96x72 64x48 100x75; do raw $s yuv444p ",noise=alls=6:allf=t"; done
for s in 160x96 120x72 80x48 104x60; do raw $s yuv420p10le ",noise=alls=5:allf=t"; done
rz() { out=$1 fmt=$2 pix=$3; shift 3; args=(); for seg in "$@"; do args+=("$seg:/tmp/rmp_rz_${seg%%:*}_$pix.yuv"); done
	python3 -I ../../tools/vp9_resize_enc.py "$LIBVPX" /tmp/rmp_rz.ivf "$fmt" "${args[@]}" && ff -i /tmp/rmp_rz.ivf -c copy "vp9/$out.webm"; }
rz resize_420_176x144 8 yuv420p 176x144:6 132x108:5 88x72:5 176x144:5 131x77:5
rz resize_444_128x96 8:444 yuv444p 128x96:5 96x72:4 64x48:4 100x75:4
rz resize_10bit_160x96 10 yuv420p10le 160x96:5 120x72:4 80x48:4 160x96:4 104x60:4
# -autoscale 0 keeps each frame at its own size.
for f in vp9/*.webm; do ff -c:v vp9 -i "$f" -autoscale 0 -f framecrc "${f%.webm}.framecrc"; done

# Opus decoder references: libopus through FFmpeg, pre-skip kept.
ff -i /tmp/rmp_voice_mono.wav -t 1 -ar 8000 -c:a libopus -b:a 8k -application voip opus/silk_nb_mono.webm
ff -i /tmp/rmp_voice_st.wav -t 1 -ar 16000 -c:a libopus -b:a 24k -application voip -frame_duration 40 opus/silk_wb_st_40ms.webm
ff -i /tmp/rmp_voice_st.wav -t 1 -c:a libopus -b:a 20k -application voip opus/hybrid_st.webm
ff -f lavfi -i "sine=f=440:d=0.5" -af "aformat=channel_layouts=5.1" -c:a libopus -b:a 128k opus/celt_51.webm
ff -f lavfi -i "sine=f=220:d=0.6" -f lavfi -i "anoisesrc=d=0.6:a=0.3:c=pink" \
	-filter_complex "[0][1]concat=n=2:v=0:a=1,aformat=channel_layouts=mono,asplit[a][b];[b]areverse[r];[a][r]concat=n=2:v=0:a=1" \
	-c:a libopus -b:a 20k -frame_duration 10 opus/mode_switch.webm
for f in opus/*.webm; do ff -flags2 +skip_manual -c:a libopus -i "$f" -f s16le "${f%.webm}.ffmpeg.s16le"; done

# Opus packet-loss references (tests/codecs/opus_plc_test.rs): libopus 1.4
# itself, through tools/opus_plc_ref.c, since FFmpeg cannot drop packets.
# Needs a built libopus 1.4 checkout in $LIBOPUS (./configure && make).
ff -f lavfi -i "aevalsrc='0.25*(sin(2*PI*(140+20*sin(2*PI*0.7*t))*t)+0.5*sin(2*PI*2*(140+20*sin(2*PI*0.7*t))*t)+0.3*sin(2*PI*3*(140+20*sin(2*PI*0.7*t))*t))*gt(sin(2*PI*0.9*t),-0.2)+0.004*(random(0)-0.5)':s=48000:d=2" /tmp/rmp_speechlike.wav
ff -i /tmp/rmp_speechlike.wav -filter_complex "[0]asplit[a][b];[b]volume=0.8,adelay=3[c];[a][c]join=inputs=2:channel_layout=stereo" /tmp/rmp_speechlike_st.wav
ff -i /tmp/rmp_speechlike.wav -ar 16000 -c:a libopus -b:a 28k -application voip -fec 1 -packet_loss 30 opus/plc_silk_fec.webm
ff -i /tmp/rmp_speechlike_st.wav -c:a libopus -b:a 32k -application voip -fec 1 -packet_loss 20 opus/plc_hybrid_fec_st.webm
ff -i /tmp/rmp_speechlike.wav -c:a libopus -b:a 64k -application audio opus/plc_celt.webm
cc -O2 -I "$LIBOPUS/include" ../../tools/opus_plc_ref.c "$LIBOPUS/.libs/libopus.a" -lm -o /tmp/opus_plc_ref
# The dropped packets: the same rule as `lost` in opus_plc_test.rs.
loss_pattern() {
	python3 -c "
import struct, sys
d = open(sys.argv[1], 'rb').read(); at = 8 + d[4]; n = 0
while at < len(d):
    at += 4 + struct.unpack('<I', d[at:at + 4])[0]; n += 1
lost = lambda i: i < n - 1 and (i in (5, 9, 10) or 15 <= i < 23 or 30 <= i < 33 or i == n * 3 // 4)
print(''.join('x' if lost(i) else '.' for i in range(n)))" "$1"
}
for spec in silk_wb_st_40ms:plc hybrid_st:plc celt_51:plc mode_switch:plc plc_celt:plc \
	plc_silk_fec:plc plc_silk_fec:fec plc_hybrid_fec_st:plc plc_hybrid_fec_st:fec; do
	f=${spec%%:*} mode=${spec##*:}
	python3 ../../tools/opus_packets.py "opus/$f.webm" "/tmp/$f.opkt"
	/tmp/opus_plc_ref "/tmp/$f.opkt" "$(loss_pattern "/tmp/$f.opkt")" "$mode" "opus/$f.loss_$mode.s16le"
done

# Processing layer: libswscale / libswresample references.
ff -f lavfi -i testsrc2=s=96x64:r=25 -frames:v 1 -pix_fmt yuv420p process/testsrc_96x64.y4m
ff -i process/testsrc_96x64.y4m -vf scale=100:75 -f rawvideo -pix_fmt yuv420p process/testsrc_100x75.yuv
ff -i process/testsrc_96x64.y4m -vf scale=48:32 -f rawvideo -pix_fmt yuv420p process/testsrc_48x32.yuv
ff -i process/testsrc_96x64.y4m -f rawvideo -pix_fmt rgb24 process/testsrc_96x64.rgb24
ff -i process/testsrc_96x64.y4m -sws_flags bicubic+accurate_rnd+full_chroma_int -f rawvideo -pix_fmt rgb24 \
	process/testsrc_96x64.accurate.rgb24
ff -f rawvideo -pix_fmt rgb24 -s 96x64 -i process/testsrc_96x64.rgb24 -f rawvideo -pix_fmt yuv420p process/from_rgb_96x64.yuv
ff -f rawvideo -pix_fmt rgb24 -s 96x64 -i process/testsrc_96x64.rgb24 -sws_flags bicubic+accurate_rnd+full_chroma_int \
	-f rawvideo -pix_fmt yuv420p process/from_rgb_96x64.accurate.yuv
ff -f lavfi -i "aevalsrc='0.5*sin(2*PI*1000*t)|0.4*sin(2*PI*3000*t)':s=44100:d=0.25" -c:a pcm_s16le process/tone_44k_stereo.wav
ff -i process/tone_44k_stereo.wav -ar 48000 -f f32le process/tone_48k_stereo.ffmpeg.f32le
ff -i process/tone_44k_stereo.wav -ar 8000 -ac 1 -f f32le process/tone_8k_mono.ffmpeg.f32le

# Filters: libavfilter references (crop, pad, yadif, fps, overlay), from
# interlaced sources: two 50 fps pictures woven into each 25 fps frame.
mkdir -p process/filters
cd process/filters
ff -f lavfi -i testsrc2=s=48x64:r=50 -vf tinterlace=mode=interleave_top -frames:v 5 -pix_fmt yuv420p woven_48x64.y4m
ff -f lavfi -i testsrc2=s=34x36:r=50 -vf tinterlace=mode=interleave_top,format=yuv422p10le -frames:v 4 -strict -1 \
	woven_422p10_34x36.y4m
ff -f lavfi -i "color=c=red@0.6:s=12x8:r=25,format=yuva444p,geq=lum='lum(X,Y)':cb='cb(X,Y)':cr='cr(X,Y)':a='if(lt(X,6),255,128)'" \
	-frames:v 2 -strict -1 logo_12x8.y4m
ref() { ff -i "$1" -vf "$2" -f rawvideo "$3"; }
ref woven_48x64.y4m yadif woven_48x64.yadif.yuv
ref woven_48x64.y4m yadif=1 woven_48x64.yadif_field.yuv
ref woven_48x64.y4m yadif=send_frame_nospatial:bff woven_48x64.yadif_nospatial_bff.yuv
ref woven_48x64.y4m "crop=iw-10:ih-6:3:3,pad=64:80:5:5:0x3366cc" woven_48x64.crop_pad.yuv
ref woven_48x64.y4m fps=10 woven_48x64.fps10.yuv
ref woven_48x64.y4m "yadif,crop=iw/2:ih/2,fps=fps=60" woven_48x64.chain.yuv
ref woven_422p10_34x36.y4m yadif=1:bff woven_422p10_34x36.yadif_field_bff.yuv
ref woven_422p10_34x36.y4m pad=48:40:-1:-1:white woven_422p10_34x36.pad.yuv
ff -i woven_48x64.y4m -i logo_12x8.y4m -filter_complex "overlay=W-w-4:H-h-3" -f rawvideo woven_48x64.overlay.yuv
cd ../..

# ---------------------------------------------------------------------------
# Codec fixtures that need encoders outside a stock FFmpeg build. They are
# checked in; the commands are kept here for reference.
#
# AC-3 / E-AC-3 (ac3/): FFmpeg's ac3/eac3 encoders; references are
#   `ffmpeg -i X -f s16le` of FFmpeg's float decoder.
# HE-AAC (aac/): fdk-aac's `aac-enc` (-t 5 for SBR, -t 29 for SBR + PS);
#   references are FFmpeg's decoder output.
# AV1 (av1/): libaom; references are `-f framecrc` of libdav1d's output.
#
# HEVC (hevc/): x265 (through FFmpeg) and Kvazaar. FFmpeg mis-decodes tiles
# combined with WPP, so kvazaar_tiles_wpp.framecrc is the encoder's own
# reconstruction (--debug).
# ff -f lavfi -i testsrc2=size=160x96:rate=25 -vf fade=in:0:6 -frames:v 14 -c:v libx265 -pix_fmt yuv420p \
# 	-x265-params "keyint=8:min-keyint=8:open-gop=1:bframes=3:b-pyramid=1:amp=1:rect=1:weightp=1:weightb=1:rd=6:ref=3" \
# 	hevc/x265_main.mp4
# ff -f lavfi -i testsrc2=size=192x192:rate=25 -frames:v 6 -c:v libx265 -pix_fmt yuv420p10le \
# 	-x265-params "keyint=30:bframes=2:slices=2" hevc/x265_main10.mkv
# ff -f lavfi -i testsrc2=size=128x96:rate=25 -frames:v 6 -c:v libx265 -pix_fmt yuv420p \
# 	-x265-params "keyint=30:bframes=1:tskip=1:scaling-list=default:cu-lossless=1:rd=6:ctu=32:qg-size=16:cbqpoffs=2:crqpoffs=-2" \
# 	hevc/x265_tools.mp4
# for n in x265_main x265_tools; do ff -i hevc/$n.mp4 -f framecrc hevc/$n.framecrc; done
# ff -i hevc/x265_main10.mkv -f framecrc hevc/x265_main10.framecrc
# ff -f lavfi -i testsrc2=size=192x128:rate=25 -frames:v 6 -pix_fmt yuv420p /tmp/kv.yuv
# kvazaar -i /tmp/kv.yuv --input-res 192x128 -o /tmp/kv.hevc --tiles 2x2 --wpp --threads 0 --owf 0 --gop 0 -p 0 \
# 	--debug /tmp/kv_rec.yuv
# ff -fflags +genpts -r 25 -i /tmp/kv.hevc -c copy hevc/kvazaar_tiles_wpp.mp4
# ff -f rawvideo -s 192x128 -pix_fmt yuv420p -r 25 -i /tmp/kv_rec.yuv -f framecrc hevc/kvazaar_tiles_wpp.framecrc
# Multi-row WPP (threading tests): 4 rows of 64x64 CTBs, and 13 rows of
# 16x16 CTBs with three slices per picture.
# ff -f lavfi -i testsrc2=size=416x240:rate=25 -vf noise=alls=8:allf=t -frames:v 12 -c:v libx265 \
# 	-pix_fmt yuv420p -x265-params "log-level=error:keyint=12:bframes=3:wpp=1:ref=3" hevc/x265_wpp.mp4
# ff -f lavfi -i testsrc2=size=352x208:rate=25 -vf noise=alls=8:allf=t -frames:v 10 -c:v libx265 \
# 	-pix_fmt yuv420p10le -x265-params "log-level=error:keyint=10:bframes=2:wpp=1:ctu=16:slices=3:weightb=1" \
# 	hevc/x265_wpp_ctu16_slices.mkv
# for n in x265_wpp.mp4 x265_wpp_ctu16_slices.mkv; do ff -threads 1 -i hevc/$n -f framecrc hevc/${n%.*}.framecrc; done
# Range extensions (docs/HEVC_RANGE_EXTENSIONS.md). FFmpeg 6.1 references, except
# x265_422_ctu16 and x265_444_odd: x265's own reconstruction (8-bit recon only).
# ff -f lavfi -i testsrc2=size=160x96:rate=25 -vf noise=alls=8:allf=t,format=gray12le -frames:v 8 -c:v libx265 \
# 	-x265-params "log-level=error:keyint=8:bframes=3:wpp=1:ref=2" hevc/x265_400_12.mp4
# ff -f lavfi -i testsrc2=size=192x128:rate=25 -vf noise=alls=8:allf=t,fade=in:0:5,format=yuv422p10le -frames:v 8 \
# 	-c:v libx265 -x265-params "log-level=error:keyint=8:bframes=3:b-pyramid=1:tskip=1:scaling-list=default:weightb=1:slices=2:amp=1:rd=6" \
# 	hevc/x265_422_10.mkv
# ff -f lavfi -i testsrc2=size=128x96:rate=25 -vf noise=alls=8:allf=t,fade=in:0:5,format=yuv444p12le -frames:v 8 \
# 	-c:v libx265 -x265-params "log-level=error:keyint=8:bframes=2:min-cu-size=8:tskip=1:constrained-intra=1:amp=1:weightp=1:rd=6:tu-intra-depth=3" \
# 	hevc/x265_444_12.mp4
# for n in x265_400_12.mp4 x265_422_10.mkv x265_444_12.mp4; do ff -threads 1 -i hevc/$n -f framecrc hevc/${n%.*}.framecrc; done
# ff -f lavfi -i "testsrc2=size=176x144:rate=25,noise=alls=20:allf=t" -frames:v 10 -pix_fmt yuv422p -f rawvideo /tmp/s422.yuv
# x265 --input /tmp/s422.yuv --input-res 176x144 --input-csp i422 --fps 25 --frames 10 --ctu 16 --bframes 3 \
# 	--cu-lossless --rd 6 --recon /tmp/r422.yuv -o /tmp/x422.hevc
# ff -r 25 -i /tmp/x422.hevc -c copy hevc/x265_422_ctu16.mp4
# ff -f rawvideo -s 176x144 -pix_fmt yuv422p -r 25 -i /tmp/r422.yuv -f framecrc hevc/x265_422_ctu16.framecrc
# ff -f lavfi -i "testsrc2=size=131x71:rate=25,noise=alls=12:allf=t" -frames:v 8 -pix_fmt yuv444p -f rawvideo /tmp/s444.yuv
# x265 --input /tmp/s444.yuv --input-res 131x71 --input-csp i444 --fps 25 --frames 8 --bframes 2 --cu-lossless \
# 	--rd 6 --wpp --recon /tmp/r444.yuv -o /tmp/x444.hevc
# ff -r 25 -i /tmp/x444.hevc -c copy hevc/x265_444_odd.mp4
# ff -f rawvideo -s 131x71 -pix_fmt yuv444p -r 25 -i /tmp/r444.yuv -f framecrc hevc/x265_444_odd.framecrc
# Synthetic RExt tool streams (all: frames=8 density=0.25 ctb=64 max_tb=32 bytes=700):
#   rext_444 101 chroma=3 depth=8 scaling=1
#   rext_444_lossless 102 chroma=3 depth=10 bypass=1 ts_rotation=0 implicit_rdpcm=0 cu_qp_delta=1
#   rext_422_12 103 chroma=2 depth=12 sao_scale_luma=2 sao_scale_chroma=1 intra_smoothing_disabled=1 log2_max_ts=5
#   rext_420_10 104 chroma=1 depth=10 cu_qp_delta=1 sign_hiding=0
#   rext_400_8 105 chroma=0 depth=8 bypass=1 ts_rotation=0 implicit_rdpcm=0
# python3 tools/hevc_rext_streams.py /tmp/NAME.hevc SEED frames=8 density=0.25 ctb=64 max_tb=32 bytes=700 ARGS...
# ff -r 25 -i /tmp/NAME.hevc -c copy hevc/NAME.mp4; ff -threads 1 -i /tmp/NAME.hevc -f framecrc hevc/NAME.framecrc

# --- MPEG-TS, HLS and DASH -------------------------------------------------
# Needs FFmpeg with libx264 and libx265. References are ffprobe dumps with
# decode times (`*.packets.csv`: stream, pts, dts, duration, size, flags,
# hash). The tests compare them field for field.
cd "$(dirname "$0")/../tests/fixtures"
mkdir -p mpegts hls/ts hls/fmp4 hls/aes hls/master hls/single dash/template dash/list dash/base
ts_packets() { ffprobe -v error -allowed_extensions ALL -show_packets -show_data_hash adler32 -of csv=p=0 \
	-show_entries packet=stream_index,pts,dts,duration,size,flags,data_hash "$1" | cut -d, -f1-7 > "$2"; }
V="-f lavfi -i testsrc2=s=96x64:r=25"
A48="-f lavfi -i sine=f=440:sample_rate=48000"
A44="-f lavfi -i sine=f=660:sample_rate=44100"
ff $V $A48 $A44 -t 1.2 -map 0 -map 1 -map 2 -c:v libx264 -preset veryfast -g 10 -bf 2 -c:a aac -b:a 32k \
	-metadata service_name=RMPTest -metadata:s:a:0 language=eng -metadata:s:a:1 language=fra mpegts/h264_aac_2audio.ts
ff $V $A48 -t 1 -c:v libx265 -x265-params log-level=none:keyint=10 -c:a ac3 -b:a 96k mpegts/hevc_ac3.ts
ff $V $A44 -t 1 -c:v mpeg2video -g 6 -bf 2 -c:a mp2 mpegts/mpeg2_mp2.ts
ff $V $A44 -t 1 -c:v libx264 -preset veryfast -g 10 -c:a libmp3lame -b:a 64k -mpegts_m2ts_mode 1 mpegts/h264_mp3.m2ts
ff $V $A48 -t 1.2 -c:v libx264 -preset veryfast -g 10 -c:a aac -b:a 32k -output_ts_offset 95441.5 mpegts/wrap.ts
# Opus in TS (registration 'Opus', 5.1 Vorbis layout: channel_config_code 6).
ff -f lavfi -i "sine=f=440:sample_rate=48000" -af "pan=5.1|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0|c5=c0" -t 0.6 \
	-c:a libopus -b:a 96k mpegts/opus_51.ts
for f in mpegts/*.ts mpegts/*.m2ts; do ts_packets "$f" "${f%.*}.packets.csv"; done

HLS="-c:v libx264 -preset veryfast -g 10 -c:a aac -b:a 32k -f hls -hls_time 0.4 -hls_playlist_type vod"
ff $V $A48 -t 1.2 $HLS -hls_segment_filename 'hls/ts/s%d.ts' hls/ts/index.m3u8
ff $V $A48 -t 1.2 $HLS -hls_segment_type fmp4 -hls_segment_filename 'hls/fmp4/s%d.m4s' hls/fmp4/index.m3u8
ff $V $A48 -t 1.2 $HLS -hls_flags single_file hls/single/index.m3u8
printf '0123456789abcdef' > hls/aes/key.bin
printf 'key.bin\nhls/aes/key.bin\n00000000000000000000000000000007\n' > /tmp/rmp_keyinfo
ff $V $A48 -t 1.2 $HLS -hls_key_info_file /tmp/rmp_keyinfo -hls_segment_filename 'hls/aes/s%d.ts' hls/aes/index.m3u8
ff $V $A48 -t 1.2 -map 0:v -map 0:v -map 1:a -c:v libx264 -preset veryfast -g 10 -s:v:1 48x32 -b:v:0 200k \
	-b:v:1 50k -c:a aac -b:a 32k -f hls -hls_time 0.4 -hls_playlist_type vod -master_pl_name master.m3u8 \
	-var_stream_map "v:0,agroup:aud v:1,agroup:aud a:0,agroup:aud,default:yes,language:eng" \
	-hls_segment_filename 'hls/master/%v_%d.ts' hls/master/%v.m3u8
for d in ts fmp4 aes; do ts_packets hls/$d/index.m3u8 hls/$d/index.packets.csv; done

DASH="-c:v libx264 -preset veryfast -g 10 -c:a aac -b:a 32k -f dash -seg_duration 0.4"
(cd dash/template && ff $V $A48 -t 1.2 $DASH -use_template 1 -use_timeline 1 manifest.mpd)
(cd dash/list && ff $V $A48 -t 1.2 $DASH -single_file 1 manifest.mpd)
(cd dash/template && ts_packets manifest.mpd manifest.packets.csv)
# SegmentBase: one fragmented MP4 per representation with a global sidx,
# described by a hand-written MPD (FFmpeg doesn't write SegmentBase).
ff $V -t 1.2 -c:v libx264 -preset veryfast -g 10 -movflags +dash+global_sidx dash/base/v.mp4
python3 - dash/base <<'PY'
import struct, sys
d = sys.argv[1]
data = open(f"{d}/v.mp4", "rb").read()
at = 0
while at < len(data):
    size, kind = struct.unpack(">I4s", data[at:at + 8])
    if kind == b"sidx":
        break
    at += size
mpd = f'''<?xml version="1.0"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT1.2S">
 <Period><AdaptationSet mimeType="video/mp4"><Representation id="v" bandwidth="100000" width="96" height="64">
  <BaseURL>v.mp4</BaseURL><SegmentBase indexRange="{at}-{at + size - 1}"><Initialization range="0-{at - 1}"/></SegmentBase>
 </Representation></AdaptationSet></Period>
</MPD>
'''
open(f"{d}/manifest.mpd", "w").write(mpd)
PY
ts_packets dash/base/v.mp4 dash/base/v.packets.csv

# --- MPEG-2 / MPEG-1 video, program streams, bitmap subtitles, images ---
# References come from FFmpeg's C decoding path (its x86 SIMD IDCT differs
# in the last bit from the C one RMP matches).
mkdir -p mpeg2 mpegps subtitles image
ff -f lavfi -i testsrc2=s=176x144:r=25:d=0.6 -c:v mpeg2video -b:v 600k -g 6 -bf 2 mpeg2/progressive_bframes.mkv
ff -f lavfi -i testsrc2=s=176x144:r=50:d=1 -vf tinterlace=4 -pix_fmt yuv422p -c:v mpeg2video -b:v 700k -qmax 28 \
	-g 6 -bf 2 -flags +ilme+ildct -top 1 -non_linear_quant 1 -intra_vlc 1 -dc 10 -alternate_scan 1 -frames:v 12 \
	mpeg2/interlaced_422.mkv
ff -f lavfi -i testsrc2=s=176x144:r=25:d=0.6 -c:v mpeg1video -b:v 500k -g 6 -bf 2 mpeg2/mpeg1_bframes.mkv
# Field pictures and dual prime: the MSSG reference encoder (mpeg2encode),
# 720x576 interlaced testsrc2, fieldpic=1 with M=3 (fields_bframes) or
# M=1 + dual prime (fields_dualprime), fieldpic=0 + dual prime
# (frame_dualprime); then cut with `ffmpeg -fflags +genpts -r 25 -i X.m2v
# -c copy -frames:v 4|3 X.mkv`. Not regenerated here.
# mpegts/mpeg2_mp2.ts is made in the MPEG-TS section above.
for f in mpeg2/*.mkv mpegts/mpeg2_mp2.ts; do ff -cpuflags 0 -idct simple -i "$f" -map 0:v -f framecrc "${f%.*}.framecrc"; done

ff -f lavfi -i testsrc2=s=176x144:r=25:d=0.8 -f lavfi -i "sine=f=440:d=0.8:sample_rate=48000" -c:v mpeg2video \
	-b:v 600k -g 6 -bf 2 -c:a ac3 -b:a 128k -ac 2 -f dvd mpegps/dvd_ac3.vob
ff -f lavfi -i testsrc2=s=176x144:r=25:d=0.6 -f lavfi -i "sine=f=440:d=0.6:sample_rate=48000" -c:v mpeg2video \
	-b:v 600k -g 6 -bf 2 -c:a pcm_dvd -ac 2 -f dvd mpegps/dvd_lpcm.vob
ff -f lavfi -i testsrc2=s=176x144:r=25:d=0.6 -f lavfi -i "sine=f=440:d=0.6:sample_rate=44100" -c:v mpeg1video \
	-b:v 500k -g 6 -bf 2 -c:a mp2 -b:a 128k -f mpeg mpegps/mpeg1_system.mpg
ff -f lavfi -i testsrc2=s=176x144:r=25:d=0.6 -c:v mpeg2video -b:v 600k -g 6 -bf 2 -f mpeg2video mpegps/raw.m2v
for f in mpegps/*.vob mpegps/*.mpg mpegps/*.m2v; do
	ff -cpuflags 0 -idct simple -i "$f" -map 0:v -f framecrc "${f%.*}.framecrc"
	ffprobe -v error -show_entries packet=stream_index,pts,flags,size -of csv=p=0 "$f" > "${f%.*}.packets.csv"
done
ff -i mpegps/dvd_lpcm.vob -map 0:a -f s16le mpegps/dvd_lpcm.ffmpeg.s16le

python3 ../../tools/gen_pgs_sup.py subtitles/pgs_720x576.sup 720 576
ff -i subtitles/pgs_720x576.sup -map 0 -c copy -f matroska subtitles/pgs.mks
ff -i subtitles/pgs_720x576.sup -c:s dvbsub -f mpegts mpegts/dvb_subtitles.ts
python3 ../../tools/gen_vobsub.py subtitles/vobsub
ff -i subtitles/vobsub.idx -map 0 -c copy -f vob subtitles/vobsub.vob
ff -i subtitles/vobsub.idx -map 0 -c copy -f matroska subtitles/vobsub.mks
mkvmerge -q -o subtitles/vobsub_zlib.mks subtitles/vobsub.idx # zlib content compression
# subtitles/overlay_reference.txt: adler32 of FFmpeg's rgb24 render of each
# stream (see the file's header) at frames 5 and 40 (.sup) 5 (DVB),
# 40 and 88 (vobsub.idx track 0) and 101 (track 1, [0:s:1]) on 720x480.

# Images: 60x36 testsrc2 saved by Pillow (JPEG variants, PNG palettes) and
# ImageMagick (restart intervals, 16-bit Adam7); image/reference.txt holds
# the checksums of FFmpeg's planes (JPEG) and Pillow's/FFmpeg's RGBA (PNG).

# HDR static metadata (docs/HDR_METADATA.md). Bitstream SEI / metadata OBUs:
mkdir -p hdr
MD='G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50)'
ff -f lavfi -i testsrc2=s=64x64:r=25 -frames:v 6 -pix_fmt yuv420p10le -c:v libx265 -tag:v hvc1 \
	-x265-params "keyint=3:min-keyint=3:bframes=0:hdr10=1:master-display=$MD:max-cll=1000,400:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:log-level=error" \
	hdr/hevc_hdr10.mp4
ff -f lavfi -i testsrc2=s=64x64:r=25 -frames:v 6 -pix_fmt yuv420p10le -c:v libx264 \
	-x264-params "keyint=3:min-keyint=3:bframes=0:mastering-display=$MD:cll=1000,400" hdr/h264_hdr10.mp4
ff -f lavfi -i testsrc2=s=64x64:r=25 -frames:v 6 -pix_fmt yuv420p10le -c:v libsvtav1 \
	-svtav1-params "keyint=3:mastering-display=G(0.265,0.690)B(0.150,0.060)R(0.680,0.320)WP(0.3127,0.3290)L(1000,0.005):content-light=1000,400:color-primaries=9:transfer-characteristics=16:matrix-coefficients=9" \
	hdr/av1_hdr10.mp4
ff -f lavfi -i testsrc2=s=64x64:r=25 -frames:v 4 -pix_fmt yuv420p10le -c:v libx265 -tag:v hvc1 \
	-x265-params "keyint=2:min-keyint=2:bframes=0:max-cll=1000,400:log-level=error" hdr/hevc_cll_only.mp4
# Container metadata written by FFmpeg: a VP9 stream (no metadata of its
# own) tagged with the P3 display and 1000/400 light level by RMP's Matroska
# muxer (`Parameters::hdr`), then remuxed by FFmpeg, whose muxers write
# `mdcv`/`clli` and `MasteringMetadata` from the stream side data it read.
ff -f lavfi -i testsrc2=s=64x64:r=25 -frames:v 4 -pix_fmt yuv420p10le -c:v libvpx-vp9 -profile:v 2 /tmp/vp9_plain.webm
# RMP step: remux /tmp/vp9_plain.webm to /tmp/vp9_tagged.mkv with the video
# stream's `parameters.hdr` set (see `muxers_write_what_demuxers_read`).
if [ -f /tmp/vp9_tagged.mkv ]; then
	ff -i /tmp/vp9_tagged.mkv -c copy hdr/vp9_ffmpeg_mdcv.mp4
	ff -i hdr/vp9_ffmpeg_mdcv.mp4 -c copy hdr/vp9_ffmpeg_mastering.mkv
fi

# --- AVI, FLV and MPEG-4 Part 2 ---------------------------------------------
# Needs FFmpeg with libxvid, libx264, libx265 and libmp3lame. References come
# from FFmpeg's C path with one thread: its frame threads can decode
# interlaced direct-mode B macroblocks differently (a stale field MV table).
mkdir -p avi flv mpeg4
S="-f lavfi -i testsrc2=s=176x144:r=25:d=0.8"
ff $S -f lavfi -i sine=f=440:d=0.8:sample_rate=44100 -c:v libxvid -bf 2 -g 12 -c:a libmp3lame -b:a 64k \
	avi/xvid_packed_mp3.avi
ff $S -f lavfi -i sine=f=440:d=0.8:sample_rate=22050 -c:v mpeg4 -q:v 5 -flags +qpel+mv4 -bf 2 -g 12 \
	-c:a pcm_s16le avi/mpeg4_qpel_pcm.avi
ff $S -f lavfi -i sine=f=440:d=0.8:sample_rate=44100 -c:v libx264 -bf 2 -g 12 -pix_fmt yuv420p -c:a aac -b:a 64k \
	-flvflags add_keyframe_index flv/h264_aac.flv
ff $S -f lavfi -i sine=f=440:d=0.8:sample_rate=44100 -c:v libx265 -pix_fmt yuv420p \
	-x265-params log-level=error:keyint=12 -c:a libmp3lame -b:a 64k flv/hevc_mp3.flv
ff $S -f lavfi -i sine=f=440:d=0.8:sample_rate=44100 -c:v flv1 -q:v 8 -g 12 -c:a pcm_u8 -ar 11025 flv/flv1_pcm.flv
ff -f lavfi -i testsrc2=s=176x144:r=50:d=0.4 -vf tinterlace=4 -c:v mpeg4 -flags +ildct+ilme -bf 2 -g 6 \
	mpeg4/interlaced.mkv
ff $S -vf "rotate=t*0.3:c=black,scale=176:144" -c:v libxvid -gmc 1 -bf 0 -g 50 mpeg4/xvid_gmc.avi
for f in avi/*.avi mpeg4/* flv/h264_aac.flv flv/hevc_mp3.flv; do
	case "$f" in *.framecrc) continue ;; esac
	ff -cpuflags 0 -threads 1 -i "$f" -map 0:v -f framecrc "${f%.*}.framecrc"
done
for f in avi/*.avi flv/*.flv; do
	ffprobe -v error -show_entries packet=stream_index,pts_time,flags,size -of csv=p=0 "$f" > "${f%.*}.packets.csv"
done

# --- DTS core ----------------------------------------------------------------
# FFmpeg's encoder plus random-but-valid streams from tools/gen_dts_stream.py
# (needs the FFmpeg source tree for its Huffman tables). References are the
# bit-exact fixed-point decode, as interleaved s32 framecrc.
mkdir -p dts
FFMPEG_SRC=${FFMPEG_SRC:?set FFMPEG_SRC to an FFmpeg 6.1 source tree} FRAMES=4 \
	python3 ../../tools/gen_dts_stream.py 10 dts/random_joint_lfe.dts
FFMPEG_SRC=$FFMPEG_SRC FRAMES=4 python3 ../../tools/gen_dts_stream.py 16 dts/random_crc_le14.dts le14
ff -f lavfi -i "anoisesrc=d=0.3:a=0.3:r=48000" \
	-af "pan=5.1|c0=c0|c1=0.5*c0|c2=0.8*c0|c3=0.3*c0|c4=0.6*c0|c5=0.2*c0" -c:a dca -strict -2 -f dts dts/ffmpeg_5.1.dts
for f in dts/*.dts; do
	ff -flags +bitexact -core_only 1 -f dts -i "$f" -c:a pcm_s32le -f framecrc "${f%.dts}.framecrc"
done

# --- Dolby TrueHD / MLP --------------------------------------------------------
# FFmpeg's encoders: a two-substream 5.1 TrueHD stream, a 44.1 kHz 4.1 one
# with coarse LPC coefficients and a 16-bit MLP stream with a header every
# 8 units. References are interleaved framecrc (lossless, so exact).
mkdir -p mlp
SRC="aevalsrc='0.3*sin(2*PI*(220+110*ch)*t)+0.15*random(0)*sin(9*t*(ch+1))+0.02*random(1)':d=0.12"
ff -f lavfi -i "$SRC:s=48000:c=5.1(side)" -c:a truehd -sample_fmt s32p -strict -2 mlp/ffmpeg_5.1.thd
ff -f lavfi -i "$SRC:s=44100:c=4.1" -c:a truehd -sample_fmt s32p -lpc_coeff_precision 4 -strict -2 mlp/ffmpeg_4.1_44k.thd
ff -f lavfi -i "$SRC:s=48000:c=5.1" -c:a mlp -sample_fmt s16p -max_interval 8 -strict -2 mlp/ffmpeg_5.1_s16.mlp
ff -i mlp/ffmpeg_5.1.thd -c:a pcm_s32le -f framecrc mlp/ffmpeg_5.1.framecrc
ff -i mlp/ffmpeg_4.1_44k.thd -c:a pcm_s32le -f framecrc mlp/ffmpeg_4.1_44k.framecrc
ff -i mlp/ffmpeg_5.1_s16.mlp -c:a pcm_s16le -f framecrc mlp/ffmpeg_5.1_s16.framecrc
ffprobe -v error -select_streams a:0 -show_entries packet=pts_time,size,flags -of csv=p=0 \
	mlp/ffmpeg_5.1.thd > mlp/ffmpeg_5.1.packets.csv

# --- ASF / WMA -------------------------------------------------------------------
# MPEG-4 video with WMA v2 in small (600-byte) data packets, so video objects
# are fragmented; WMV2 with WMA v1; and WMA-only files, one with noise
# coding. WMA is floating point, so its references are s16 PCM, compared to
# within one step.
mkdir -p asf
ff -f lavfi -i testsrc=s=128x96:r=15:d=1.5 -f lavfi -i "sine=f=500:d=1.5:r=44100" \
	-c:v mpeg4 -g 8 -bf 1 -c:a wmav2 -b:a 64k -packetsize 600 asf/mpeg4_wmav2.asf
ff -f lavfi -i testsrc=s=128x96:r=15:d=1 -f lavfi -i "sine=f=700:d=1:r=22050" \
	-c:v wmv2 -c:a wmav1 -b:a 32k asf/wmv2_wmav1.wmv
WSRC="aevalsrc='0.3*sin(2*PI*(330+200*ch)*t*(1+0.1*sin(9*t)))+0.2*random(0)*sin(7*t)':d=0.3"
ff -f lavfi -i "$WSRC:s=44100:c=stereo" -c:a wmav2 -b:a 128k asf/wmav2_128k.wma
ff -f lavfi -i "$WSRC:s=44100:c=stereo" -c:a wmav2 -b:a 32k asf/wmav2_32k_noise.wma
ff -f lavfi -i "$WSRC:s=22050:c=stereo" -c:a wmav1 -b:a 32k asf/wmav1_22k.wma
for f in asf/*.asf asf/*.wmv asf/*.wma; do
	ffprobe -v error -show_entries packet=stream_index,dts_time,size,flags -of csv=p=0 "$f" > "${f%.*}.packets.csv"
done
for f in asf/*.wma; do ff -i "$f" -f s16le "${f%.wma}.s16"; done
ff -i asf/mpeg4_wmav2.asf -map 0:v -f framecrc asf/mpeg4_wmav2.framecrc
