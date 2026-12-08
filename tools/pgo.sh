#!/usr/bin/env bash
# Profile-guided optimisation of the release build with cargo-pgo
# (https://github.com/Kobzol/cargo-pgo). Typically 5-15% faster decoding:
# the profile tells LLVM which branches are hot (CABAC / bitstream readers,
# MC and IDCT dispatch, entropy loops) so it lays code out and inlines for
# the paths real streams take.
#
# Usage: tools/pgo.sh [clip...]
#   1. builds `rmp` and the `decode` and `h264_yuv` examples instrumented,
#   2. trains them on the test fixtures (every video and audio codec, single-
#      and frame-threaded) plus any clips given here or in target/bench/,
#   3. rebuilds both with the merged profile.
# The optimised binaries land in target/<host-triple>/release/ (cargo-pgo
# always passes --target). Set PGO_SKIP_BOLT=1 to skip the optional BOLT
# hint at the end.
#
# One-time setup:
#   cargo install cargo-pgo
#   rustup component add llvm-tools-preview
#
# Train on content like what you ship: the fixtures cover every code path but
# are tiny (a few frames, 64x48 .. 176x144), so long real-world clips in
# target/bench/ (as used by tools/bench_hevc.sh) make for a better profile.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v cargo-pgo >/dev/null || { echo "cargo-pgo not found: cargo install cargo-pgo" >&2; exit 1; }
# `cargo pgo info` also fails when the (optional) BOLT tools are missing, so
# only look for llvm-profdata.
case "$(cargo pgo info 2>&1 || true)" in
*"[llvm-profdata]: found"*) ;;
*) echo "llvm-profdata missing: rustup component add llvm-tools-preview" >&2; exit 1 ;;
esac

targets="--bin rmp --example decode --example h264_yuv"
triple=$(rustc -vV | sed -n 's/^host: //p')
bin=target/$triple/release

echo "==> instrumented build" >&2
cargo pgo clean >/dev/null 2>&1 || true
# shellcheck disable=SC2086
cargo pgo build -- $targets

# (Written for the bash 3.2 that macOS ships: no mapfile, no empty arrays
# under `set -u`.)
clips=$(mktemp)
fixtures=$(mktemp)
scratch=$(mktemp -d)
trap 'rm -rf "$clips" "$fixtures" "$scratch"' EXIT
if [ $# -gt 0 ]; then
	printf '%s\n' "$@" >"$clips"
else
	find target/bench -maxdepth 1 -type f \( -name '*.mp4' -o -name '*.mkv' -o -name '*.webm' \) \
		2>/dev/null | sort >"$clips" || true
fi
# Every media fixture (reference outputs such as .framecrc / .s16le are
# skipped, and so are the HLS segments, which are encrypted or init-only).
find tests/fixtures -path tests/fixtures/hls -prune -o -type f \
	\( -name '*.264' -o -name '*.h264' -o -name '*.mp4' -o -name '*.m4a' -o -name '*.mkv' \
	-o -name '*.webm' -o -name '*.ivf' -o -name '*.ts' -o -name '*.aac' -o -name '*.ac3' \
	-o -name '*.mp3' -o -name '*.flac' -o -name '*.ogg' -o -name '*.opus' -o -name '*.wav' \
	-o -name '*.y4m' -o -name '*.caf' \) -print | sort >"$fixtures"

cores=$( (sysctl -n hw.ncpu 2>/dev/null || nproc) | head -1)

echo "==> training on $(wc -l <"$fixtures" | tr -d ' ') fixtures and $(wc -l <"$clips" | tr -d ' ') clips" >&2
ok=0 failed=0
run() { if "$@" </dev/null >/dev/null 2>&1; then ok=$((ok + 1)); else failed=$((failed + 1)); fi; }
while IFS= read -r f; do
	# Decoding is the hot path: single-threaded, then frame-threaded (the
	# threaded code paths need their own counts). Fixtures are tiny, so
	# repeat them to weight the profile towards steady-state decoding.
	case "$f" in
	*.264 | *.h264)
		# Raw Annex B (High 10, 4:2:2, MBAFF, PAFF): no container to open,
		# so through the H.264 example (its last argument is the threads).
		for _ in 1 2 3; do
			run "$bin/examples/h264_yuv" "$f" /dev/null 1
		done
		run "$bin/examples/h264_yuv" "$f" /dev/null "$cores"
		;;
	*)
		for _ in 1 2 3; do
			run env RMP_THREADS=1 "$bin/examples/decode" "$f" - -
		done
		run env RMP_THREADS="$cores" "$bin/examples/decode" "$f" - -
		;;
	esac
done <"$fixtures"
while IFS= read -r c; do
	run env RMP_THREADS=1 "$bin/examples/decode" "$c" - -
	run env RMP_THREADS="$cores" "$bin/examples/decode" "$c" - -
done <"$clips"
# The CLI pipeline: demux -> decode -> filter -> encode -> mux, including the
# encoders (H.264, AAC, Opus, FLAC), so `rmp` itself gets a profile too.
for f in tests/fixtures/mp4/h264_*.mp4 tests/fixtures/mkv/h264_*.mkv tests/fixtures/vp9/*.webm; do
	[ -e "$f" ] || continue
	run "$bin/rmp" -y -i "$f" -an "$scratch/v.y4m"
	run "$bin/rmp" -y -i "$f" -an -c:v h264 "$scratch/v.mp4"
done
for f in tests/fixtures/flac/*.flac tests/fixtures/mp3/*.mp3; do
	[ -e "$f" ] || continue
	run "$bin/rmp" -y -i "$f" -c:a aac "$scratch/a.m4a"
	run "$bin/rmp" -y -i "$f" -c:a opus "$scratch/a.opus"
	run "$bin/rmp" -y -i "$f" -c:a flac "$scratch/a.flac"
done
echo "    $ok runs ok, $failed failed (failures still leave partial profiles)" >&2
[ "$ok" -gt 0 ] || { echo "no training run succeeded" >&2; exit 1; }

echo "==> optimised build" >&2
# shellcheck disable=SC2086
cargo pgo optimize build -- $targets
echo >&2
echo "PGO binaries:" >&2
echo "  $bin/rmp" >&2
echo "  $bin/examples/decode" >&2
echo "  $bin/examples/h264_yuv" >&2
if [ -z "${PGO_SKIP_BOLT:-}" ] && [ "$(uname -s)" = Linux ]; then
	echo "(Linux: cargo pgo bolt can add another few % on top; see cargo-pgo's README.)" >&2
fi
