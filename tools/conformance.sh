#!/usr/bin/env bash
# Conformance regression run: decodes the official conformance bitstreams
# with RMP and with FFmpeg and checks that the output is bit-identical.
#
# Usage:
#   tools/conformance.sh fetch [suite...]   download the bitstreams
#   tools/conformance.sh run   [suite...]   decode and compare
#   tools/conformance.sh all   [suite...]   both
# Suites: h264 hevc vp9 mpeg2 (default: all four).
#
# Sources (into target/conformance/<suite>/, kept between runs):
#   h264   JVT conformance suite (ITU-T H.264.1), FFmpeg FATE mirror
#   hevc   JCT-VC conformance suite (ITU-T H.265.1), FFmpeg FATE mirror
#   mpeg2  the MPEG-1/2 video samples of FFmpeg FATE
#   vp9    libvpx test vectors (vp90-2-*, vp91-2-*), from webmproject.org
# FATE is fetched with rsync (fate-suite.ffmpeg.org::fate-suite); the libvpx
# vectors over HTTPS from the downloads.webmproject.org bucket.
#
# The reference is FFmpeg (`ffmpeg -f rawvideo`, one thread), as for every
# other RMP decoder check: RMP aims to match FFmpeg bit for bit, including
# where FFmpeg differs from a suite's own MD5s. Streams FFmpeg itself cannot
# decode (MVC, SVC, ...) are reported as skipped.
#
# RMP decodes each stream at every thread count in THREADS (default "1 3"),
# so frame- and slice-threading bugs show up too. Raw H.264 / HEVC streams
# are decoded with the `annexb_yuv` example, everything else with `decode`.
#
# Results go to target/conformance/results.md. Known mismatches are listed in
# tools/conformance-known.txt ("<suite>/<file>" per line); the run fails
# (exit 1) only on a mismatch, crash or timeout that is not listed there, or
# on a listed stream that now passes (so the list stays current).
# `tools/conformance.sh run --update-known` rewrites the list from this run.
#
# Environment: THREADS ("1 3"), TIMEOUT per decode in seconds (300), FFMPEG
# (ffmpeg), JOBS is not used: streams run one at a time so the thread counts
# mean what they say.
set -euo pipefail
cd "$(dirname "$0")/.."

all_suites="h264 hevc vp9 mpeg2"
root=target/conformance
known=tools/conformance-known.txt
threads=${THREADS:-1 3}
timeout_s=${TIMEOUT:-300}
ffmpeg=${FFMPEG:-ffmpeg}

cmd=${1:-}
[ -n "$cmd" ] && shift || true
update_known=0
suites=""
for a in "$@"; do
	case "$a" in
	--update-known) update_known=1 ;;
	h264 | hevc | vp9 | mpeg2) suites="$suites $a" ;;
	*) echo "unknown suite or option: $a" >&2; exit 2 ;;
	esac
done
[ -n "$suites" ] || suites=$all_suites

# Runs "$@" with a time limit (coreutils `timeout`/`gtimeout` when present).
limit() {
	if command -v timeout >/dev/null; then
		timeout "$timeout_s" "$@"
	elif command -v gtimeout >/dev/null; then
		gtimeout "$timeout_s" "$@"
	else
		"$@"
	fi
}

md5() { # md5 of stdin, hex only (Linux and macOS)
	if command -v md5sum >/dev/null; then md5sum | cut -d' ' -f1; else md5 -q; fi
}

fetch_fate() { # fetch_fate <fate dir> <suite>
	command -v rsync >/dev/null || { echo "rsync is needed to fetch $2" >&2; exit 1; }
	mkdir -p "$root/$2"
	echo "==> $2: rsync fate-suite.ffmpeg.org::fate-suite/$1/" >&2
	rsync -a --delete "rsync://fate-suite.ffmpeg.org/fate-suite/$1/" "$root/$2/"
}

fetch_vp9() {
	local dir="$root/vp9" base="https://storage.googleapis.com/downloads.webmproject.org"
	mkdir -p "$dir"
	echo "==> vp9: libvpx test vectors" >&2
	local list prefix token page
	list=$(mktemp)
	for prefix in vp90-2- vp91-2-; do
		token=""
		while :; do
			page=$(curl -fsSL "https://storage.googleapis.com/storage/v1/b/downloads.webmproject.org/o?prefix=test_data/libvpx/$prefix&fields=nextPageToken,items(name)${token:+&pageToken=$token}")
			printf '%s\n' "$page" | sed -n 's/.*"name": *"\(test_data\/libvpx\/[^"]*\.\(webm\|ivf\)\)".*/\1/p' >>"$list"
			token=$(printf '%s\n' "$page" | sed -n 's/.*"nextPageToken": *"\([^"]*\)".*/\1/p')
			[ -n "$token" ] || break
		done
	done
	while read -r name; do
		local f="$dir/${name##*/}"
		[ -s "$f" ] || curl -fsSL -o "$f" "$base/$name"
	done <"$list"
	rm -f "$list"
	echo "    $(ls "$dir" | wc -l | tr -d ' ') files" >&2
}

fetch() {
	for s in $suites; do
		case $s in
		h264) fetch_fate h264-conformance h264 ;;
		hevc) fetch_fate hevc-conformance hevc ;;
		mpeg2) fetch_fate mpeg2 mpeg2 ;;
		vp9) fetch_vp9 ;;
		esac
	done
}

# Streams of a suite, one path per line.
streams() {
	local dir="$root/$1"
	[ -d "$dir" ] || return 0
	case $1 in
	h264) find "$dir" -type f \( -iname '*.264' -o -iname '*.h264' -o -iname '*.26l' -o -iname '*.jsv' \
		-o -iname '*.jvt' -o -iname '*.avc' -o -iname '*.jsvc' \) ;;
	hevc) find "$dir" -type f \( -iname '*.bit' -o -iname '*.bin' -o -iname '*.hevc' -o -iname '*.265' \) ;;
	mpeg2) find "$dir" -type f \( -iname '*.m2v' -o -iname '*.mpg' -o -iname '*.mpeg' -o -iname '*.m1v' \
		-o -iname '*.ts' -o -iname '*.vob' -o -iname '*.m2t' \) ;;
	vp9) find "$dir" -type f \( -iname '*.webm' -o -iname '*.ivf' \) ;;
	esac | sort
}

run() {
	command -v "$ffmpeg" >/dev/null || { echo "ffmpeg not found" >&2; exit 1; }
	echo "==> building the release decoders" >&2
	cargo build --release --example decode --example annexb_yuv -q
	local rmp=target/release/examples/decode annexb=target/release/examples/annexb_yuv
	scratch=$(mktemp -d)
	trap 'rm -rf "$scratch"' EXIT
	local out="$root/results.md" now_bad="$scratch/bad"
	: >"$now_bad"
	touch "$known"
	local pass=0 fail=0 skip=0 new=0 fixed=0
	mkdir -p "$root"
	{
		echo "# Conformance ($(date -u '+%Y-%m-%d %H:%M UTC'), $("$ffmpeg" -version | head -1 | cut -d' ' -f1-3), threads: $threads)"
		echo
		echo "| stream | result |"
		echo "|---|---|"
	} >"$out"
	for s in $suites; do
		local n=0
		while read -r f; do
			[ -n "$f" ] || continue
			n=$((n + 1))
			local id="$s/${f#"$root/$s/"}" input="$f" fmt=""
			case $s in h264) fmt=h264 ;; hevc) fmt=hevc ;; esac
			# Reference.
			local ref
			if [ -n "$fmt" ]; then
				ref=$(limit "$ffmpeg" -nostdin -v error -threads 1 -f "$fmt" -i "$f" -map 0:v:0 -fps_mode passthrough \
					-f rawvideo - 2>/dev/null | md5) || ref=""
			else
				ref=$(limit "$ffmpeg" -nostdin -v error -threads 1 -i "$f" -map 0:v:0 -fps_mode passthrough \
					-f rawvideo - 2>/dev/null | md5) || ref=""
			fi
			# An empty decode hashes to d41d8cd9...: treat as unsupported.
			if [ -z "$ref" ] || [ "$ref" = d41d8cd98f00b204e9800998ecf8427e ]; then
				skip=$((skip + 1))
				echo "| $id | skipped (FFmpeg cannot decode it) |" >>"$out"
				continue
			fi
			local result="pass" t got
			for t in $threads; do
				if [ -n "$fmt" ]; then
					got=$( { RMP_THREADS=$t limit "$annexb" "$fmt" "$input" /dev/fd/3 3>&1 >/dev/null 2>&1 </dev/null; } | md5) || got=""
				else
					got=$( { RMP_THREADS=$t limit "$rmp" "$input" - /dev/fd/3 3>&1 >/dev/null 2>&1 </dev/null; } | md5) || got=""
				fi
				if [ "$got" != "$ref" ]; then
					result="mismatch at $t thread(s)"
					break
				fi
			done
			if [ "$result" = pass ]; then
				if grep -qxF "$id" "$known"; then
					fixed=$((fixed + 1))
					echo "| $id | pass (listed as known, remove it from $known) |" >>"$out"
				else
					pass=$((pass + 1))
					echo "| $id | pass |" >>"$out"
				fi
			else
				fail=$((fail + 1))
				echo "$id" >>"$now_bad"
				if grep -qxF "$id" "$known"; then
					echo "| $id | $result (known) |" >>"$out"
				else
					new=$((new + 1))
					echo "| $id | **$result (new)** |" >>"$out"
					echo "NEW FAILURE: $id ($result)" >&2
				fi
			fi
		done < <(streams "$s")
		[ "$n" -gt 0 ] || echo "warning: no $s streams in $root/$s (run: tools/conformance.sh fetch $s)" >&2
	done
	{
		echo
		echo "Passed $pass, failed $fail ($new new), skipped $skip, known failures now passing $fixed."
	} >>"$out"
	cat "$out"
	if [ "$update_known" = 1 ]; then
		# Entries of suites not run this time are kept.
		local keep="$scratch/keep" pat=""
		for s in $suites; do pat="$pat|^$s/"; done
		grep -v '^#' "$known" | grep -Ev "${pat#|}" >"$keep" || true
		{
			grep '^#' "$known" || true
			sort "$keep" "$now_bad"
		} >"$scratch/known.new"
		mv "$scratch/known.new" "$known"
		echo "wrote $known" >&2
		return 0
	fi
	[ "$new" -eq 0 ] && [ "$fixed" -eq 0 ]
}

case $cmd in
fetch) fetch ;;
run) run ;;
all) fetch; run ;;
*) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
