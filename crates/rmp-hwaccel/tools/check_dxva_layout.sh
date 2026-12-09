#!/bin/sh
# Checks the DXVA structure layouts that src/d3d11va.rs asserts against
# mingw-w64's dxva.h. Needs x86_64-w64-mingw32-gcc (Debian/Ubuntu:
# gcc-mingw-w64-x86-64). Compile-only: the asserts are _Static_assert.
set -e
x86_64-w64-mingw32-gcc -c "$(dirname "$0")/dxva_layout.c" -o /dev/null
echo "dxva.h layouts match"
