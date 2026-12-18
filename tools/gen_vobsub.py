#!/usr/bin/env python3
"""Writes a small VobSub pair (OUT.idx + OUT.sub) for the DVD subtitle tests.

Track 0 (en) has three subpictures:
  1. at 1.000 s: a large noisy 4-colour block (its SPU is split over
     several 2048-byte packs), with translucent alpha, shown 0.5 s after
     the packet time and hidden at 2.5 s;
  2. at 3.500 s: a framed "bar" pattern with no stop command;
  3. at 6.000 s: an SPU that only stops the display.
Track 1 (fr, with alt: and a delay: line) has one subpicture at 4.000 s.

The palette is 16 RGB colours in the .idx header; the SPU commands choose
4 of them and their alpha (DVD-Video spec; FFmpeg dvdsubdec.c).

usage: gen_vobsub.py OUT   (writes OUT.idx and OUT.sub)
"""

import random
import struct
import sys

W, H = 720, 480
PALETTE = [
    0x000000, 0xF0F0F0, 0x202020, 0xE0C000, 0x00A0FF, 0xFF3030, 0x30FF30, 0x808080,
    0x400040, 0x004040, 0x404000, 0x101080, 0x801010, 0x108010, 0xC0C0C0, 0x606060,
]


class Bits:
    def __init__(self):
        self.out = bytearray()
        self.acc = 0
        self.n = 0

    def put(self, value, bits):
        for i in reversed(range(bits)):
            self.acc = (self.acc << 1) | ((value >> i) & 1)
            self.n += 1
            if self.n == 8:
                self.out.append(self.acc)
                self.acc = self.n = 0

    def align(self):
        while self.n:
            self.put(0, 1)


def rle_line(bits, row):
    x = 0
    while x < len(row):
        c = row[x]
        run = 1
        while x + run < len(row) and row[x + run] == c and run < 255:
            run += 1
        if x + run == len(row) and run > 3:
            bits.put(c, 16)  # run 0: to the end of the line
        elif run < 4:
            bits.put(run << 2 | c, 4)
        elif run < 16:
            bits.put(run << 2 | c, 8)
        elif run < 64:
            bits.put(run << 2 | c, 12)
        else:
            bits.put(run << 2 | c, 16)
        x += run
    bits.align()


def spu(rows, x, y, colormap, alpha, start=0, stop=None):
    """One SPU: the two fields, then the control sequences."""
    h = len(rows)
    w = len(rows[0]) if rows else 0
    top, bottom = Bits(), Bits()
    for i, row in enumerate(rows):
        rle_line(top if i % 2 == 0 else bottom, row)
    pixels = bytes(top.out) + bytes(bottom.out)
    top_at, bottom_at = 4, 4 + len(top.out)
    ctrl_at = 4 + len(pixels)

    seqs = []
    first = bytearray()
    if rows:
        first += bytes([0x03, colormap[3] << 4 | colormap[2], colormap[1] << 4 | colormap[0]])
        first += bytes([0x04, alpha[3] << 4 | alpha[2], alpha[1] << 4 | alpha[0]])
        x2, y2 = x + w - 1, y + h - 1
        first += bytes([0x05, x >> 4, (x & 15) << 4 | x2 >> 8, x2 & 255, y >> 4, (y & 15) << 4 | y2 >> 8, y2 & 255])
        first += struct.pack(">BHH", 0x06, top_at, bottom_at)
        first += b"\x01"
    else:
        first += b"\x02"
    seqs.append((start, bytes(first) + b"\xff"))
    if stop is not None:
        seqs.append((stop, b"\x02\xff"))

    ctrl = bytearray()
    at = ctrl_at
    for i, (delay, cmds) in enumerate(seqs):
        size = 4 + len(cmds)
        nxt = at + size if i + 1 < len(seqs) else at
        ctrl += struct.pack(">HH", delay, nxt) + cmds
        at += size
    body = pixels + bytes(ctrl)
    return struct.pack(">HH", 4 + len(body), ctrl_at) + body


def pts_bytes(pts):
    return bytes([
        0x21 | ((pts >> 29) & 0x0E),
        (pts >> 22) & 0xFF,
        ((pts >> 14) & 0xFE) | 1,
        (pts >> 7) & 0xFF,
        ((pts << 1) & 0xFE) | 1,
    ])


def packs(data, sub_id, pts):
    """The SPU in 2048-byte packs (pack header, PES, padding)."""
    out = bytearray()
    first = True
    while data or first:
        pack = bytearray(b"\x00\x00\x01\xba\x44\x00\x04\x00\x04\x01\x01\x89\xc3\xf8")
        header = pts_bytes(pts) if first else b""
        room = 2048 - len(pack) - 9 - len(header) - 1
        chunk, data = data[:room], data[room:]
        # A gap too small for a padding packet goes in as PES stuffing.
        gap = 2048 - (len(pack) + 9 + len(header) + 1 + len(chunk))
        stuffing = b"\xff" * gap if 0 < gap < 6 else b""
        length = 3 + len(header) + len(stuffing) + 1 + len(chunk)
        pack += b"\x00\x00\x01\xbd" + struct.pack(">H", length)
        pack += bytes([0x81, 0x80 if first else 0x00, len(header) + len(stuffing)])
        pack += header + stuffing + bytes([sub_id]) + chunk
        pad = 2048 - len(pack)
        if pad:
            pack += b"\x00\x00\x01\xbe" + struct.pack(">H", pad - 6) + b"\xff" * (pad - 6)
        out += pack
        first = False
    return bytes(out)


def main():
    out = sys.argv[1]
    rng = random.Random(1234)
    # 1: noise with structure so runs of every code length occur.
    rows = []
    for yy in range(96):
        row = []
        while len(row) < 400:
            c = rng.choice([0, 0, 1, 2, 3])
            row += [c] * rng.choice([1, 1, 2, 3, 5, 9, 17, 40, 70])
        rows.append(row[:400])
    s1 = spu(rows, 160, 300, [0, 1, 2, 3], [0, 15, 8, 12], start=45, stop=132)
    # 2: a framed bar with a transparent margin (cropped by the decoder).
    rows = []
    for yy in range(40):
        row = []
        for xx in range(240):
            if yy < 4 or yy >= 36 or xx < 6:
                row.append(0)
            elif yy in (4, 35) or xx in (6, 239):
                row.append(2)
            else:
                row.append(1 if (xx // 12 + yy // 8) % 2 else 3)
        rows.append(row)
    s2 = spu(rows, 240, 380, [0, 4, 7, 5], [0, 15, 15, 6])
    s3 = spu([], 0, 0, [0, 0, 0, 0], [0, 0, 0, 0])
    # Track 1: a small solid block.
    rows = [[1] * 64 for _ in range(16)]
    f1 = spu(rows, 20, 20, [0, 6, 0, 0], [0, 15, 0, 0], stop=90)

    sub = bytearray()
    index = []
    for t_ms, data, sid, track in [
        (1000, s1, 0x20, 0),
        (3500, s2, 0x20, 0),
        (4250, f1, 0x21, 1),
        (6000, s3, 0x20, 0),
    ]:
        index.append((track, t_ms, len(sub)))
        sub += packs(data, sid, t_ms * 90)
    open(out + ".sub", "wb").write(sub)

    def stamp(ms):
        return "%02d:%02d:%02d:%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)

    lines = [
        "# VobSub index file, v7 (do not modify this line!)",
        "#",
        "# Generated by tools/gen_vobsub.py for RMP's tests.",
        "size: %dx%d" % (W, H),
        "org: 0, 0",
        "scale: 100%, 100%",
        "alpha: 100%",
        "smooth: OFF",
        "fadein/out: 0, 0",
        "align: OFF at LEFT TOP",
        "time offset: 0",
        "forced subs: OFF",
        "palette: " + ", ".join("%06x" % c for c in PALETTE),
        "custom colors: OFF, tridx: 0000, colors: 000000, 000000, 000000, 000000",
        "",
        "# Language index in use",
        "langidx: 0",
        "",
        "id: en, index: 0",
    ]
    lines += ["timestamp: %s, filepos: %09x" % (stamp(t), p) for tr, t, p in index if tr == 0]
    lines += ["", "id: fr, index: 1", "alt: Francais", "delay: -00:00:00:250"]
    lines += ["timestamp: %s, filepos: %09x" % (stamp(t), p) for tr, t, p in index if tr == 1]
    open(out + ".idx", "w", newline="\n").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
