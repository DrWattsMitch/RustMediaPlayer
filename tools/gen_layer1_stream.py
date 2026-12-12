#!/usr/bin/env python3
"""Writes a random but valid MPEG-1 Layer I stream (for decoder comparison).

usage: gen_layer1_stream.py out.mp1 mode(stereo|joint|mono|dual) frames seed
"""
import random
import sys

BITRATES = [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448]


class Bits:
    def __init__(self):
        self.bits = []

    def put(self, v, n):
        for i in range(n - 1, -1, -1):
            self.bits.append((v >> i) & 1)

    def to_bytes(self, size):
        b = self.bits + [0] * (size * 8 - len(self.bits))
        assert len(b) == size * 8, (len(self.bits), size * 8)
        return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8))


def frame(rng, mode, modeext, br_idx):
    rate = 48000
    size = (12 * BITRATES[br_idx] * 1000 // rate) * 4
    mode_bits = {"stereo": 0, "joint": 1, "dual": 2, "mono": 3}[mode]
    nch = 1 if mode == "mono" else 2
    bound = 32 if mode != "joint" else modeext * 4 + 4
    budget = size * 8 - 32
    while True:
        alloc = [[0] * 32 for _ in range(2)]
        for sb in range(32):
            for ch in range(nch):
                if sb >= bound and ch == 1:
                    alloc[1][sb] = alloc[0][sb]
                    continue
                alloc[ch][sb] = rng.choice([0, 0, 1, 2, 3, 4, 5, 7, 9, 11, 14]) if sb < 28 else 0
        bits = 0
        for sb in range(32):
            bits += 4 * (nch if sb < bound else 1)
            for ch in range(nch):
                if alloc[ch][sb]:
                    bits += 6
            for ch in range(nch if sb < bound else 1):
                if alloc[ch][sb]:
                    bits += 12 * (alloc[ch][sb] + 1)
        if bits <= budget:
            break
    w = Bits()
    w.put(0xFFF, 12)
    w.put(1, 1)  # MPEG-1
    w.put(3, 2)  # Layer I
    w.put(1, 1)  # no CRC
    w.put(br_idx, 4)
    w.put(1, 2)  # 48 kHz
    w.put(0, 1)  # no padding
    w.put(0, 1)
    w.put(mode_bits, 2)
    w.put(modeext, 2)
    w.put(0, 4)
    for sb in range(32):
        for ch in range(nch if sb < bound else 1):
            w.put(alloc[ch][sb], 4)
    for sb in range(32):
        for ch in range(nch):
            if alloc[ch][sb]:
                w.put(rng.randrange(12, 63), 6)
    for _ in range(12):
        for sb in range(32):
            for ch in range(nch if sb < bound else 1):
                n = alloc[ch][sb] + 1
                if alloc[ch][sb]:
                    w.put(rng.randrange(0, (1 << n) - 1), n)
    return w.to_bytes(size)


def main():
    out, mode, frames, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    rng = random.Random(seed)
    with open(out, "wb") as f:
        for i in range(frames):
            f.write(frame(rng, mode, rng.randrange(4) if mode == "joint" else 0, 14))


main()
