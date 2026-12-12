import struct, sys
W, H = int(sys.argv[2]), int(sys.argv[3])
def seg(t, body): return bytes([t]) + struct.pack('>H', len(body)) + body
def rle(pix, w):
    out = bytearray()
    for r in range(0, len(pix), w):
        row = pix[r:r+w]; i = 0
        while i < w:
            c = row[i]; n = 1
            while i + n < w and row[i+n] == c and n < 16383: n += 1
            if c == 0:
                out += bytes([0, n]) if n < 64 else bytes([0, 0x40 | (n >> 8), n & 255])
            elif n < 3: out += bytes([c]) * n
            elif n < 64: out += bytes([0, 0x80 | n, c])
            else: out += bytes([0, 0xC0 | (n >> 8), n & 255, c])
            i += n
        out += b'\0\0'
    return bytes(out)
def pcs(num, state, objs):
    b = struct.pack('>HHBHBBBB', W, H, 0x10, num, state, 0, 0, len(objs))
    for (oid, x, y) in objs: b += struct.pack('>HBBHH', oid, 0, 0, x, y)
    return b
def pds():
    ents = [(1, 235, 128, 128, 255), (2, 81, 240, 90, 255), (3, 145, 34, 54, 200), (4, 41, 110, 240, 128), (5, 170, 166, 16, 60)]
    return bytes([0, 0]) + b''.join(bytes(e) for e in ents)
def ods(oid, w, h, pix):
    data = rle(pix, w)
    return struct.pack('>HBB', oid, 0, 0xC0) + struct.pack('>I', len(data) + 4)[1:] + struct.pack('>HH', w, h) + data
def obj(w, h, seed):
    return bytes(((x // (3 + seed) + y // 2 + seed) % 6) if (x + y * seed) % 7 else 0 for y in range(h) for x in range(w))
out = bytearray()
def put(pts, segs):
    for s in segs:
        global out
        out += b'PG' + struct.pack('>II', pts, 0) + s
a, b = obj(200, 40, 1), obj(120, 30, 2)
put(90000, [seg(0x16, pcs(1, 0x80, [(0, 60, 400), (1, 400, 480)])), seg(0x17, bytes([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])), seg(0x14, pds()), seg(0x15, ods(0, 200, 40, a)), seg(0x15, ods(1, 120, 30, b)), seg(0x80, b'')])
c = obj(300, 50, 3)
put(225000, [seg(0x16, pcs(2, 0x80, [(2, 100, 100)])), seg(0x14, pds()), seg(0x15, ods(2, 300, 50, c)), seg(0x80, b'')])
put(337500, [seg(0x16, pcs(3, 0x00, [])), seg(0x80, b'')])
open(sys.argv[1], 'wb').write(out)
