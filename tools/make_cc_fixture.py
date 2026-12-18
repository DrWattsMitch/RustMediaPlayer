#!/usr/bin/env python3
"""Builds an H.264 MP4 (with B-frames) carrying ATSC A/53 captions in SEI.

usage: make_cc_fixture.py in.mp4 out.mp4

in.mp4: x264 output (avcC, 4-byte lengths, moov after mdat, one track).
Each picture gets an SEI with the CEA-608 pair (field 1) for its
presentation frame number, plus a CEA-708 service-1 packet on some frames.
"""
import struct, sys

def odd(b):
    return b if bin(b).count('1') % 2 else b | 0x80

def pairs_for(text):
    t = text.encode()
    return [(t[i], t[i + 1] if i + 1 < len(t) else 0) for i in range(0, len(t), 2)]

# --- CEA-608 script: frame number -> list of byte pairs (one pair a frame).
script = []
def at(frame, pairs):
    script.append((frame, pairs))
RCL, EOC, EDM, ENM, CR = (0x14, 0x20), (0x14, 0x2f), (0x14, 0x2c), (0x14, 0x2e), (0x14, 0x2d)
RU2, RU3, RDC = (0x14, 0x25), (0x14, 0x26), (0x14, 0x29)
def pac(row_code_lo, hi=0x14):
    return (hi, row_code_lo)
# Pop-on 1 (row 15 white, row 14 italics).
at(5, [RCL, ENM, (0x13, 0x50)] + pairs_for("Pop-on caption") + [(0x14, 0x70), (0x14, 0x6e)] + pairs_for("second line") + [EOC])
# Pop-on 2 with special and extended characters, underline mid-row.
at(70, [RCL, (0x14, 0x70)] + pairs_for("Caf") + [(0x12, 0x21)] + pairs_for(" ") + [(0x11, 0x37)] + pairs_for(" music ") + [(0x11, 0x21)] + pairs_for("u") + [EOC])
# Clear at 140.
at(140, [EDM])
# Roll-up 2 lines.
at(160, [RU2, CR, (0x14, 0x70)] + pairs_for("Roll one") + [CR] + pairs_for("Roll two") + [CR] + pairs_for("Roll three") + [CR])
# Paint-on.
at(250, [EDM, RDC, (0x15, 0x44)] + pairs_for("Painted") + [(0x17, 0x22)] + pairs_for("tabbed"))
at(300, [EDM])

per_frame = {}
for start, pairs in script:
    f = start
    for p in pairs:
        # control codes are sent twice, as broadcasters do
        reps = 2 if p[0] < 0x20 else 1
        for _ in range(reps):
            while f in per_frame:
                f += 1
            per_frame[f] = p
            f += 1

# --- CEA-708 service 1: window define + text, later clear.
def dtvcc(seq, service):
    body = bytes([(1 << 5) | len(service)]) + service
    size = len(body) + 1
    size += size % 2
    pkt = bytes([(seq << 6) | (size // 2)]) + body
    pkt += b'\0' * (size - len(pkt))
    out = b''
    for i in range(0, len(pkt), 2):
        out += bytes([0xff if i == 0 else 0xfe, pkt[i], pkt[i + 1]])
    return out
dtv = {
    10: dtvcc(0, bytes([0x98, 0x20, 0x40, 0x00, 0x01, 0x1f, 0x00]) + b"Digital one" + b"\r" + b"line two"),
    120: dtvcc(1, bytes([0x88, 0x01]) + b"Next \xe9t\xe9"),
    200: dtvcc(2, bytes([0x8a, 0x01])),
}

def cc_data(frame):
    cc = b''
    if frame in per_frame:
        a, b = per_frame[frame]
        cc += bytes([0xfc, odd(a), odd(b)])
    else:
        cc += bytes([0xfc, 0x80, 0x80])
    cc += dtv.get(frame, b'')
    return cc

def sei(frame):
    cc = cc_data(frame)
    n = len(cc) // 3
    payload = bytes([0xb5, 0x00, 0x31]) + b'GA94' + bytes([0x03, 0x40 | n, 0xff]) + cc + b'\xff'
    body = bytes([4, len(payload)]) + payload + b'\x80'
    # emulation prevention
    esc = bytearray(); zeros = 0
    for x in body:
        if zeros >= 2 and x <= 3:
            esc.append(3); zeros = 0
        esc.append(x); zeros = zeros + 1 if x == 0 else 0
    nal = b'\x06' + bytes(esc)
    return struct.pack('>I', len(nal)) + nal

# --- MP4 surgery.
data = bytearray(open(sys.argv[1], 'rb').read())
def boxes(buf, start, end):
    i = start
    while i < end:
        size, kind = struct.unpack('>I4s', buf[i:i + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack('>Q', buf[i + 8:i + 16])[0]; hdr = 16
        yield kind, i, i + hdr, i + size
        i += size
def find(buf, path, start=0, end=None):
    end = len(buf) if end is None else end
    for kind, s, b, e in boxes(buf, start, end):
        if kind == path[0]:
            if len(path) == 1:
                return s, b, e
            return find(buf, path[1:], b, e)
top = {k: (s, b, e) for k, s, b, e in boxes(data, 0, len(data))}
moov = top[b'moov']; mdat = top[b'mdat']
assert moov[0] > mdat[0], 'moov must follow mdat'
stbl = find(data, [b'moov', b'trak', b'mdia', b'minf', b'stbl'])
def body(name):
    s, b, e = find(data, [name], stbl[1], stbl[2])
    return s, b, e
_, b_stsz, _ = body(b'stsz')
count = struct.unpack('>I', data[b_stsz + 8:b_stsz + 12])[0]
sizes = list(struct.unpack('>%dI' % count, data[b_stsz + 12:b_stsz + 12 + 4 * count]))
_, b_stco, _ = body(b'stco')
nchunks = struct.unpack('>I', data[b_stco + 4:b_stco + 8])[0]
offsets = list(struct.unpack('>%dI' % nchunks, data[b_stco + 8:b_stco + 8 + 4 * nchunks]))
_, b_stsc, _ = body(b'stsc')
n = struct.unpack('>I', data[b_stsc + 4:b_stsc + 8])[0]
stsc = [struct.unpack('>III', data[b_stsc + 8 + 12 * i:b_stsc + 20 + 12 * i]) for i in range(n)]
_, b_stts, _ = body(b'stts')
n = struct.unpack('>I', data[b_stts + 4:b_stts + 8])[0]
dts = []; t = 0
for i in range(n):
    c, d = struct.unpack('>II', data[b_stts + 8 + 8 * i:b_stts + 16 + 8 * i])
    for _ in range(c):
        dts.append(t); t += d
delta = d
ctts = [0] * count
r = find(data, [b'ctts'], stbl[1], stbl[2])
if r:
    _, b_ctts, _ = r
    version = data[b_ctts]
    n = struct.unpack('>I', data[b_ctts + 4:b_ctts + 8])[0]
    k = 0
    for i in range(n):
        c, o = struct.unpack('>I' + ('i' if version else 'I'), data[b_ctts + 8 + 8 * i:b_ctts + 16 + 8 * i])
        for _ in range(c):
            ctts[k] = o; k += 1
pts = [dts[i] + ctts[i] for i in range(count)]
base = min(pts)
frames = [(p - base) // delta for p in pts]
# samples per chunk
chunk_samples = []
for ci in range(nchunks):
    spc = [e for e in stsc if e[0] <= ci + 1][-1][1]
    chunk_samples.append(spc)
# rebuild mdat
new_mdat = bytearray(); new_sizes = []; new_offsets = []; si = 0
payload_start = mdat[1]
for ci in range(nchunks):
    new_offsets.append(payload_start + len(new_mdat))
    off = offsets[ci]
    for _ in range(chunk_samples[ci]):
        s = bytes(data[off:off + sizes[si]])
        ins = sei(frames[si])
        new_mdat += ins + s
        new_sizes.append(len(ins) + len(s))
        off += sizes[si]; si += 1
assert si == count
out = bytearray(data[:mdat[0]])
out += struct.pack('>I4s', 8 + len(new_mdat), b'mdat') + new_mdat
moov_bytes = bytearray(data[moov[0]:moov[2]])
shift = moov[0]
struct.pack_into('>%dI' % count, moov_bytes, b_stsz + 12 - shift, *new_sizes)
struct.pack_into('>%dI' % nchunks, moov_bytes, b_stco + 8 - shift, *new_offsets)
out += moov_bytes
out += data[moov[2]:]
open(sys.argv[2], 'wb').write(out)
print('samples', count, 'frames', max(frames) + 1, 'B-frames reordered:', frames[:8])
