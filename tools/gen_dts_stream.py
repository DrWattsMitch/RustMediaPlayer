#!/usr/bin/env python3
# Usage: FFMPEG_SRC=<ffmpeg source tree> [FRAMES=n] gen_dts_stream.py <seed> <out.dts>
"""Random but syntactically valid DTS core frames, to compare RMP's decoder
with FFmpeg's on every coding path (VQ, joint intensity, transients,
Huffman scale factors / bit allocation, block codes, ADPCM, sum/difference,
both filter banks, LFE, CRC and DSYNC flags)."""
import os,random,re,sys
huff=open(os.path.join(os.environ.get('FFMPEG_SRC', '.'), 'libavcodec/dcahuff.c')).read()
huff=re.sub(r'/\*.*?\*/','',huff,flags=re.S)
m=re.search(r'ff_dca_vlc_src_tables\[\]\[2\]\s*=\s*\{(.*?)\n\};',huff,re.S)
pairs=[tuple(map(int,p)) for p in re.findall(r'\{\s*(-?\d+),\s*(\d+)\s*\}',m.group(1))]
SIZES=[3,5,7,9,13,17,25,33,65,129]; OFFS=[-1,-2,-3,-4,-6,-8,-12,-16,-32,-64]; GROUP=[1,3,3,3,3,7,7,7,7,7]
SELBITS=[1,2,2,2,2,3,3,3,3,3]
at=0
def take(n,off):
    global at
    acc=0; codes={}
    for sym,ln in pairs[at:at+n]:
        codes[sym+off]=(acc>>(32-ln),ln); acc+=1<<(32-ln)
    at+=n; return codes
QI=[[take(SIZES[b],OFFS[b]) for _ in range(GROUP[b])] for b in range(10)]
BA=[take(12,1) for _ in range(5)]
SF=[take(129,-64) for _ in range(5)]
TM=[take(4,0) for _ in range(4)]
QUANT_LEVELS=[1,3,5,7,9,13,17,25,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,131072,262144,524288,1048576,2097152,4194304,8388608,16777216,33554432,67108864,134217728,268435456]
BLOCK_NBITS=[7,10,12,13,15,17,19]
AMODE_CH=[1,2,2,2,2,3,3,4,4,5]
class BW:
    def __init__(s): s.bits=[]
    def put(s,n,v):
        for i in range(n-1,-1,-1): s.bits.append((v>>i)&1)
    def vlc(s,t,sym): c,l=t[sym]; s.put(l,c)
    def sput(s,n,v): s.put(n,v&((1<<n)-1))
    def bytes(s):
        b=s.bits+[0]*(-len(s.bits)%8)
        return bytes(int(''.join(map(str,b[i:i+8])),2) for i in range(0,len(b),8))
def frame(r,cfg):
    w=BW()
    nsubframes,nssfs=cfg['layout']
    npcm=sum(nssfs)*8
    w.put(32,0x7FFE8001); w.put(1,1); w.put(5,31); crc=cfg['crc']; w.put(1,crc); w.put(7,npcm-1)
    fs_pos=len(w.bits); w.put(14,0)
    amode=cfg['amode']; w.put(6,amode); w.put(4,cfg['sr']); w.put(5,cfg['br']); w.put(1,0)
    drc=cfg['drc']; w.put(1,drc); w.put(1,0); w.put(1,0); w.put(1,0); w.put(3,0); w.put(1,0)
    sync_ssf=cfg['sync_ssf']; w.put(1,sync_ssf); lfe=cfg['lfe']; w.put(2,lfe); w.put(1,cfg['pred_hist'])
    if crc: w.put(16,r.getrandbits(16))
    w.put(1,cfg['perfect']); w.put(4,7); w.put(2,0); w.put(3,cfg['pcmr']); w.put(1,cfg['sdf']); w.put(1,cfg['sds']); w.put(4,0)
    nch=AMODE_CH[amode]
    w.put(4,nsubframes-1); w.put(3,nch-1)
    nsb=[r.choice([r.randint(2,32),32,r.randint(8,20)]) for _ in range(nch)]
    for v in nsb: w.put(5,v-2)
    vqs=[r.choice([r.randint(1,32),32,nsb[c]]) for c,_ in enumerate(nsb)]
    for v in vqs: w.put(5,v-1)
    joint=[(r.randint(1,nch) if (cfg['joint'] and r.random()<0.5) else 0) for _ in range(nch)]
    for v in joint: w.put(3,v)
    tsel=[r.randint(0,3) for _ in range(nch)]
    for v in tsel: w.put(2,v)
    ssel=[r.randint(0,6) for _ in range(nch)]
    for v in ssel: w.put(3,v)
    bsel=[r.randint(0,6) for _ in range(nch)]
    for v in bsel: w.put(3,v)
    qsel=[[r.randint(0,(1<<SELBITS[n])-1) for n in range(10)] for _ in range(nch)]
    for n in range(10):
        for c in range(nch): w.put(SELBITS[n],qsel[c][n])
    for n in range(10):
        for c in range(nch):
            if qsel[c][n]<GROUP[n]: w.put(2,r.randint(0,3))
    if crc: w.put(16,r.getrandbits(16))
    for sf in range(nsubframes):
        nssf=nssfs[sf]
        w.put(2,nssf-1); w.put(3,0)
        pm=[[r.random()<cfg['pred'] for b in range(nsb[c])] for c in range(nch)]
        for c in range(nch):
            for b in range(nsb[c]): w.put(1,pm[c][b])
        for c in range(nch):
            for b in range(nsb[c]):
                if pm[c][b]: w.put(12,r.getrandbits(12))
        ab=[[0]*32 for _ in range(nch)]
        for c in range(nch):
            for b in range(min(vqs[c],32)):
                s=bsel[c]
                if s<5:
                    v=r.choice([r.randint(1,12),r.randint(1,4)]); w.vlc(BA[s],v)
                else:
                    v=r.choice([0,0,r.randint(1,26),r.randint(1,8)]) if s==6 else r.randint(0,15)
                    w.put(s-1,v)
                ab[c][b]=v
        tm=[[0]*32 for _ in range(nch)]
        for c in range(nch):
            if nssf>1:
                for b in range(min(vqs[c],32)):
                    if ab[c][b]:
                        v=r.randint(0,nssf-1) if r.random()<0.4 else 0
                        w.vlc(TM[tsel[c]],v); tm[c][b]=v
        for c in range(nch):
            s=ssel[c]; idx=[0]
            def scale():
                if s<5:
                    t=r.randint(0,63) if r.random()<0.3 else max(0,min(63,idx[0]+r.randint(-6,6)))
                    w.vlc(SF[s],t-idx[0]); idx[0]=t
                elif s==5: w.put(6,r.randint(0,63))
                else: w.put(7,r.randint(0,127))
            for b in range(min(vqs[c],32)):
                if ab[c][b]:
                    scale()
                    if tm[c][b]: scale()
            for b in range(vqs[c],nsb[c]): scale()
        jsel=[0]*nch
        for c in range(nch):
            if joint[c]: jsel[c]=r.randint(0,6); w.put(3,jsel[c])
        for c in range(nch):
            if joint[c]:
                s=jsel[c]
                for b in range(nsb[c],nsb[joint[c]-1]):
                    if s<5: w.vlc(SF[s],r.randint(-64,64))
                    elif s==5: w.put(6,r.randint(0,63))
                    else: w.put(7,r.randint(0,64))
        if drc: w.put(8,r.getrandbits(8))
        if crc: w.put(16,r.getrandbits(16))
        # audio
        for c in range(nch):
            for b in range(vqs[c],nsb[c]): w.put(10,r.getrandbits(10))
        if lfe:
            for _ in range(2*lfe*nssf): w.sput(8,r.randint(-128,127))
            w.put(8,r.randint(0,127))
        for ssf in range(nssf):
            for c in range(nch):
                for b in range(min(vqs[c],32)):
                    a=ab[c][b]
                    if a==0: continue
                    if a<=10 and qsel[c][a-1]<GROUP[a-1]:
                        t=QI[a-1][qsel[c][a-1]]; lo=OFFS[a-1]
                        for _ in range(8): w.vlc(t,r.randint(lo,lo+SIZES[a-1]-1))
                    elif a<=7:
                        L=QUANT_LEVELS[a]
                        for _ in range(2): w.put(BLOCK_NBITS[a-1],r.randint(0,L**4-1))
                    else:
                        n=a-3
                        for _ in range(8): w.sput(n,r.randint(-(1<<(n-1)),(1<<(n-1))-1) if r.random()<0.5 else r.randint(-3,3))
            if ssf==nssf-1 or sync_ssf: w.put(16,0xFFFF)
    data=bytearray(w.bytes())
    size=max(96,(len(data)+3)//4*4)
    data+=bytes(size-len(data))
    v=size-1
    # patch 14-bit frame size at bit fs_pos
    for i in range(14):
        bit=(v>>(13-i))&1; p=fs_pos+i
        data[p//8]=(data[p//8]&~(1<<(7-p%8)))|(bit<<(7-p%8))
    return bytes(data)
def layouts(r):
    npcm=r.choice([16,32,64,128])
    total=npcm//8
    nss=[]
    while total>0:
        k=r.randint(1,min(4,total)); nss.append(k); total-=k
    if len(nss)>16: return layouts(r)
    return (len(nss),nss)
def stream(seed,nframes=int(os.environ.get('FRAMES', '12'))):
    r=random.Random(seed)
    cfg=dict(amode=r.randint(0,9),sr=r.choice([13,8,12,3]),br=r.randint(0,28),crc=r.random()<0.3,drc=r.random()<0.3,
        sync_ssf=r.random()<0.3,lfe=r.choice([0,2]),pred_hist=r.random()<0.7,perfect=r.random()<0.5,pcmr=r.choice([0,2,5,6]),
        sdf=r.random()<0.3,sds=r.random()<0.3,joint=r.random()<0.5,pred=r.choice([0,0.1,0.5]))
    lay=layouts(r)
    out=b''
    for _ in range(nframes):
        cfg['layout']=lay
        out+=frame(r,cfg)
    return out,cfg
def pack14(d,little):
    """Repacks each frame into 14-bit words (bit 13 sign-extended), the
    layout of DTS on CD / in WAV."""
    out=b'';i=0
    while i<len(d):
        n=((d[i+5]&3)<<12|d[i+6]<<4|d[i+7]>>4)+1
        bits=''.join(f'{b:08b}' for b in d[i:i+n]); bits+='0'*(-len(bits)%14)
        for k in range(0,len(bits),14):
            w=int(bits[k:k+14],2); w|=0xC000 if w&0x2000 else 0
            out+=w.to_bytes(2,'little' if little else 'big')
        i+=n
    return out
if __name__=='__main__':
    seed=int(sys.argv[1]); d,cfg=stream(seed)
    if len(sys.argv)>3 and sys.argv[3] in ('le14','be14'):
        d=pack14(d,sys.argv[3]=='le14')
    open(sys.argv[2],'wb').write(d)
    print(cfg)
