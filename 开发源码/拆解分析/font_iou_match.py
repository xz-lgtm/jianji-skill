import json, base64, sys, os, glob, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
d=json.load(open(sys.argv[1])); fontlist=[l.strip() for l in open(sys.argv[2]) if l.strip()]
out=open(sys.argv[3],'a')
H=64
def dec(s): return cv2.imdecode(np.frombuffer(base64.b64decode(s),np.uint8),0)>127
def segment(m,n):
    col=m.sum(0).astype(float); W=m.shape[1]; p=W/n; bounds=[0]
    for k in range(1,n):
        c=int(k*p); r=int(0.22*p); lo,hi=max(1,c-r),min(W-1,c+r)
        seg=col[lo:hi]
        # pick center of the minimal-run
        mn=seg.min(); idx=np.where(seg<=mn+0.5)[0]
        bounds.append(lo+int(np.median(idx)))
    bounds.append(W)
    chars=[]
    for a,b in zip(bounds[:-1],bounds[1:]):
        sub=m[:,a:b]; ys,xs=np.where(sub)
        chars.append(sub[ys.min():ys.max()+1,xs.min():xs.max()+1] if len(ys) else None)
    return chars
def norm(g):
    h,w=g.shape; s=H/h
    return cv2.resize(g.astype(np.uint8)*255,(max(4,int(round(w*s))),H),interpolation=cv2.INTER_AREA)>127
samples={}
for k,v in d.items():
    m=dec(v['png']); txt=v['text']
    cs=segment(m,len(txt))
    samples[k]=[(ch,norm(c)) for ch,c in zip(txt,cs) if c is not None and ch not in '%0123456789']
def iou(a,b):
    # b resized to a's shape
    bb=cv2.resize(b.astype(np.uint8)*255,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_AREA)>127
    best=0
    for dy in (-1,0,1):
        for dx in (-2,-1,0,1,2):
            g=np.roll(np.roll(bb,dy,0),dx,1)
            u=(g|a).sum()
            if u: best=max(best,(g&a).sum()/u)
    return best
for path in fontlist:
    for idx in range(4):
        try: ft=ImageFont.truetype(path,96,index=idx)
        except Exception: break
        try:
            name=' '.join(ft.getname())
            miss=np.array(ft.getmask('\U0010FFFD'))
            res={}
            for k,lst in samples.items():
                sc=[]
                for ch,ref in lst:
                    mk=ft.getmask(ch); a=np.array(mk).reshape(mk.size[1],mk.size[0]) if mk.size[0]*mk.size[1] else None
                    if a is None or a.size==0 or (a.shape==miss.shape and miss.size and np.array_equal(a,miss)): sc=None; break
                    g=a>127; ys,xs=np.where(g)
                    if len(ys)==0: sc=None; break
                    g=g[ys.min():ys.max()+1,xs.min():xs.max()+1]
                    sc.append(iou(ref,g))
                res[k]=round(float(np.mean(sc)),3) if sc else None
            out.write(json.dumps({'path':path,'idx':idx,'name':name,'res':res},ensure_ascii=False)+'\n'); out.flush()
        except Exception as e:
            out.write(json.dumps({'path':path,'idx':idx,'err':str(e)[:80]})+'\n')
