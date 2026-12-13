"""SenseVoice-small (int8 ONNX) Chinese ASR with per-character CTC timestamps (60 ms grid).
Usage: python3 asr.py <video_or_audio> <out_tokens.json>   -> [[char, t_sec], ...]
Token time + 0.09 s ~= acoustic onset of that character."""
import numpy as np, onnxruntime as ort, sys, json
import subprocess
import os
KIT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL=os.path.join(KIT,'models/sensevoice_model.int8.onnx')
TOK=os.path.join(KIT,'models/sensevoice_tokens.txt')
if not os.path.exists(MODEL):
    parts=sorted(p for p in os.listdir(os.path.join(KIT,'models')) if p.startswith('sensevoice_model.int8.onnx.part'))
    with open(MODEL,'wb') as o:
        for p in parts: o.write(open(os.path.join(KIT,'models',p),'rb').read())
def load(path):
    raw=subprocess.run(['ffmpeg','-v','error','-i',path,'-ac','1','-ar','16000','-f','s16le','-'],capture_output=True).stdout
    return np.frombuffer(raw,np.int16).astype(np.float32)
def mel_banks(n=80,nfft=512,sr=16000,lo=20,hi=None):
    hi=hi or sr/2
    mel=lambda f:1127*np.log(1+f/700)
    ml,mh=mel(lo),mel(hi); pts=np.linspace(ml,mh,n+2)
    fb=np.zeros((n,nfft//2+1)); freqs=np.arange(nfft//2+1)*sr/nfft; mf=mel(freqs)
    for i in range(n):
        l,c,r=pts[i],pts[i+1],pts[i+2]
        up=(mf-l)/(c-l); dn=(r-mf)/(r-c); fb[i]=np.maximum(0,np.minimum(up,dn))
    return fb
FB=mel_banks()
def fbank(x):
    # kaldi-style: 25ms win, 10ms shift, povey window, preemph .97, remove dc, snip edges, no dither
    wl,sh=400,160; n=1+(len(x)-wl)//sh
    idx=np.arange(wl)[None,:]+sh*np.arange(n)[:,None]
    fr=x[idx].astype(np.float64)
    fr=fr-fr.mean(1,keepdims=True)
    fr=np.concatenate([fr[:,:1]-0.97*fr[:,:1], fr[:,1:]-0.97*fr[:,:-1]],1)
    win=(0.5-0.5*np.cos(2*np.pi*np.arange(wl)/(wl-1)))**0.85
    fr=fr*win
    sp=np.abs(np.fft.rfft(fr,512,axis=1))**2
    return np.log(np.maximum(sp@FB.T,1.19e-7)).astype(np.float32)
def lfr(f,m=7,nn=6):
    T=f.shape[0]; pad=(m-1)//2
    f=np.concatenate([np.repeat(f[:1],pad,0),f],0)
    Tl=int(np.ceil(T/nn)); out=[]
    for i in range(Tl):
        s=i*nn; seg=f[s:s+m]
        if seg.shape[0]<m: seg=np.concatenate([seg,np.repeat(f[-1:],m-seg.shape[0],0)],0)
        out.append(seg.reshape(-1))
    return np.array(out,np.float32)
sess=ort.InferenceSession(MODEL,providers=['CPUExecutionProvider'])
meta=sess.get_modelmeta().custom_metadata_map
neg=np.array([float(v) for v in meta['neg_mean'].split(',')],np.float32); inv=np.array([float(v) for v in meta['inv_stddev'].split(',')],np.float32)
toks={}
for l in open(TOK,encoding='utf-8'):
    p=l.rstrip('\n').rsplit(' ',1); toks[int(p[1])]=p[0]
def recog(x):  # x int16-scale float
    f=lfr(fbank(x)); f=(f+neg)*inv
    lg=sess.run(None,{'x':f[None],'x_length':np.array([f.shape[0]],np.int32),'language':np.array([int(meta['lang_zh'])],np.int32),'text_norm':np.array([int(meta['without_itn'])],np.int32)})[0][0]
    ids=lg.argmax(-1)
    res=[];prev=-1
    for t,i in enumerate(ids):
        if t<4: prev=i; continue
        if i!=prev and i!=0:
            res.append((toks.get(int(i),''),(t-4)*0.06))
        prev=i
    return res
if __name__=='__main__':
    x=load(sys.argv[1]); out=[]
    # chunk on silences: energy based, max 25s
    sr=16000; hop=160; e=np.array([np.sqrt(np.mean((x[i:i+hop]/32768)**2)) for i in range(0,len(x)-hop,hop)])
    edb=20*np.log10(e+1e-9); thr=np.percentile(edb,20)+6
    sil=edb<thr
    cuts=[0]; last=0
    for i in range(len(sil)):
        t=i*0.01
        if t-last>8 and sil[i] and (i+20<len(sil) and sil[i:i+20].mean()>0.7):
            cuts.append(i*hop+10*hop); last=t
    cuts.append(len(x))
    for a,b in zip(cuts[:-1],cuts[1:]):
        r=recog(x[a:b])
        for tk,t in r: out.append((tk,round(a/sr+t,2)))
    json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
    print(''.join(tk for tk,_ in out))
