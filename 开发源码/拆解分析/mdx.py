import numpy as np, onnxruntime as ort, sys
from scipy.io import wavfile
def hann(n): return (0.5-0.5*np.cos(2*np.pi*np.arange(n)/n)).astype(np.float32)  # periodic
def stft(x,n_fft,hop):
    # x: [C, N]; center=True reflect
    pad=n_fft//2; xp=np.pad(x,((0,0),(pad,pad)),mode='reflect'); w=hann(n_fft)
    T=1+(xp.shape[1]-n_fft)//hop
    idx=np.arange(n_fft)[None,:]+hop*np.arange(T)[:,None]
    fr=xp[:,idx]*w  # C,T,n_fft
    return np.fft.rfft(fr,axis=-1).transpose(0,2,1)  # C,F,T
def istft(S,n_fft,hop,length):
    C,F,T=S.shape; w=hann(n_fft)
    fr=np.fft.irfft(S.transpose(0,2,1),n=n_fft,axis=-1)*w  # C,T,n
    out=np.zeros((C,n_fft+hop*(T-1)),np.float32); ws=np.zeros(n_fft+hop*(T-1),np.float32)
    for t in range(T):
        out[:,t*hop:t*hop+n_fft]+=fr[:,t]; ws[t*hop:t*hop+n_fft]+=w*w
    out/=np.maximum(ws,1e-8); pad=n_fft//2
    return out[:,pad:pad+length]
def separate(mix, model, n_fft, dim_f=3072, dim_t=256, hop=1024):
    sess=ort.InferenceSession(model,providers=['CPUExecutionProvider'])
    chunk=hop*(dim_t-1); trim=n_fft//2; gen=chunk-2*trim
    N=mix.shape[1]; pad=gen-N%gen
    mp=np.concatenate([np.zeros((2,trim),np.float32),mix,np.zeros((2,pad),np.float32),np.zeros((2,trim),np.float32)],1)
    res=[]
    for i in range(0,N+pad,gen):
        w=mp[:,i:i+chunk]
        S=stft(w,n_fft,hop)  # 2,F,T
        Fb=S.shape[1]
        x=np.stack([S[0].real,S[0].imag,S[1].real,S[1].imag])[None,:,:dim_f,:].astype(np.float32)
        y=sess.run(None,{'input':x})[0][0]
        Y=np.zeros((2,Fb,S.shape[2]),np.complex64)
        Y[0,:dim_f]=y[0]+1j*y[1]; Y[1,:dim_f]=y[2]+1j*y[3]
        o=istft(Y,n_fft,hop,chunk)
        res.append(o[:,trim:-trim])
    return np.concatenate(res,1)[:,:N]
if __name__=='__main__':
    sr,x=wavfile.read(sys.argv[1]); x=(x.astype(np.float32)/32768).T
    y=separate(x,sys.argv[2],int(sys.argv[3]))
    wavfile.write(sys.argv[4],sr,(y.T*32767).clip(-32768,32767).astype(np.int16))
    r=x-y; wavfile.write(sys.argv[5],sr,(r.T*32767).clip(-32768,32767).astype(np.int16))
    print('done')
