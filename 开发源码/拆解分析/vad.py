import json,numpy as np,wave,sys
def readwav(p):
    w=wave.open(p); sr=w.getframerate(); n=w.getnframes(); ch=w.getnchannels(); sw=w.getsampwidth()
    x=np.frombuffer(w.readframes(n),np.int16).astype(np.float32)/32768
    return x.reshape(-1,ch).mean(1),sr
