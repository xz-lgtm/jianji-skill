import json, subprocess, numpy as np, wave, re
SR = 48000
E = json.load(open('edl.json'))
N = int(round(E['total'] * SR)) + SR // 10

def dec(path, extra=[]):
    c = ['ffmpeg', '-v', 'error', '-i', path] + extra + ['-ac', '2', '-ar', str(SR), '-f', 'f32le', '-']
    b = subprocess.run(c, capture_output=True).stdout
    return np.frombuffer(b, np.float32).reshape(-1, 2).copy()

def wav_write(p, x):
    y = np.clip(x, -1, 1)
    y = (y * 32767).astype(np.int16)
    w = wave.open(p, 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes()); w.close()

def ff(inp, out, af):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', inp, '-af', af, '-ar', str(SR), '-ac', '2', '-c:a', 'pcm_s16le', out], check=True)

def lufs(path):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', path, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    I = float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r)[-1]); P = float(re.findall(r'Peak:\s+(-?[\d.]+) dBFS', r)[-1])
    return I, P

# 1. voice edit
raw = dec('raw.mp4')
voice = np.zeros((N, 2), np.float32)
fade = int(0.004 * SR)
for L in E['intervals']:
    s0, s1 = L['src']; n0 = int(round(L['new'][0] * SR))
    seg = raw[int(round(s0 * SR)):int(round(s1 * SR))].copy()
    ramp = np.linspace(0, 1, fade)[:, None]
    seg[:fade] *= ramp; seg[-fade:] *= ramp[::-1]
    voice[n0:n0 + len(seg)] += seg[:max(0, min(len(seg), N - n0))]
wav_write('a_voice_edit.wav', voice)
# 2. voice chain: low cut, gentle warmth, heavy compression, loudness
ff('a_voice_edit.wav', 'a_voice_proc.wav',
   'highpass=f=95:poles=2,equalizer=f=250:t=q:w=1:g=2,equalizer=f=3200:t=q:w=1.2:g=-3,'
   'acompressor=threshold=-24dB:ratio=5:attack=4:release=70:makeup=8dB:knee=4,'
   'loudnorm=I=-10:LRA=4:TP=-1.5')
v = dec('a_voice_proc.wav')[:N]
v = np.pad(v, ((0, N - len(v)), (0, 0)))
# 3. BGM: The Long Road, -2 semitones (A minor -> G minor), level ~20 dB under voice
bg = dec('bgm_src.mp3', ['-af', f'asetrate={SR}*0.890899,aresample={SR}'])
# skip leading silence
e = np.abs(bg).mean(1); st = int(np.argmax(e > 0.01))
bg = bg[st:]
if len(bg) < N:
    bg = np.concatenate([bg, bg[:N - len(bg)]])
bg = bg[:N]
vr = np.sqrt((v[v.any(1)] ** 2).mean()); br = np.sqrt((bg ** 2).mean())
g = (vr * 10 ** (-20 / 20)) / br
bg *= g
bg[:int(0.15 * SR)] *= np.linspace(0, 1, int(0.15 * SR))[:, None]
# 4. SFX (clean library clips, aligned on onset/peak, explicit peak level)
def mono(x): return x.mean(1)
def onset_peak(x):
    h = 240; e = np.array([(x[i:i + h] ** 2).mean() for i in range(0, len(x) - h, h)]) + 1e-12
    db = 10 * np.log10(e); pk = int(np.argmax(db)); on = int(np.argmax(db > db.max() - 30))
    return on * h, pk * h
sfx = np.zeros((N, 2), np.float32)
for s in E['sfx']:
    f = s['file']
    if f.startswith('ROLL:'):
        c = dec(f[5:]); on, _ = onset_peak(mono(c)); c = c[on:on + int(0.06 * SR)]
        x = np.zeros((int(0.065 * SR) * 10 + len(c), 2), np.float32)
        for i in range(10):
            g = 1.0 - 0.04 * i; n0 = int(i * 0.065 * SR); x[n0:n0 + len(c)] += c * g
        off = 0
    else:
        x = dec(f); on, pk = onset_peak(mono(x)); off = on if s['align'] == 'onset' else pk
    x = x * (10 ** (s['peak_db'] / 20) / (np.abs(x).max() + 1e-9))
    n0 = int(round(s['t'] * SR)) - off
    if n0 < 0: x = x[-n0:]; n0 = 0
    n = min(len(x), N - n0)
    sfx[n0:n0 + n] += x[:n]
wav_write('a_sfx.wav', sfx)
mix = v + bg + sfx
end = int(round(E['total'] * SR))
mix = mix[:end]
wav_write('a_mix_pre.wav', mix * 0.9)
ff('a_mix_pre.wav', 'a_mix_lim.wav', 'alimiter=limit=0.89:attack=3:release=40:level=false')
I, P = lufs('a_mix_lim.wav')
gain = -9.0 - I
ff('a_mix_lim.wav', 'a_final.wav', f'volume={gain:.2f}dB,alimiter=limit=0.92:attack=2:release=50:level=false')
print('pre I', I, 'P', P, '-> final', lufs('a_final.wav'), 'bgm gain dB', round(20 * np.log10(g), 1))
