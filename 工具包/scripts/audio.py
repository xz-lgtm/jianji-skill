"""Step 5 — sound: cut voice on the edit points, process it like the reference, add BGM + SFX, master to -9 LUFS.
Usage: python3 audio.py <project_dir>   -> work/a_final.wav"""
import os, sys, json, subprocess, re, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S
P = os.path.abspath(sys.argv[1]); WK = os.path.join(P, 'work'); E = json.load(open(os.path.join(WK, 'edl.json')))
SR = 48000; N = int(round(E['total'] * SR)) + SR // 10
def dec(path, extra=[]):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', path] + extra + ['-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.float32).reshape(-1, 2).copy()
def wav_write(p, x):
    y = (np.clip(x, -1, 1) * 32767).astype(np.int16); w = wave.open(p, 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes()); w.close()
def ff(i, o, af): subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', i, '-af', af, '-ar', str(SR), '-ac', '2', '-c:a', 'pcm_s16le', o], check=True)
def lufs(p):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', p, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    return float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r)[-1]), float(re.findall(r'Peak:\s+(-?[\d.]+) dBFS', r)[-1])
w_ = lambda n: os.path.join(WK, n)
# 1. voice cut exactly on the picture edit points (4 ms ramps)
raw = dec(E['raw']); voice = np.zeros((N, 2), np.float32); fd = int(0.004 * SR); ramp = np.linspace(0, 1, fd)[:, None]
for L in E['intervals']:
    s0, s1 = L['src']; n0 = int(round(L['new'][0] * SR)); seg = raw[int(round(s0 * SR)):int(round(s1 * SR))].copy()
    seg[:fd] *= ramp; seg[-fd:] *= ramp[::-1]; n = max(0, min(len(seg), N - n0)); voice[n0:n0 + n] += seg[:n]
wav_write(w_('a_voice_edit.wav'), voice)
ff(w_('a_voice_edit.wav'), w_('a_voice_proc.wav'), S.AUDIO['voice_chain'])
v = dec(w_('a_voice_proc.wav'))[:N]; v = np.pad(v, ((0, N - len(v)), (0, 0)))
# 2. BGM: soft piano, pitch-shifted to the reference key, ~20 dB under the voice, hard cut at the end
bgm = E.get('bgm') or S.AUDIO['bgm']; semi = E.get('bgm_semitones', S.AUDIO['bgm_semitones'])
bg = dec(bgm, ['-af', f'asetrate={SR}*{2 ** (semi / 12):.6f},aresample={SR}'])
st = int(np.argmax(np.abs(bg).mean(1) > 0.01)); bg = bg[st:]
while len(bg) < N: bg = np.concatenate([bg, bg])
bg = bg[:N]; vr = np.sqrt((v[v.any(1)] ** 2).mean()); br = np.sqrt((bg ** 2).mean())
bg *= (vr * 10 ** (-S.AUDIO['bgm_under_voice_db'] / 20)) / br; nf = int(0.15 * SR); bg[:nf] *= np.linspace(0, 1, nf)[:, None]
# 3. SFX on their action points (aligned on onset or peak, explicit sample-peak level)
def onset_peak(x):
    h = 240; e = np.array([(x[i:i + h] ** 2).mean() for i in range(0, len(x) - h, h)]) + 1e-12; db = 10 * np.log10(e)
    return int(np.argmax(db > db.max() - 30)) * h, int(np.argmax(db)) * h
sfx = np.zeros((N, 2), np.float32)
for s in E['sfx']:
    fn = s['file']
    if fn.startswith('ROLL:'):
        c = dec(fn[5:]); on, _ = onset_peak(c.mean(1)); c = c[on:on + int(0.06 * SR)]
        x = np.zeros((int(0.065 * SR) * 10 + len(c), 2), np.float32)
        for i in range(10): n0 = int(i * 0.065 * SR); x[n0:n0 + len(c)] += c * (1.0 - 0.04 * i)
        off = 0
    else:
        x = dec(fn); on, pk = onset_peak(x.mean(1)); off = on if s['align'] == 'onset' else pk
    x = x * (10 ** (s['peak_db'] / 20) / (np.abs(x).max() + 1e-9)); n0 = int(round(s['t'] * SR)) - off
    if n0 < 0: x = x[-n0:]; n0 = 0
    n = min(len(x), N - n0); sfx[n0:n0 + n] += x[:n]
mix = (v + bg + sfx)[:int(round(E['total'] * SR))]
wav_write(w_('a_mix_pre.wav'), mix * 0.9)
ff(w_('a_mix_pre.wav'), w_('a_mix_lim.wav'), 'alimiter=limit=0.89:attack=3:release=40:level=false')
I, Pk = lufs(w_('a_mix_lim.wav'))
ff(w_('a_mix_lim.wav'), w_('a_final.wav'), f'volume={S.AUDIO["final_lufs"] - I:.2f}dB,alimiter=limit=0.92:attack=2:release=50:level=false')
print('audio done', lufs(w_('a_final.wav')))
