"""Step 1 — analyse the raw presenter video.
Usage: python3 analyze.py <project_dir> [--no-asr]
Reads <project_dir>/plan.json (needs "raw"). Writes into <project_dir>/work/:
  info.json        fps / frames / duration of the raw
  voice48.wav      mono 48 kHz audio (for VAD)
  db10ms.npy       10 ms energy envelope
  segs.json        speech segments (breaths removed) in raw seconds
  faces.json       YuNet face box + landmarks every 5 raw frames (layout + zoom safety)
  asr_tokens.json  per-character timestamps (SenseVoice) unless already present / --no-asr
  wm_alpha.npy     alpha of a static AI label to keep (only if plan.label.box is given)
"""
import os, sys, json, subprocess, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

P = os.path.abspath(sys.argv[1]); WK = os.path.join(P, 'work'); os.makedirs(WK, exist_ok=True)
plan = json.load(open(os.path.join(P, 'plan.json')))
RAW = S.resolve(plan['raw'], P)
T = time.time()

# --- info
pr = subprocess.run(['ffprobe', '-v', 'quiet', '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate,nb_frames,width,height:format=duration',
                     '-of', 'json', RAW], capture_output=True, text=True).stdout
j = json.loads(pr); st = j['streams'][0]; num, den = st['r_frame_rate'].split('/')
info = dict(fps=float(num) / float(den), w=st['width'], h=st['height'], dur=float(j['format']['duration']))
json.dump(info, open(os.path.join(WK, 'info.json'), 'w'))
assert (info['w'], info['h']) == (S.W, S.H), 'raw must be 1080x1920 portrait (crop/scale it first)'

# --- audio + VAD
wav = os.path.join(WK, 'voice48.wav')
if not os.path.exists(wav):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', RAW, '-vn', '-ac', '1', '-ar', '48000', wav], check=True)
b = subprocess.run(['ffmpeg', '-v', 'error', '-i', wav, '-f', 'f32le', '-'], capture_output=True).stdout
x = np.frombuffer(b, np.float32); hop = 480
fr = x[:len(x) // hop * hop].reshape(-1, hop); db = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
np.save(os.path.join(WK, 'db10ms.npy'), db)
act = db > S.VAD_DB; segs = []; i = 0; n = len(act)
while i < n:
    if act[i]:
        k = i
        while k < n and act[k]: k += 1
        segs.append([i, k]); i = k
    else: i += 1
m = []
for s in segs:
    if m and s[0] - m[-1][1] < int(S.VAD_MERGE * 100): m[-1][1] = s[1]
    else: m.append(s)
m = [s for s in m if s[1] - s[0] >= 3]
out = []
for s0, s1 in m:
    k = 0
    while s1 < n and db[s1] > S.TAIL_DB and k < int(S.TAIL_MAX * 100): s1 += 1; k += 1
    k = 0
    while s0 > 0 and db[s0 - 1] > S.HEAD_DB and k < int(S.HEAD_MAX * 100): s0 -= 1; k += 1
    out.append([s0 / 100, s1 / 100])
merged = []
for s, e in out:
    if merged and s <= merged[-1][1] + 0.01: merged[-1][1] = max(merged[-1][1], e)
    else: merged.append([s, e])
json.dump(merged, open(os.path.join(WK, 'segs.json'), 'w'))
print('segments', len(merged), 'speech', round(sum(e - s for s, e in merged), 2), 's', flush=True)

# --- faces
fj = os.path.join(WK, 'faces.json')
if not os.path.exists(fj):
    det = cv2.FaceDetectorYN.create(os.path.join(S.KIT, 'models/yunet.onnx'), '', (540, 960), 0.7)
    cap = cv2.VideoCapture(RAW); nfr = int(cap.get(7)); faces = {}
    k = 0
    while True:
        ok = cap.grab()
        if not ok: break
        if k % 5 == 0:
            ok, f = cap.retrieve()
            _, fa = det.detect(cv2.resize(f, (540, 960)))
            if fa is not None:
                a = fa[0] * 2; xx, yy, ww, hh = a[:4]; lm = a[4:14].reshape(5, 2)
                faces[k] = dict(top=float(yy), bot=float(yy + hh), cx=float(xx + ww / 2), eye=float(lm[:2, 1].mean()), mouth=float(lm[3:5, 1].mean()))
        k += 1
    json.dump(faces, open(fj, 'w'))
    print('faces', len(faces), flush=True)

# --- AI label (keep it, but re-draw it statically so zooms never crop it)
lab = plan.get('label')
if lab and lab.get('box'):
    x0, y0, x1, y1 = lab['box']
    cap = cv2.VideoCapture(RAW); nfr = int(cap.get(7)); st_ = []
    for k in range(0, nfr, max(1, nfr // 100)):
        cap.set(1, k); ok, f = cap.read()
        if ok: st_.append(cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    med = np.median(np.array(st_).astype(np.float32), 0)
    bg = cv2.medianBlur(med.astype(np.uint8), 15).astype(np.float32)
    a = np.clip((med - bg) / (S.C['ai_label'] - bg), 0, 1); a[a < 0.06] = 0
    np.save(os.path.join(WK, 'wm_alpha.npy'), a)
    print('label alpha px', int((a > 0.2).sum()), flush=True)

# --- ASR
tj = os.path.join(WK, 'asr_tokens.json')
if '--no-asr' not in sys.argv and not os.path.exists(tj):
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'asr.py'), RAW, tj], check=True)
print('analyze done', round(time.time() - T, 1), 's')
