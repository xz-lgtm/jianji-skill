"""Step 4 — render frames.  python3 render.py <project_dir> range <a> <b> <out.mp4>
                            python3 render.py <project_dir> still <t1> <t2> ...   (jpgs into work/stills)
Use run_render.py to render the whole video in parallel chunks on the Mac."""
import os, sys, json, math, subprocess, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S
from textfx import (Layer, raster, fit, natural_w, line_pitch, skew, over_rgba, with_shadow, place, comp, tform,
                    char_columns, font, ink_ratio, hx)

W, H, FPS = S.W, S.H, S.FPS
P = os.path.abspath(sys.argv[1]); WK = os.path.join(P, 'work')
E = json.load(open(os.path.join(WK, 'edl.json')))
LY = E['layout']; G = S.GEO; SH_ = S.SHADOW; C = S.C; A_ = S.ANIM
SUB_CY, DY_SUB, DY_BIG, DY_EMPH, DY_Q = LY['SUB_CY'], LY['DY_SUB'], LY['DY_BIG'], LY['DY_EMPH'], LY['DY_Q']
FA, FZ, FS, FQ = S.FONT['aa'], S.FONT['fz'], S.FONT['sm'], S.FONT['q']

# ---------------------------------------------------------------- static layers
def title_layer():
    g = G['title']; lines = E['title']
    can = np.zeros((380, W, 4), np.uint8)
    def put(a, x, y):
        h, w = a.shape[:2]; x = max(0, min(W - w, x)); can[y:y + h, x:x + w] = over_rgba(can[y:y + h, x:x + w], a)
    a1 = line_pitch([tuple(s) for s in lines[0]], FA, g['glyph_h'][0], g['pitch'], g['max_w'])
    # reference: line 1 starts at x=132 when it is 9 chars wide; otherwise centre it
    put(a1, g['x1'] if abs(a1.shape[1] - 827) < 40 else 540 - a1.shape[1] // 2, g['top'][0])
    if len(lines) > 1:
        a2 = line_pitch([tuple(s) for s in lines[1]], FA, g['glyph_h'][1], g['pitch'], g['max_w'])
        put(a2, 540 - a2.shape[1] // 2, g['top'][1])
    c, pad = with_shadow(can, SH_['title'])
    return Layer(c.astype(np.float32), -pad, -pad)

_sub = {}
def sub_layer(text):
    if text not in _sub:
        g = G['sub']; a = line_pitch([(text, C['white'])], FA, g['glyph_h'], g['pitch'], g['max_w'])
        a, pad = with_shadow(a, SH_['sub']); h, w = a.shape[:2]
        _sub[text] = Layer(a.astype(np.float32), 540 - w // 2, SUB_CY - h // 2)
    return _sub[text]

def tag_layer(text, cy, tcol):
    g = G['tag']; w = int(round(max(200, g['per_char'] * len(text)))); h = g['h']
    from PIL import Image, ImageDraw
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); ImageDraw.Draw(im).rounded_rectangle([0, 0, w - 1, h - 1], radius=g['rad'], fill=C['tag_bg'] + (255,))
    a = np.array(im); tw_, th_ = int(round(w * g['text_w'])), int(round(h * g['text_h']))
    t = fit([(text, tcol)], FS, (0, 0, tw_, th_)); th, tw = t.shape[:2]; oy, ox = (h - th) // 2, (w - tw) // 2
    a[oy:oy + th, ox:ox + tw] = over_rgba(a[oy:oy + th, ox:ox + tw], t)
    a, pad = with_shadow(a, SH_['tag'])
    return Layer(a.astype(np.float32), 540 - w // 2 - pad, int(cy - h / 2) - pad)

def big_red(text):
    g = G['big_red']; w = min(1040, g['per_char'] * len(text)); x0 = int(round(g['cx'] - w / 2)); y0 = g['top'] + DY_BIG
    a = fit([(text, C['red'])], FZ, (x0, y0, int(x0 + w), y0 + g['h'])); a, pad = with_shadow(a, SH_['big_red'])
    return place(a, pad, x0, y0)

def gold_italic(text):
    g = G['gold']; w = min(1040, g['per_char'] * len(text)); x0 = int(round(g['cx'] - w / 2)); y0 = g['top'] + DY_BIG
    a = fit([(text, C['gold'])], FZ, (0, 0, int(w * g['squeeze']), g['h'])); a = skew(a, g['skew'])
    a = cv2.resize(a, (int(w), g['h']), interpolation=cv2.INTER_AREA); a, pad = with_shadow(a, SH_['gold'])
    return place(a, pad + 4, x0, y0)

def number_pop(text):
    g = G['number']; sample = ''.join(c for c in text if ord(c) > 0x2E80) or text
    w = natural_w([(text, C['num'])], FA, g['h'], sample) * g['squeeze']; x0 = int(round(540 - w / 2)); y0 = SUB_CY - 51
    a = fit([(text, C['num'])], FA, (x0, y0, int(x0 + w), y0 + g['h']), sample=sample); a, pad = with_shadow(a, SH_['number'])
    return place(a, pad, x0, y0)

def qmark():
    x0, y0, x1, y1 = G['qmark']['box']; a = fit([('?', C['qmark'])], FQ, (x0, y0 + DY_Q, x1, y1 + DY_Q))
    return place(a, 0, x0, y0 + DY_Q)

def emph(text, col, g, dy):
    full = line_pitch([(text, col)], FA, g['glyph_h'], g['pitch'], 1000)
    fa, pad = with_shadow(full, SH_['emph']); h, w = fa.shape[:2]
    return Layer(fa.astype(np.float32), 540 - w // 2, g['cy'] + dy - h // 2), full.shape[1], pad

def chapter(text):
    g = G['chapter']; w = min(g['max_w'], natural_w([(text, C['white'])], FZ, g['h']) * g['squeeze'])
    x0 = int(round(g['cx'] - w / 2)); a = fit([(text, C['white'])], FZ, (x0, g['top'], int(x0 + w), g['top'] + g['h']))
    a, pad = with_shadow(a, SH_['chapter']); return place(a, pad, x0, g['top'])

def pop_word(text, slot, nslots):
    g = G['pop']; h = g['h']; w = natural_w([(text, C['pop'])], FZ, h) * g['squeeze']; y0 = g['top'] + DY_SUB
    if nslots == 2: x0 = g['left_x'] if slot == 0 else g['right_x1'] - w
    else: x0 = (slot + 0.5) * W / nslots - w / 2
    x0 = int(round(x0)); a = fit([(text, C['pop'])], FZ, (x0, y0, int(x0 + w), y0 + h)); a, pad = with_shadow(a, SH_['pop'])
    return place(a, pad, x0, y0), (x0, y0, int(x0 + w), y0 + h)

def tw_schedule(n, base):
    if n == len(base): return list(base)
    return [round(i / 20.0 + 0.1 * (i // 4), 3) for i in range(n)]   # ~20 chars/s, small pause every 4 chars

def typewriter_layers(lines):
    g = G['typew']; out = []; t_end = 0
    for li, segs in enumerate(lines[:2]):
        cy = g['cy'][li] + DY_SUB; txt = ''.join(t for t, _ in segs); cols = []
        for t, c in segs: cols += [c] * len(t)
        size = g['glyph_h'] / ink_ratio(FS, txt); f = font(FS, size); pitch = g['pitch'][li]
        if (len(txt) - 1) * pitch + g['glyph_h'] > 1000: pitch = (1000 - g['glyph_h']) / (len(txt) - 1)
        tr = pitch - f.getlength('国'); total = sum(f.getlength(ch) + tr for ch in txt) - tr; x = 540 - total / 2
        chars = []
        for ch, col in zip(txt, cols):
            a = raster([(ch, col)], FS, size); a, pad = with_shadow(a, SH_['typew']); bb = f.getbbox(ch)
            ytop = cy - size * 0.47 + (bb[1] - f.getbbox('国')[1])
            chars.append(Layer(a.astype(np.float32), x + bb[0] - pad, ytop - pad)); x += f.getlength(ch) + tr
        base = S.TW_L1 if li == 0 else S.TW_L2
        sched = tw_schedule(len(txt), base)
        if li == 1 and len(txt) != len(base): sched = [s + t_end + 0.07 for s in sched]
        t_end = max(sched); out.append((chars, cy, sched))
    q = raster([('"', C['quote'])], FS, g['quote_size'])
    return out, Layer(q.astype(np.float32), g['q1'][0], g['q1'][1] + DY_SUB), Layer(q.astype(np.float32), g['q2'][0], g['q2'][1] + DY_SUB), t_end

# ---------------------------------------------------------------- AI label (kept, redrawn statically)
WM = None
wa = os.path.join(WK, 'wm_alpha.npy')
if E.get('label') and E['label'].get('box') and os.path.exists(wa):
    WM_A = np.load(wa).astype(np.float32); WM_X, WM_Y = E['label']['box'][:2]
    WM_M = cv2.dilate((WM_A > 0.04).astype(np.uint8), np.ones((3, 3), np.uint8))
    a = np.zeros(WM_A.shape + (4,), np.float32); a[..., :3] = C['ai_label']; a[..., 3] = WM_A * 255
    WM = Layer(a, WM_X, WM_Y)
def unwatermark(fr):
    if WM is None: return fr
    fr = fr.copy(); h, w = WM_A.shape
    fr[WM_Y:WM_Y + h, WM_X:WM_X + w] = cv2.inpaint(fr[WM_Y:WM_Y + h, WM_X:WM_X + w], WM_M, 3, cv2.INPAINT_TELEA)
    return fr

# ---------------------------------------------------------------- B-roll look + transitions
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
BL = S.BROLL_LOOK
VIG = (1 - BL['vig_strength'] * smooth(BL['vig_inner'], 1.41, rr))[..., None].astype(np.float32)
BLW = np.clip(smooth(*BL['blur_r'], rr) + BL['bottom'] * smooth(H * 5 / 6 - 120, H, yy), 0, 1)[..., None].astype(np.float32)
del yy, xx, rr
def broll_look(fr):
    s = cv2.resize(fr, (270, 480), interpolation=cv2.INTER_AREA).astype(np.float32); acc = np.zeros_like(s)
    for k in range(7):
        sc = 1 + 0.018 * k; acc += cv2.warpAffine(s, np.float32([[sc, 0, (1 - sc) * 135], [0, sc, (1 - sc) * 240]]), (270, 480), borderMode=cv2.BORDER_REFLECT)
    bl = cv2.resize(cv2.GaussianBlur(acc / 7, (0, 0), 2.0), (W, H), interpolation=cv2.INTER_LINEAR)
    return (fr.astype(np.float32) * (1 - BLW) + bl * BLW) * VIG
def vblur(fr, L):
    if L < 2: return fr
    s = cv2.resize(fr, (W // 2, H // 2)); L = int(L)
    s = cv2.blur(s, (1, max(2, L // 2)), borderType=cv2.BORDER_REFLECT); s = cv2.blur(s, (1, max(2, L // 4)), borderType=cv2.BORDER_REFLECT)
    return cv2.resize(s, (W, H))

class Reader:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path); self.cur = -1; self.last = None; self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    def get(self, idx):
        idx = max(0, min(idx, self.n - 1))
        if idx == self.cur: return self.last
        if idx < self.cur or idx > self.cur + 40: self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx); self.cur = idx - 1
        while self.cur < idx - 1: self.cap.grab(); self.cur += 1
        ok, f = self.cap.read()
        if ok: self.last = f; self.cur = idx
        return self.last
RAW = Reader(E['raw']); CL = {}
def clip(name):
    if name not in CL: CL[name] = Reader(os.path.join(E['broll_dir'], name + '.mp4'))
    return CL[name]
AX, AY = LY['anchor']
def zoom_at(sh, t):
    kf = sh['zoom']
    if t <= kf[0][0]: return kf[0][1]
    for (a0, z0), (a1, z1) in zip(kf, kf[1:]):
        if a0 <= t <= a1: return z0 + (z1 - z0) * (t - a0) / max(1e-6, a1 - a0)
    return kf[-1][1]
def aroll_frame(sh, t):
    ts = next((L['src'][0] + t - L['new'][0] for L in E['intervals'] if L['new'][0] - 1e-6 <= t < L['new'][1]), E['intervals'][-1]['src'][1] - 0.01)
    fr = unwatermark(RAW.get(int(math.floor(ts * E['raw_fps'] + 1e-6)))); s = zoom_at(sh, t)
    if abs(s - 1) > 1e-4:
        fr = cv2.warpAffine(fr, np.float32([[s, 0, AX * (1 - s)], [0, s, AY * (1 - s)]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return fr.astype(np.float32)
def broll_frame(sh, t):
    fr = clip(sh['clip']).get(int(round((t - sh['t0'] + sh['clip_in']) * FPS))).astype(np.float32)
    dt = t - sh['t0']; tin = sh['tin']; n = int(round(sh['tin_dur'] * FPS)); kf = int(round(dt * FPS)); bz = sh.get('bzoom')
    if bz:
        p = min(1.0, max(0.0, dt / max(1e-6, sh['t1'] - sh['t0'])))
        if bz[2] == 'easeout': p = 1 - (1 - min(1.0, dt / 0.6)) ** 2
        s = bz[0] + (bz[1] - bz[0]) * p
        if abs(s - 1) > 1e-4: fr = cv2.warpAffine(fr, np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    T_ = S.TRANS
    if tin == 'blurflash' and kf < 3: fr = vblur(fr, T_['blurflash']['L'][kf]) * T_['blurflash']['gain'][kf]
    elif tin == 'vblur' and kf < n: fr = vblur(fr, T_['vblur']['L'][min(kf, len(T_['vblur']['L']) - 1)])
    elif tin == 'flash' and kf < n:
        a = T_['flash']['A'][min(kf, 11)]; fr = vblur(fr, T_['flash']['L'][min(kf, 11)]) * (1 - a) + 255 * a
    return broll_look(np.clip(fr, 0, 255))
def shot_frame(si, t):
    sh = E['shots'][si]; return aroll_frame(sh, t) if sh['type'] == 'A' else broll_frame(sh, t)

# ---------------------------------------------------------------- overlays
TITLE = title_layer(); EVL = []
for e in E['events']:
    k = e['kind']; d = dict(e)
    if k == 'big_red': d['L'] = big_red(e['text'])
    elif k == 'tag_red': d['L'] = tag_layer(e['text'], G['tag']['cy_red'] + DY_BIG, C['tag_red'])
    elif k == 'gold_italic': d['L'] = gold_italic(e['text'])
    elif k == 'tag_dark': d['L'] = tag_layer(e['text'], G['tag']['cy_dark'] + DY_BIG, C['tag_dark'])
    elif k == 'number_pop': d['L'] = number_pop(e['text'])
    elif k == 'qmark': d['L'] = qmark()
    elif k == 'emph1': d['L'], _, _ = emph(e['text'], C['emph1'], G['emph1'], DY_EMPH)
    elif k == 'emph2':
        d['L'], inkw, pad = emph(e['text'], C['emph2'], G['emph2'], DY_EMPH); n = len(e['text'])
        pitch = G['emph2']['pitch']
        if n > 1 and (n - 1) * pitch + G['emph2']['glyph_h'] > 1000: pitch = (1000 - G['emph2']['glyph_h']) / (n - 1)
        d['chars'] = [Layer(c, d['L'].x, d['L'].y) for c in char_columns(d['L'].img, n, pitch, pad)]
    elif k == 'chapter': d['L'] = chapter(e['text'])
    elif k == 'pop_word':
        d['L'], box = pop_word(e['text'], e['slot'], e['nslots'])
        if e['mode'] == 'perchar':
            n = len(e['text']); cw = (box[2] - box[0]) / n; d['parts'] = []
            for i in range(n):
                sub = d['L'].img.copy(); m = np.zeros(sub.shape[:2], np.float32)
                c0 = int(box[0] + i * cw - d['L'].x - 3) if i else 0; c1 = int(box[0] + (i + 1) * cw - d['L'].x + 3) if i < n - 1 else sub.shape[1]
                m[:, max(0, c0):c1] = 1; sub[..., 3] *= m; d['parts'].append(sub)
            d['starts'] = [0 if (i == 0 or i == n - 1) else 2 for i in range(n)]
    elif k == 'typewriter': d['tw'], d['q1'], d['q2'], d['t_end'] = typewriter_layers(e['lines'])
    EVL.append(d)
ORDER = ['qmark', 'big_red', 'gold_italic', 'number_pop', 'chapter', 'typewriter', 'emph1', 'emph2', 'pop_word', 'SUB', 'tag_red', 'tag_dark']
def ease_out(p): return 1 - (1 - p) ** 3

def draw_event(fr, d, t):
    k = d['kind']; L = d.get('L'); dt = t - d['t0']; kf = int(math.floor(dt * FPS + 1e-6))
    if k == 'qmark': comp(fr, L, G['qmark']['op'])
    elif k == 'big_red':
        n = A_['big_red_in']
        if kf < n:
            p = (kf + 1) / n; comp(fr, L, min(1, 0.4 + p), img=tform(L.img, 1.0, mblur_x=A_['big_red_mblur'] * (1 - p) + 1), x=L.x + A_['big_red_dx'] * (1 - p))
        else: comp(fr, L)
    elif k == 'tag_red':
        q = ease_out(min(1, (kf + 1) / A_['tag_red_in'])); comp(fr, L, q, y=L.y - A_['tag_red_dy'] * (1 - q))
    elif k == 'gold_italic':
        op = G['gold']['dim'] if t >= d['dim_at'] else 1.0; NF = A_['gold_frames']
        if kf < NF:
            p = kf / NF; pn = (kf + 1) / NF; TT = A_['gold_turn']
            rem = TT * (1 - p) ** 2; speed = rem - TT * (1 - pn) ** 2; fade = min(1.0, 0.45 + 0.14 * kf)
            Rr = A_['gold_radius']; h0 = L.img.shape[0]
            for i in range(5):
                th = rem - i * 90
                if abs(th) >= 88: continue
                c = math.cos(math.radians(th)); cyc = L.y + h0 / 2 - Rr * math.sin(math.radians(th))
                img = cv2.resize(L.img, (L.img.shape[1], max(2, int(h0 * max(0.05, c)))), interpolation=cv2.INTER_AREA)
                mb = speed * math.pi / 180 * Rr * c * A_['gold_mblur']
                if mb > 2: img = tform(img, 1.0, mblur_y=mb)
                comp(fr, L, op * fade * (c ** 0.8), img=img, y=cyc - img.shape[0] / 2)
        else: comp(fr, L, op)
    elif k == 'tag_dark':
        s0, nn = A_['tag_dark_scale']; s = s0 + (1 - s0) * min(1, kf / nn)
        comp(fr, L, 0.5 if kf == 0 else 1.0, img=tform(L.img, s) if kf <= nn else None)
    elif k == 'number_pop':
        q = ease_out(min(1, (kf + 1) / A_['number_in'])); comp(fr, L, q, y=L.y - A_['number_dy'] * (1 - q))
    elif k == 'chapter':
        op = 1.0; kf -= A_['chapter_delay']
        if kf < 0: return
        off = A_['chapter_off'][kf] if kf < len(A_['chapter_off']) else 0
        if d.get('fade_out'):
            fe = d['t1'] - A_['chapter_fade_out_end']; fs = fe - d['fade_out']
            if t >= fe: return
            if t > fs: op = (fe - t) / (fe - fs)
        comp(fr, L, op, y=L.y + off, clip_ymax=G['chapter']['clip_y'])
    elif k == 'typewriter':
        comp(fr, d['q1'], 0.9); comp(fr, d['q2'], 0.9); last = None
        for chars, cy, sched in d['tw']:
            for c, ts in zip(chars, sched):
                if dt >= ts - 1e-6: comp(fr, c); last = (c, cy)
        cw, chh = G['typew']['cursor']
        if dt < d['t_end'] + G['typew']['cursor_hold'] and last is not None:
            c, cy = last; cx = c.x + c.img.shape[1] - 4
            cv2.rectangle(fr, (int(cx), int(cy - chh / 2 + 1)), (int(cx + cw), int(cy + chh / 2 + 1)), (255, 255, 255), -1)
    elif k == 'emph1': comp(fr, L, min(1, (kf + 1) / A_['emph1_fade']))
    elif k == 'emph2':
        n = len(d['chars']); sched = [j + max(0, j - (n - 4)) * 0.8 for j in range(n)]
        for j, c in enumerate(reversed(d['chars'])):
            if kf >= sched[j]: comp(fr, c, min(1, (kf - sched[j] + 1) / 2))
    elif k == 'pop_word':
        sc = lambda f_: A_['pop_scale'][f_] if f_ < len(A_['pop_scale']) else 1.0
        if d['mode'] == 'whole': comp(fr, L, 1.0, img=tform(L.img, sc(kf)) if kf < 5 else None)
        else:
            for i, part in enumerate(d['parts']):
                f_ = kf - d['starts'][i]
                if f_ >= 0: comp(fr, L, 1.0, img=tform(part, sc(f_)) if f_ < 5 else part)

COVER = None
def build_cover():
    import onnxruntime as ort
    cv_ = E['cover']; cl = LY['cover']; cg = G['cover']
    src = unwatermark(RAW.get(int(cl['src'] * E['raw_fps'])))
    sess = ort.InferenceSession(os.path.join(S.KIT, 'models/pphumanseg.onnx'), providers=['CPUExecutionProvider'])
    x = (cv2.resize(src, (192, 192))[..., ::-1].astype(np.float32) / 255 - 0.5) / 0.5
    o = sess.run(None, {'x': x.transpose(2, 0, 1)[None]})[0][0]
    m = o[1] if o.max() <= 1.0001 and o.min() >= 0 else np.exp(o[1]) / (np.exp(o[0]) + np.exp(o[1]))
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(np.clip((m - 0.5) * 4 + 0.5, 0, 1), (0, 0), 3)[..., None]
    fr = src.astype(np.float32)
    bw = min(1040, cg['big_w_per_char'] * len(cv_['big'])); bx = int(round(cg['cx'] - bw / 2))
    big = fit([(cv_['big'], C['cover_big'])], FA, (bx, cl['big_top'], int(bx + bw), cl['big_top'] + cg['big_h']))
    big, pad = with_shadow(big, SH_['cover_big']); bg = fr.copy(); comp(bg, place(big, pad, bx, cl['big_top']))
    fr = bg * (1 - m) + fr * m                       # presenter stays in front of the big word
    for segs, top, h in [(cv_['lines'][0], cl['l1_top'], cg['l1_h']), (cv_['lines'][1], cl['l2_top'], cg['l2_h'])]:
        segs = [tuple(s) for s in segs]; w = natural_w(segs, FA, h); x0 = int(round(cg['cx'] - w / 2))
        a = fit(segs, FA, (x0, top, int(x0 + w), top + h)); a, pad = with_shadow(a, SH_['cover_lines']); comp(fr, place(a, pad, x0, top))
    return fr

def render_frame(fi):
    global COVER
    t = fi / FPS
    if t < E['T0'] - 1e-6:
        if COVER is None: COVER = build_cover()
        fr = COVER.copy()
        if WM: comp(fr, WM)
        return fr
    shots = E['shots']; si = max(i for i, s in enumerate(shots) if s['t0'] <= t + 1e-6); sh = shots[si]
    fr = shot_frame(si, t)
    if sh['type'] == 'B' and sh['tin'] == 'dissolve':
        n = int(round(sh['tin_dur'] * FPS)); kf = int(round((t - sh['t0']) * FPS))
        if kf < n: a = (kf + 1) / (n + 1); fr = shot_frame(si - 1, t) * (1 - a) + fr * a
    for kind in ORDER:
        if kind == 'SUB':
            for s in E['subs']:
                if s['t0'] - 1e-6 <= t < s['t1']: comp(fr, sub_layer(s['text']))
            continue
        for d in EVL:
            if d['kind'] == kind and d['t0'] - 1e-6 <= t < d['t1']: draw_event(fr, d, t)
    nf = E['nframes']
    if fi >= nf - A_['end_fade']: fr *= max(0.0, (nf - 1 - fi) / A_['end_fade'])
    if sh['type'] == 'A': comp(fr, TITLE)
    if WM: comp(fr, WM)
    return fr

if __name__ == '__main__':
    mode = sys.argv[2]
    if mode == 'still':
        od = os.path.join(WK, 'stills'); os.makedirs(od, exist_ok=True)
        for tt in sys.argv[3:]:
            cv2.imwrite(os.path.join(od, f'still_{float(tt):06.2f}.jpg'), np.clip(render_frame(int(round(float(tt) * FPS))), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif mode == 'range':
        a, b, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; tmp = out + '.tmp.mp4'
        p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                              '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-g', '60', tmp], stdin=subprocess.PIPE)
        T = time.time()
        for fi in range(a, b): p.stdin.write(np.clip(render_frame(fi), 0, 255).astype(np.uint8).tobytes())
        p.stdin.close(); p.wait(); os.replace(tmp, out); print(f'chunk {a}-{b} {time.time() - T:.1f}s', flush=True)
