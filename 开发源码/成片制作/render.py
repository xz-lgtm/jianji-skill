import cv2, numpy as np, json, sys, math, subprocess
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS = 1080, 1920, 30
E = json.load(open('/home/claude/proj/edl.json'))
FD = '/home/claude/fonts/'
F_AA = FD + 'AaYanSong.ttf'
F_FZ = FD + 'FZFengYaSong-B.ttf'
F_SM = FD + 'SmileySans-Oblique.ttf'
F_BLK = '/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc'
F_REG = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

# layout adapted to this close-up framing (face spans y~500-1400): lower text group moved below the chin
SUB_CY = 1480
DY_SUB = SUB_CY - 1347
DY_BIG = 230
DY_EMPH = 135
DY_Q = 330

# shadow styles measured from the reference (spread=dilate px, blur=gaussian sigma, off=(dx,dy), op=opacity)
STY = {
 'title':  dict(blur=5, off=(5, 5), op=0.90, grow=4),
 'sub':    dict(blur=3, off=(2, 2), op=0.90, grow=4),
 'cover_big': dict(blur=9, off=(20, 20), op=0.90, grow=4),
 'cover_lines': dict(blur=11, off=(7, 7), op=0.90, grow=6),
 'big_red': dict(blur=1, off=(0, 0), op=0.0, grow=0),
 'gold':   dict(blur=8, off=(9, 9), op=0.90, grow=9),
 'emph':   dict(blur=4, off=(4, 4), op=0.80, grow=4),
 'chapter': dict(blur=8, off=(9, 9), op=0.60, grow=9),
 'popword': dict(blur=5, off=(7, 7), op=0.80, grow=6),
 'number': dict(blur=4, off=(4, 5), op=0.50, grow=1),
 'typew':  dict(blur=2.5, off=(4, 4), op=0.75, grow=1),
 'tag':    dict(blur=6, off=(0, 3), op=0.25, grow=0),
}

def hx(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

# ---------------------------------------------------------------- text rasteriser
class Layer:
    """RGBA float32 premultiplied-free image + top-left position in frame coords"""
    def __init__(self, img, x, y):
        self.img = img; self.x = x; self.y = y

def _font(path, size, idx=0):
    return ImageFont.truetype(path, int(round(size)), index=idx)

def raster(segs, path, size, tracking=0.0, idx=0, pad=60):
    """segs: [(text,color)] -> RGBA uint8 array tightly cropped to ink + pad, ink box inside"""
    f = _font(path, size, idx)
    total = sum(f.getlength(c) + tracking for t, _ in segs for c in t)
    cw = int(total + size * 2 + pad * 2); ch = int(size * 2 + pad * 2)
    im = Image.new('RGBA', (cw, ch), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    x = pad + size * 0.5
    for t, col in segs:
        for c in t:
            d.text((x, pad + size * 0.3), c, font=f, fill=hx(col) + (255,))
            x += f.getlength(c) + tracking
    a = np.array(im)
    ys, xs = np.where(a[..., 3] > 20)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return a[y0:y1, x0:x1]

def ink_ratio(path, idx=0, sample='留学家庭本质'):
    a = raster([(sample, '#FFFFFF')], path, 200, idx=idx)
    return a.shape[0] / 200.0

def fit(segs, path, box, idx=0, tracking_em=0.0, sample=None):
    x0, y0, x1, y1 = box
    r = ink_ratio(path, idx, sample or ''.join(t for t, _ in segs))
    size = (y1 - y0) / r
    a = raster(segs, path, size, tracking=tracking_em * size, idx=idx)
    a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return a

def line_pitch(segs, path, glyph_h, pitch, idx=0):
    """render with CJK pitch: tracking = pitch - advance(CJK)"""
    r = ink_ratio(path, idx, ''.join(t for t, _ in segs))
    size = glyph_h / r
    f = _font(path, size, idx)
    tr = pitch - f.getlength('国')
    return raster(segs, path, size, tracking=tr, idx=idx)

def skew(a, deg):
    h, w = a.shape[:2]; k = math.tan(math.radians(deg))
    nw = int(w + abs(k) * h) + 2
    M = np.float32([[1, -k, k * h if k > 0 else 0], [0, 1, 0]])
    return cv2.warpAffine(a, M, (nw, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

def outline(a, px, col):
    al = a[..., 3]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    big = cv2.dilate(np.pad(al, px + 2), k)
    out = np.zeros(big.shape + (4,), np.uint8); out[..., :3] = hx(col); out[..., 3] = big
    inner = np.pad(a, ((px + 2, px + 2), (px + 2, px + 2), (0, 0)))
    return over_rgba(out, inner)

def over_rgba(bot, top):
    ta = top[..., 3:4].astype(np.float32) / 255; ba = bot[..., 3:4].astype(np.float32) / 255
    oa = ta + ba * (1 - ta)
    oc = (top[..., :3] * ta + bot[..., :3] * ba * (1 - ta)) / np.maximum(oa, 1e-6)
    return np.concatenate([oc, oa * 255], 2).clip(0, 255).astype(np.uint8)

def with_shadow(a, blur=6, off=(4, 4), op=0.75, pad=None, grow=0):
    pad = pad or int(blur * 3 + max(abs(off[0]), abs(off[1])) + 4)
    A = np.pad(a, ((pad, pad), (pad, pad), (0, 0)))
    al = A[..., 3].astype(np.float32)
    if grow:
        al = cv2.dilate(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    sh = cv2.GaussianBlur(al, (0, 0), blur) if blur > 0 else al
    M = np.float32([[1, 0, off[0]], [0, 1, off[1]]])
    sh = cv2.warpAffine(sh, M, (A.shape[1], A.shape[0]))
    S = np.zeros_like(A); S[..., 3] = np.clip(sh * op, 0, 255).astype(np.uint8)
    return over_rgba(S, A), pad

def place(a, pad, ink_x, ink_y):
    """layer whose ink top-left lands at (ink_x, ink_y)"""
    return Layer(a.astype(np.float32), ink_x - pad, ink_y - pad)

def comp(frame, L, opacity=1.0, img=None, x=None, y=None, clip_ymax=None):
    a = L.img if img is None else img
    x = L.x if x is None else x; y = L.y if y is None else y
    x, y = int(round(x)), int(round(y))
    h, w = a.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if clip_ymax is not None: fy1 = min(fy1, clip_ymax)
    if fx1 <= fx0 or fy1 <= fy0 or opacity <= 0: return
    sub = a[fy0 - y:fy1 - y, fx0 - x:fx1 - x]
    al = sub[..., 3:4] * (opacity / 255.0)
    roi = frame[fy0:fy1, fx0:fx1]
    roi[:] = roi * (1 - al) + sub[..., :3][..., ::-1] * al

def tform(a, s=1.0, mblur_x=0, mblur_y=0):
    """scale about center (canvas unchanged) + optional directional blur"""
    a = a.astype(np.float32)
    if abs(s - 1) > 1e-3:
        h, w = a.shape[:2]
        M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
        a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    if mblur_x > 1:
        k = np.ones((1, int(mblur_x)), np.float32) / int(mblur_x); a = cv2.filter2D(a, -1, k)
    if mblur_y > 1:
        k = np.ones((int(mblur_y), 1), np.float32) / int(mblur_y); a = cv2.filter2D(a, -1, k)
    return a

# ---------------------------------------------------------------- build static layers
def title_layer():
    l1 = line_pitch([('留学的本质', '#FFFFFF'), ('并非镀金', '#FFF68B')], F_AA, 100, 92.5)
    l2 = line_pitch([('而是', '#FFFFFF'), ('阶层重铸', '#FFF68B')], F_AA, 98, 92.5)
    can = np.zeros((360, W, 4), np.uint8)
    def put(a, x, y):
        h, w = a.shape[:2]; can[y:y + h, x:x + w] = over_rgba(can[y:y + h, x:x + w], a)
    put(l1, 132, 143); put(l2, 540 - l2.shape[1] // 2, 253)
    c, pad = with_shadow(can, **STY['title'])
    return Layer(c.astype(np.float32), -pad, -pad)

_subcache = {}
def sub_layer(text):
    if text not in _subcache:
        a = line_pitch([(text, '#FFFFFF')], F_AA, 64, 62)
        a, pad = with_shadow(a, **STY['sub'])
        h, w = a.shape[:2]
        _subcache[text] = Layer(a.astype(np.float32), 540 - w // 2, SUB_CY - h // 2)
    return _subcache[text]

def tag_layer(text, box, tcol, rad=8):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=rad, fill=(245, 245, 245, 255))
    a = np.array(im)
    tw_, th_ = int(round(w * 0.842)), int(round(h * 0.613))
    t = fit([(text, tcol)], F_SM, (0, 0, tw_, th_))
    th, tw = t.shape[:2]
    oy, ox = (h - th) // 2, (w - tw) // 2
    a[oy:oy + th, ox:ox + tw] = over_rgba(a[oy:oy + th, ox:ox + tw], t)
    a, pad = with_shadow(a, **STY['tag'])
    return Layer(a.astype(np.float32), x0 - pad, y0 - pad)

def big_red():
    a = fit([('留学生', '#A90C1F')], F_FZ, (249, 1212 + DY_BIG, 836, 1466 + DY_BIG))
    a, pad = with_shadow(a, **STY['big_red'])
    return place(a, pad, 249, 1212 + DY_BIG)

def gold_italic():
    x0, y0, x1, y1 = 195, 1225 + DY_BIG, 876, 1433 + DY_BIG
    a = fit([('是离留学', '#F4C122')], F_FZ, (0, 0, int((x1 - x0) * 0.82), y1 - y0))
    a = skew(a, 12)
    a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    a, pad = with_shadow(a, **STY['gold'])
    return place(a, pad + 4, x0, y0)

def number_pop():
    a = fit([('20%都不到', '#F3AB93')], F_AA, (305, SUB_CY - 51, 771, SUB_CY + 52), sample='都不到')
    a, pad = with_shadow(a, **STY['number'])
    return place(a, pad, 305, SUB_CY - 51)

def qmark():
    a = fit([('?', '#E2DE98')], F_BLK, (452, 1092 + DY_Q, 628, 1488 + DY_Q))
    return place(a, 0, 452, 1092 + DY_Q)

def emph(text, col, glyph_h, pitch, cy):
    chars = []
    full = line_pitch([(text, col)], F_AA, glyph_h, pitch)
    fa, pad = with_shadow(full, **STY['emph'])
    h, w = fa.shape[:2]
    return Layer(fa.astype(np.float32), 540 - w // 2, cy - h // 2), full.shape[1]

def chapter(text, box):
    a = fit([(text, '#FFFFFF')], F_FZ, box)
    a, pad = with_shadow(a, **STY['chapter'])
    return place(a, pad, box[0], box[1])

def pop_word(text, box):
    a = fit([(text, '#FDFC92')], F_FZ, box)
    a, pad = with_shadow(a, **STY['popword'])
    return place(a, pad, box[0], box[1])

WM_A = np.load('/home/claude/proj/wm_alpha.npy').astype(np.float32)
WM_X, WM_Y = 730, 1805
WM_M = cv2.dilate((WM_A > 0.04).astype(np.uint8), np.ones((3, 3), np.uint8))
def ai_label():
    a = np.zeros(WM_A.shape + (4,), np.float32); a[..., :3] = 232; a[..., 3] = WM_A * 255
    return Layer(a, WM_X, WM_Y)
def unwatermark(fr):
    fr = fr.copy(); h, w = WM_A.shape
    roi = fr[WM_Y:WM_Y + h, WM_X:WM_X + w]
    fr[WM_Y:WM_Y + h, WM_X:WM_X + w] = cv2.inpaint(roi, WM_M, 3, cv2.INPAINT_TELEA)
    return fr

# typewriter
TW_L1 = [0, .10, .16, .30, .33, .36, .36, .53, .53, .56]
TW_L2 = [.63, .63, .63, .66, .73, .76, .93, .96, 1.0, 1.0, 1.16, 1.16, 1.20, 1.23, 1.26]
def typewriter_layers(lines):
    out = []
    for li, (segs, cy) in enumerate(zip(lines, [1251 + DY_SUB, 1356 + DY_SUB])):
        txt = ''.join(t for t, _ in segs)
        cols = []
        for t, c in segs: cols += [c] * len(t)
        r = ink_ratio(F_SM, 0, txt); size = 68 / r
        f = _font(F_SM, size); pitch = 56.5 if li == 0 else 57
        tr = pitch - f.getlength('国')
        total = sum(f.getlength(ch) + tr for ch in txt) - tr
        x = 540 - total / 2
        chars = []
        for ch, col in zip(txt, cols):
            a = raster([(ch, col)], F_SM, size)
            a, pad = with_shadow(a, **STY['typew'])
            # baseline-ish alignment: put glyph so its ink is vertically centered on cy using font bbox
            bb = f.getbbox(ch)
            ytop = cy - size * 0.47 + (bb[1] - f.getbbox('国')[1])
            chars.append(Layer(a.astype(np.float32), x + (bb[0]) - pad, ytop - pad))
            x += f.getlength(ch) + tr
        out.append((chars, x - tr + 6, cy))
    q = raster([('"', '#D9D9D9')], F_SM, 190)
    q1 = Layer(q.astype(np.float32), 100, 1082 + DY_SUB)
    q2 = Layer(q.astype(np.float32), 902, 1536 + DY_SUB)
    return out, q1, q2

# ---------------------------------------------------------------- B-roll look
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rr = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
VIG = (1 - 0.43 * smooth(0.45, 1.41, rr))[..., None].astype(np.float32)
BLW = np.clip(smooth(0.62, 1.25, rr) + 0.75 * smooth(H * 5 / 6 - 120, H, yy), 0, 1)[..., None].astype(np.float32)
def broll_look(fr):
    s = cv2.resize(fr, (270, 480), interpolation=cv2.INTER_AREA).astype(np.float32)
    acc = np.zeros_like(s)
    for k in range(7):
        sc = 1 + 0.018 * k
        M = np.float32([[sc, 0, (1 - sc) * 135], [0, sc, (1 - sc) * 240]])
        acc += cv2.warpAffine(s, M, (270, 480), borderMode=cv2.BORDER_REFLECT)
    acc = cv2.GaussianBlur(acc / 7, (0, 0), 2.0)
    bl = cv2.resize(acc, (W, H), interpolation=cv2.INTER_LINEAR)
    f = fr.astype(np.float32)
    return (f * (1 - BLW) + bl * BLW) * VIG

def vblur(fr, L):
    if L < 2: return fr
    L = int(L)
    s = cv2.resize(fr, (W // 2, H // 2))
    s = cv2.blur(s, (1, max(2, L // 2)), borderType=cv2.BORDER_REFLECT)
    s = cv2.blur(s, (1, max(2, L // 4)), borderType=cv2.BORDER_REFLECT)
    return cv2.resize(s, (W, H))

# ---------------------------------------------------------------- sources
class Reader:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path); self.cur = -1; self.last = None
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    def get(self, idx):
        idx = max(0, min(idx, self.n - 1))
        if idx == self.cur: return self.last
        if idx < self.cur or idx > self.cur + 40:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx); self.cur = idx - 1
        while self.cur < idx - 1:
            self.cap.grab(); self.cur += 1
        ok, f = self.cap.read()
        if ok: self.last = f; self.cur = idx
        return self.last

RAW = Reader('/home/claude/proj/raw.mp4')
CLIPS = {}
def clip(name):
    if name not in CLIPS: CLIPS[name] = Reader(f'/home/claude/proj/broll/{name}.mp4')
    return CLIPS[name]

AX, AY = E['anchor']
def zoom_at(shot, t):
    kf = shot['zoom']
    if t <= kf[0][0]: return kf[0][1]
    for (t0, z0), (t1, z1) in zip(kf, kf[1:]):
        if t0 <= t <= t1: return z0 + (z1 - z0) * (t - t0) / max(1e-6, t1 - t0)
    return kf[-1][1]

def aroll_frame(shot, t):
    tsrc = None
    for L in E['intervals']:
        if L['new'][0] - 1e-6 <= t < L['new'][1]:
            tsrc = L['src'][0] + t - L['new'][0]; break
    if tsrc is None: tsrc = E['intervals'][-1]['src'][1] - 0.01
    fr = unwatermark(RAW.get(int(math.floor(tsrc * 25 + 1e-6))))
    s = zoom_at(shot, t)
    if abs(s - 1) > 1e-4:
        M = np.float32([[s, 0, AX * (1 - s)], [0, s, AY * (1 - s)]])
        fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return fr.astype(np.float32)

def broll_frame(shot, t):
    k = int(round((t - shot['t0'] + shot['clip_in']) * FPS))
    fr = clip(shot['clip']).get(k).astype(np.float32)
    dt = t - shot['t0']; tin = shot['tin']; n = int(round(shot['tin_dur'] * FPS)); kf = int(round(dt * FPS))
    bz = shot.get('bzoom')
    if bz:
        p = min(1.0, max(0.0, dt / max(1e-6, shot['t1'] - shot['t0'])))
        if bz[2] == 'easeout': p = 1 - (1 - min(1.0, dt / 0.6)) ** 2
        s = bz[0] + (bz[1] - bz[0]) * p
        if abs(s - 1) > 1e-4:
            M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
            fr = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if tin == 'blurflash' and kf < 3:
        g = [0.45, 1.75, 1.0][kf]; L = [1400, 900, 450][kf]
        fr = vblur(fr, L) * g
    elif tin == 'vblur' and kf < n:
        L = [1800, 800, 450, 280, 170, 100, 50, 18]
        fr = vblur(fr, L[min(kf, len(L) - 1)])
    elif tin == 'flash' and kf < n:
        A_ = [0.88, 0.80, 0.62, 0.48, 0.36, 0.27, 0.19, 0.13, 0.08, 0.04, 0.015, 0]
        L = [1400, 1100, 800, 560, 400, 280, 190, 120, 70, 35, 12, 0]
        a = A_[min(kf, 11)]
        fr = vblur(fr, L[min(kf, 11)]) * (1 - a) + 255 * a
    return broll_look(np.clip(fr, 0, 255))

def shot_frame(si, t):
    sh = E['shots'][si]
    return aroll_frame(sh, t) if sh['type'] == 'A' else broll_frame(sh, t)

# ---------------------------------------------------------------- assemble overlays
TITLE = title_layer()
AI = ai_label()
EVL = []
for e in E['events']:
    k = e['kind']; d = dict(e)
    if k == 'big_red': d['L'] = big_red()
    elif k == 'tag_red': d['L'] = tag_layer('不值钱了', (410, 1278 + DY_BIG, 670, 1388 + DY_BIG), '#A90C1F')
    elif k == 'gold_italic': d['L'] = gold_italic()
    elif k == 'tag_dark': d['L'] = tag_layer('最远的人', (415, 1286 + DY_BIG, 664, 1391 + DY_BIG), '#9E0F26')
    elif k == 'number_pop': d['L'] = number_pop()
    elif k == 'qmark': d['L'] = qmark()
    elif k == 'emph1': d['L'], _ = emph(e['text'], '#FFCCD4', 70, 65, 1312 + DY_EMPH)
    elif k == 'emph2':
        d['L'], inkw = emph(e['text'], '#FF8984', 82, 75, 1448 + DY_EMPH)
        n = len(e['text']); full = d['L'].img; pad = (full.shape[1] - inkw) // 2
        d['chars'] = []
        for i in range(n):
            m = np.zeros(full.shape[:2], np.float32)
            cx0 = 0 if i == 0 else int(pad + i * 75 - 6)
            cx1 = full.shape[1] if i == n - 1 else int(pad + (i + 1) * 75 - 6)
            m[:, cx0:cx1] = 1
            c = full.copy(); c[..., 3] *= m
            d['chars'].append(Layer(c, d['L'].x, d['L'].y))
    elif k == 'chapter':
        d['delay_f'] = 2
        d['L'] = chapter(e['text'], (113, 110, 981, 386) if e['text'] == '留学家庭' else (99, 112, 981, 386))
    elif k == 'pop_word':
        e = dict(e); e['box'] = [e['box'][0], e['box'][1] + DY_SUB, e['box'][2], e['box'][3] + DY_SUB]; d['box'] = e['box']
        d['L'] = pop_word(e['text'], e['box'])
        if e['mode'] == 'perchar':
            x0, y0, x1, y1 = e['box']; n = len(e['text']); cw = (x1 - x0) / n
            d['parts'] = []
            for i in range(n):
                sub = d['L'].img.copy()
                # mask to i-th char column
                m = np.zeros(sub.shape[:2], np.float32)
                cx0 = int(x0 + i * cw - d['L'].x - 3) if i else 0
                cx1 = int(x0 + (i + 1) * cw - d['L'].x + 3) if i < n - 1 else sub.shape[1]
                m[:, max(0, cx0):cx1] = 1
                sub[..., 3] *= m
                d['parts'].append(sub)
    elif k == 'typewriter':
        d['tw'], d['q1'], d['q2'] = typewriter_layers(e['lines'])
    EVL.append(d)
ORDER = ['qmark', 'big_red', 'gold_italic', 'number_pop', 'chapter', 'typewriter', 'emph1', 'emph2', 'pop_word', 'SUB', 'tag_red', 'tag_dark']
CH_OFF = [321, 233, 163, 108, 67, 37, 18, 6, 0]

def ease_out(p): return 1 - (1 - p) ** 3

def draw_event(fr, d, t):
    k = d['kind']; L = d.get('L'); dt = t - d['t0']; kf = int(math.floor(dt * FPS + 1e-6))
    if k == 'qmark':
        comp(fr, L, 0.62)
    elif k == 'big_red':
        if kf < 3:
            p = (kf + 1) / 3
            img = tform(L.img, 1.0, mblur_x=45 * (1 - p) + 1)
            comp(fr, L, min(1, 0.4 + p), img=img, x=L.x + 60 * (1 - p))
        else: comp(fr, L)
    elif k == 'tag_red':
        p = min(1, (kf + 1) / 6); q = ease_out(p)
        comp(fr, L, q, y=L.y - 38 * (1 - q))
    elif k == 'gold_italic':
        op = 0.38 if t >= d['dim_at'] else 1.0
        NF = 13
        if kf < NF:
            p = kf / NF; pn = (kf + 1) / NF
            rem = 450 * (1 - p) ** 2; speed = rem - 450 * (1 - pn) ** 2
            fade = min(1.0, 0.45 + 0.14 * kf)
            Rr = 200; h0 = L.img.shape[0]
            for i in range(5):
                th = rem - i * 90
                if abs(th) >= 88: continue
                c = math.cos(math.radians(th))
                cyc = L.y + h0 / 2 - Rr * math.sin(math.radians(th))
                sy = max(0.05, c)
                img = cv2.resize(L.img, (L.img.shape[1], max(2, int(h0 * sy))), interpolation=cv2.INTER_AREA)
                mb = speed * math.pi / 180 * Rr * c * 0.2
                if mb > 2: img = tform(img, 1.0, mblur_y=mb)
                comp(fr, L, op * fade * (c ** 0.8), img=img, y=cyc - img.shape[0] / 2)
        else: comp(fr, L, op)
    elif k == 'tag_dark':
        s = 0.97 + 0.03 * min(1, kf / 4)
        img = tform(L.img, s) if kf < 5 else None
        comp(fr, L, 0.5 if kf == 0 else 1.0, img=img)
    elif k == 'number_pop':
        p = min(1, (kf + 1) / 9); q = ease_out(p)
        comp(fr, L, q, y=L.y - 90 * (1 - q))
    elif k == 'chapter':
        op = 1.0
        kf = kf - d.get('delay_f', 0)
        if kf < 0: return
        off = CH_OFF[kf] if kf < len(CH_OFF) else 0
        if d.get('fade_out'):
            fe = d['t1'] - 0.26; fs = fe - d['fade_out']
            if t >= fe: return
            if t > fs: op = (fe - t) / (fe - fs)
        comp(fr, L, op, y=L.y + off, clip_ymax=515)
    elif k == 'typewriter':
        comp(fr, d['q1'], 0.9); comp(fr, d['q2'], 0.9)
        last = None
        for (chars, xend, cy), sched in zip(d['tw'], [TW_L1, TW_L2]):
            for c, ts in zip(chars, sched):
                if dt >= ts - 1e-6:
                    comp(fr, c); last = (c, cy)
        # cursor after latest char
        if dt < 1.26 + 0.17 and last is not None:
            c, cy = last
            cx = c.x + c.img.shape[1] - 4
            cv2.rectangle(fr, (int(cx), int(cy - 30)), (int(cx + 26), int(cy + 32)), (255, 255, 255), -1)
    elif k == 'emph1':
        comp(fr, L, min(1, (kf + 1) / 8))
    elif k == 'emph2':
        n = len(d['chars'])
        sched = []
        for j in range(n):
            sched.append(j + max(0, j - (n - 4)) * 0.8)
        for j, c in enumerate(reversed(d['chars'])):
            if kf >= sched[j]:
                comp(fr, c, min(1, (kf - sched[j] + 1) / 2))
    elif k == 'pop_word':
        def sc(f):
            return [0.3, 0.65, 1.0, 1.0, 1.01][f] if f < 5 else 1.0
        if d['mode'] == 'whole':
            comp(fr, L, 1.0, img=tform(L.img, sc(kf)) if kf < 5 else None)
        else:
            starts = [0, 2, 0]
            for i, part in enumerate(d['parts']):
                f = kf - starts[i]
                if f >= 0:
                    comp(fr, L, 1.0, img=tform(part, sc(f)) if f < 5 else part)

COVER = None
COVER_BIG_BOX = (58, 212, 1022, 490)
COVER_L1_BOX = (310, 1385, 776, 1505)
COVER_L2_BOX = (163, 1516, 916, 1655)
def build_cover():
    import onnxruntime as ort
    src = unwatermark(RAW.get(int(E.get('cover_src', 0.0) * 25)))
    # person mask
    sess = ort.InferenceSession('/home/claude/models/pphumanseg.onnx')
    x = cv2.resize(src, (192, 192))[..., ::-1].astype(np.float32) / 255
    x = (x - 0.5) / 0.5
    o = sess.run(None, {'x': x.transpose(2, 0, 1)[None]})[0][0]
    m = o[1] if o.max() <= 1.0001 and o.min() >= 0 else np.exp(o[1]) / (np.exp(o[0]) + np.exp(o[1]))
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(np.clip((m - 0.5) * 4 + 0.5, 0, 1), (0, 0), 3)[..., None]
    fr = src.astype(np.float32)
    big = fit([('留学本质', '#FAD7C7')], F_AA, COVER_BIG_BOX)
    big, pad = with_shadow(big, **STY['cover_big'])
    bg = fr.copy(); comp(bg, place(big, pad, COVER_BIG_BOX[0], COVER_BIG_BOX[1]))
    fr = bg * (1 - m) + fr * m
    l1 = fit([('并非', '#FFFFFF'), ('镀金', '#E6CA6A')], F_AA, COVER_L1_BOX)
    l2 = fit([('而是', '#FFFFFF'), ('阶层重铸', '#E6CA6A')], F_AA, COVER_L2_BOX)
    for a, (x0, y0) in [(l1, COVER_L1_BOX[:2]), (l2, COVER_L2_BOX[:2])]:
        a, pad = with_shadow(a, **STY['cover_lines'])
        comp(fr, place(a, pad, x0, y0))
    return fr

def render_frame(fi):
    global COVER
    t = fi / FPS
    if t < E['T0'] - 1e-6:
        if COVER is None: COVER = build_cover()
        fr = COVER.copy(); comp(fr, AI); return fr
    shots = E['shots']
    si = max(i for i, s in enumerate(shots) if s['t0'] <= t + 1e-6)
    sh = shots[si]
    fr = shot_frame(si, t)
    if sh['type'] == 'B' and sh['tin'] == 'dissolve':
        n = int(round(sh['tin_dur'] * FPS)); kf = int(round((t - sh['t0']) * FPS))
        if kf < n:
            a = (kf + 1) / (n + 1)
            fr = shot_frame(si - 1, t) * (1 - a) + fr * a
    # overlays
    for kind in ORDER:
        if kind == 'SUB':
            for s in E['subs']:
                if s['t0'] - 1e-6 <= t < s['t1']:
                    comp(fr, sub_layer(s['text']))
            continue
        for d in EVL:
            if d['kind'] == kind and d['t0'] - 1e-6 <= t < d['t1']:
                draw_event(fr, d, t)
    nf = int(round(E['total'] * FPS))
    if fi >= nf - 7:
        fr *= max(0.0, (nf - 1 - fi) / 7)
    if sh['type'] == 'A':
        comp(fr, TITLE)
    comp(fr, AI)
    return fr

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'still':
        for tt in sys.argv[2:]:
            fi = int(round(float(tt) * FPS))
            cv2.imwrite(f'/home/claude/proj/still_{float(tt):06.2f}.jpg', np.clip(render_frame(fi), 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif mode == 'range':
        a, b, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                              '-c:v', 'libx264', '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p', '-g', '60', out], stdin=subprocess.PIPE)
        import time; T = time.time()
        for fi in range(a, b):
            fr = render_frame(fi)
            p.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes())
            if (fi - a) % 100 == 0: print(fi, round(time.time() - T, 1), flush=True)
        p.stdin.close(); p.wait(); print('done', round(time.time() - T, 1))
