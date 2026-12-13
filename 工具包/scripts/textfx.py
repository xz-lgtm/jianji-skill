"""Text rasterising / compositing helpers shared by render.py and qa tools."""
import math, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from style import W, H


def hx(h):
    h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


class Layer:
    """RGBA float32 image + top-left position in frame coordinates"""
    def __init__(self, img, x, y):
        self.img = img; self.x = x; self.y = y


_fc = {}
def font(path, size):
    k = (path, int(round(size)))
    if k not in _fc: _fc[k] = ImageFont.truetype(path, int(round(size)))
    return _fc[k]


def raster(segs, path, size, tracking=0.0, pad=60):
    """segs [(text, colour)] -> RGBA uint8 cropped tight to the ink"""
    f = font(path, size)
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
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


_ir = {}
def ink_ratio(path, sample):
    k = (path, sample)
    if k not in _ir: _ir[k] = raster([(sample, '#FFFFFF')], path, 200).shape[0] / 200.0
    return _ir[k]


def fit(segs, path, box, sample=None):
    """render so the ink fills box exactly (non-uniform scale allowed — the reference squeezes big words)"""
    x0, y0, x1, y1 = box
    size = (y1 - y0) / ink_ratio(path, sample or ''.join(t for t, _ in segs))
    a = raster(segs, path, size)
    return cv2.resize(a, (int(x1 - x0), int(y1 - y0)), interpolation=cv2.INTER_AREA)


def natural_w(segs, path, h, sample=None):
    size = h / ink_ratio(path, sample or ''.join(t for t, _ in segs))
    a = raster(segs, path, size)
    return a.shape[1] * h / a.shape[0]


def line_pitch(segs, path, glyph_h, pitch, max_w=None):
    """render a line with a fixed CJK character pitch (px per char); shrinks pitch if the line is wider than max_w"""
    txt = ''.join(t for t, _ in segs)
    size = glyph_h / ink_ratio(path, txt)
    f = font(path, size)
    if max_w and len(txt) > 1:
        est = (len(txt) - 1) * pitch + glyph_h
        if est > max_w:
            pitch = (max_w - glyph_h) / (len(txt) - 1)
    tr = pitch - f.getlength('国')
    return raster(segs, path, size, tracking=tr)


def skew(a, deg):
    h, w = a.shape[:2]; k = math.tan(math.radians(deg))
    nw = int(w + abs(k) * h) + 2
    M = np.float32([[1, -k, k * h if k > 0 else 0], [0, 1, 0]])
    return cv2.warpAffine(a, M, (nw, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def over_rgba(bot, top):
    ta = top[..., 3:4].astype(np.float32) / 255; ba = bot[..., 3:4].astype(np.float32) / 255
    oa = ta + ba * (1 - ta)
    oc = (top[..., :3] * ta + bot[..., :3] * ba * (1 - ta)) / np.maximum(oa, 1e-6)
    return np.concatenate([oc, oa * 255], 2).clip(0, 255).astype(np.uint8)


def with_shadow(a, sty):
    if not sty:
        return a, 0
    blur, off, op, grow = sty['blur'], sty['off'], sty['op'], sty.get('grow', 0)
    pad = int(blur * 3 + max(abs(off[0]), abs(off[1])) + grow + 4)
    A = np.pad(a, ((pad, pad), (pad, pad), (0, 0)))
    al = A[..., 3].astype(np.float32)
    if grow:
        al = cv2.dilate(al, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    sh = cv2.GaussianBlur(al, (0, 0), blur) if blur > 0 else al
    sh = cv2.warpAffine(sh, np.float32([[1, 0, off[0]], [0, 1, off[1]]]), (A.shape[1], A.shape[0]))
    S = np.zeros_like(A); S[..., 3] = np.clip(sh * op, 0, 255).astype(np.uint8)
    return over_rgba(S, A), pad


def place(a, pad, ink_x, ink_y):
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
    a = a.astype(np.float32)
    if abs(s - 1) > 1e-3:
        h, w = a.shape[:2]
        M = np.float32([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]])
        a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    if mblur_x > 1:
        a = cv2.filter2D(a, -1, np.ones((1, int(mblur_x)), np.float32) / int(mblur_x))
    if mblur_y > 1:
        a = cv2.filter2D(a, -1, np.ones((int(mblur_y), 1), np.float32) / int(mblur_y))
    return a


def char_columns(full, n, pitch, pad, extra=6):
    """split a pitch-rendered line (with shadow pad) into n per-character RGBA masks"""
    out = []
    for i in range(n):
        m = np.zeros(full.shape[:2], np.float32)
        c0 = 0 if i == 0 else int(pad + i * pitch - extra)
        c1 = full.shape[1] if i == n - 1 else int(pad + (i + 1) * pitch - extra)
        m[:, max(0, c0):c1] = 1
        c = full.copy(); c[..., 3] *= m
        out.append(c)
    return out
