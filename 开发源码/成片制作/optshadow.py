import cv2, numpy as np, sys, json, itertools
sys.argv_save = sys.argv[:]; sys.argv = ['x']
exec(open('/home/claude/proj/shadowfit.py').read().split("if __name__")[0])
import render as R
def plate(t, reg, cols, tol, R_=40):
    y0, y1, x0, x1 = reg
    f = grab(t); c = f[y0:y1, x0:x1]
    G = clean(near(c, cols, tol))
    m = cv2.dilate(G.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_ + 1, 2 * R_ + 1)))
    mm = np.zeros(f.shape[:2], np.uint8); mm[y0:y1, x0:x1] = m
    return f, cv2.inpaint(f, mm, 9, cv2.INPAINT_TELEA).astype(np.float32)
GRID = ((0, 2, 4, 6, 9), (1.5, 3, 5, 8, 11), (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), (1, 3, 5, 7, 9))
if 'cover_big' in sys.argv_save: GRID = ((4, 8, 12), (6, 9, 12, 16), (0.7, 0.8, 0.9, 1.0), (10, 13, 16, 20, 24))
BANDS = [(1, 3), (3, 6), (6, 10), (10, 16), (16, 24), (24, 34)]
def profile(img, pl, Gu, reg):
    y0, y1, x0, x1 = reg
    a = img[y0:y1, x0:x1].astype(np.float32).mean(2); p = pl[y0:y1, x0:x1].mean(2) + 1
    D = 1 - a / p
    dist, lab = cv2.distanceTransformWithLabels(1 - Gu, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zy, zx = np.where(Gu == 0)  # not used
    # nearest glyph pixel coordinates via label lookup
    ys, xs = np.where(Gu > 0)
    idx = np.zeros(lab.max() + 1, np.int64); 
    # labels for zero pixels of (1-Gu) i.e. glyph pixels, enumerated in raster order
    order = lab[Gu > 0]; idx[order] = np.arange(len(order))
    ny = ys[idx[lab]]; nx = xs[idx[lab]]
    yy, xx = np.mgrid[0:Gu.shape[0], 0:Gu.shape[1]]
    side = ((yy - ny) + (xx - nx)) > 0
    out = []
    for s in (True, False):
        for lo, hi in BANDS:
            mk = (dist >= lo) & (dist < hi) & (side == s)
            out.append(float(D[mk].mean()) if mk.sum() > 30 else 0.0)
    return np.array(out)
def optimize(name, t, reg, cols, tol, key, build):
    f, pl = plate(t, reg, cols, tol)
    y0, y1, x0, x1 = reg
    Gref = clean(near(f[y0:y1, x0:x1], cols, tol)).astype(np.uint8)
    # my glyph mask from rendering with no shadow
    R.STY[key] = dict(blur=1, off=(0, 0), op=0.0, grow=0)
    tmp = pl.copy(); build(tmp)
    Gme = clean(near(np.clip(tmp, 0, 255).astype(np.uint8)[y0:y1, x0:x1], cols, tol)).astype(np.uint8)
    Gu = cv2.dilate(Gref | Gme, np.ones((3, 3), np.uint8))
    pr = profile(f, pl, Gu, reg)
    best = None
    for grow, blur, op, off in itertools.product(*GRID):
        R.STY[key] = dict(blur=blur, off=(off, off), op=op, grow=grow)
        tmp = pl.copy(); build(tmp)
        pm = profile(tmp, pl, Gu, reg)
        err = float(((pm - pr) ** 2).sum())
        if best is None or err < best[0]: best = (err, dict(R.STY[key]), pm)
    print(name, 'ref', np.round(pr, 2).tolist())
    print(name, 'fit', np.round(best[2], 2).tolist(), best[1], round(best[0], 4), flush=True)
    return best[1]
EV = {d['kind'] + (d.get('text') or ''): d for d in R.EVL}
jobs = {
 'title': (1.9, (120, 380, 100, 990), ['#FFFFFF', '#FDFA92', '#FFF68B'], 32, 'title', lambda p: R.comp(p, R.title_layer())),
 'sub': (0.6, (1290, 1410, 180, 900), ['#FFFFFF'], 30, 'sub', lambda p: (R._subcache.clear(), R.comp(p, Rsub()))),
 'big_red': (2.2, (1180, 1500, 200, 880), ['#A90C1F'], 45, 'big_red', None),
 'gold': (6.4, (1200, 1460, 160, 910), ['#F4C122'], 45, 'gold', None),
 'chapter': (49.0, (80, 420, 70, 1010), ['#FFFFFF'], 25, 'chapter', lambda p: R.comp(p, R.chapter('留学家庭', (113, 110, 981, 386)))),
 'popword': (44.45, (1040, 1220, 140, 910), ['#FDFC92'], 40, 'popword', None),
 'cover_lines': (0.0, (1170, 1470, 140, 940), ['#FFFFFF', '#E6CA6A'], 34, 'cover_lines', None),
 'cover_big': (0.0, (300, 640, 40, 300), ['#FAD7C7'], 30, 'cover_big', None),
}
def Rsub():
    # subtitle at ref position for comparison
    a = R.line_pitch([('现在网上就在骂留学生', '#FFFFFF')], R.F_AA, 64, 62)
    a, pad = R.with_shadow(a, **R.STY['sub']); h, w = a.shape[:2]
    return R.Layer(a.astype(np.float32), 540 - w // 2, 1349 - h // 2)
def big_red_ref(p):
    a = R.fit([('留学生', '#A90C1F')], R.F_FZ, (249, 1212, 836, 1466)); a, pad = R.with_shadow(a, **R.STY['big_red']); R.comp(p, R.place(a, pad, 249, 1212))
def gold_ref(p):
    x0, y0, x1, y1 = 195, 1225, 876, 1433
    a = R.fit([('是离留学', '#F4C122')], R.F_FZ, (0, 0, int((x1 - x0) * 0.82), y1 - y0)); a = R.skew(a, 12)
    a = cv2.resize(a, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA); a, pad = R.with_shadow(a, **R.STY['gold']); R.comp(p, R.place(a, pad + 4, x0, y0))
def pop_ref(p):
    for t, b in [('最稳', [167, 1066, 362, 1194]), ('最公平', [599, 1066, 883, 1194])]: R.comp(p, R.pop_word(t, b))
def cl(p):
    for segs, bx in [([('并非', '#FFFFFF'), ('镀金', '#E6CA6A')], (310, 1182, 776, 1302)), ([('而是', '#FFFFFF'), ('阶层重铸', '#E6CA6A')], (163, 1313, 916, 1452))]:
        a, pad = R.with_shadow(R.fit(segs, R.F_AA, bx), **R.STY['cover_lines']); R.comp(p, R.place(a, pad, bx[0], bx[1]))
def cb(p):
    bx = (58, 320, 1022, 598); a, pad = R.with_shadow(R.fit([('留学本质', '#FAD7C7')], R.F_AA, bx), **R.STY['cover_big']); R.comp(p, R.place(a, pad, bx[0], bx[1]))
jobs['big_red'] = jobs['big_red'][:5] + (big_red_ref,)
jobs['gold'] = jobs['gold'][:5] + (gold_ref,)
jobs['popword'] = jobs['popword'][:5] + (pop_ref,)
jobs['cover_lines'] = jobs['cover_lines'][:5] + (cl,)
jobs['cover_big'] = jobs['cover_big'][:5] + (cb,)
res = {}
for k in (sys.argv_save[1:] or jobs):
    t, reg, cols, tol, key, build = jobs[k]
    res[key] = optimize(k, t, reg, cols, tol, key, build)
json.dump(res, open('/home/claude/proj/sty_opt_%s.json' % '_'.join(sys.argv_save[1:] or ['all']), 'w'), ensure_ascii=False)
