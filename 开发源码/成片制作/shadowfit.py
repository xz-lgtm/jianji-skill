import cv2, numpy as np, json, sys
cap = cv2.VideoCapture('/home/claude/ref/ref.mp4')
def grab(t):
    cap.set(1, int(round(t * 30))); ok, f = cap.read(); return f
def hexbgr(h):
    h = h.lstrip('#'); return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)])
def near(c, cols, tol):
    m = np.zeros(c.shape[:2], bool)
    for col in cols:
        m |= np.abs(c.astype(int) - hexbgr(col)).max(2) < tol
    return m
def clean(m, mina=15):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8); k = np.zeros(m.shape, bool)
    for i in range(1, n):
        if st[i, 4] >= mina: k[lab == i] = True
    return k

SPECS = {
 'title':   (1.9, (120, 380, 100, 990), ['#FFFFFF', '#FDFA92'], 32),
 'sub':     (0.6, (1290, 1410, 180, 900), ['#FFFFFF'], 30),
 'cover_big': (0.0, (280, 660, 30, 1070), ['#FAD7C7'], 34),
 'cover_lines': (0.0, (1160, 1480, 120, 960), ['#FFFFFF', '#E6CA6A'], 34),
 'big_red': (2.2, (1180, 1500, 200, 880), ['#A90C1F'], 45),
 'gold':    (6.4, (1200, 1460, 160, 910), ['#F4C122', '#AF962F'], 45),
 'emph':    (33.8, (1250, 1530, 120, 960), ['#FCCCD3', '#F17F84'], 38),
 'chapter2': (49.0, (80, 420, 70, 1010), ['#FFFFFF'], 25),
 'popword': (44.45, (1040, 1220, 140, 910), ['#FDFC92'], 40),
 'number':  (19.0, (1100, 1290, 270, 880), ['#F3AB93'], 40),
 'typew':   (10.0, (1190, 1420, 90, 990), ['#FFFFFF', '#F1AA12'], 35),
 'tag':     (2.3, (1255, 1420, 380, 700), ['#F5F5F5', '#FFFFFF', '#A90C1F'], 30),
}

SPREADS=(0, 2, 4, 6, 9, 12, 15); SIGS=(1.5, 3, 5, 8, 11, 15, 20); OFFS=range(-2, 25, 2)
def fit(name):
    t, (y0, y1, x0, x1), cols, tol = SPECS[name]
    f = grab(t).astype(np.float32)
    c = f[y0:y1, x0:x1]
    G = clean(near(c, cols, tol))
    if name == 'tag':
        G = cv2.morphologyEx(G.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
    lum = c.mean(2)
    R = 34
    big = cv2.dilate(G.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1))) > 0
    near2 = cv2.dilate(G.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    # clean plate via inpainting with a slightly bigger mask
    bigger = cv2.dilate(big.astype(np.uint8), np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(np.clip(c, 0, 255).astype(np.uint8), bigger, 9, cv2.INPAINT_TELEA).astype(np.float32).mean(2)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    ring = big & ~near2
    D = np.clip(1 - lum / np.maximum(bg, 1), -0.5, 1)
    Gf = cv2.GaussianBlur(G.astype(np.float32), (0, 0), 0.7)
    best = None
    for spread in SPREADS:
        Gs = cv2.dilate(Gf, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * spread + 1, 2 * spread + 1))) if spread else Gf
        for sig in SIGS:
            Bl = cv2.GaussianBlur(Gs, (0, 0), sig)
            for dy in OFFS:
                for dx in OFFS:
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    S = cv2.warpAffine(Bl, M, (Bl.shape[1], Bl.shape[0]))
                    s = S[ring]; d = D[ring]
                    den = (s * s).sum()
                    if den < 1e-6: continue
                    op = float(np.clip((s * d).sum() / den, 0, 1.2))
                    err = float(((d - op * s) ** 2).mean())
                    if best is None or err < best[0]:
                        best = (err, spread, sig, dx, dy, op)
    base = float((D[ring] ** 2).mean())
    err, spread, sig, dx, dy, op = best
    return {'name': name, 'err': round(err, 5), 'noshadow_err': round(base, 5), 'spread': spread, 'sigma': sig, 'dx': dx, 'dy': dy, 'opacity': round(op, 3),
            'peak_dark_ring': round(float(np.percentile(D[ring], 99)), 3)}

if __name__ == '__main__':
    names = sys.argv[1:] or list(SPECS)
    res = [fit(n) for n in names]
    for r in res: print(json.dumps(r, ensure_ascii=False))
    json.dump(res, open('/home/claude/proj/shadowfit.json', 'w'), ensure_ascii=False, indent=1)
