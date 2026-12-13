import cv2, numpy as np, sys, json
sys.argv = ['x']
exec(open('/home/claude/proj/shadowfit.py').read().split("if __name__")[0])
import render as R
def plate(t, reg, cols, tol, R_=40):
    y0, y1, x0, x1 = reg
    f = grab(t)
    c = f[y0:y1, x0:x1]
    G = clean(near(c, cols, tol))
    m = cv2.dilate(G.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_ + 1, 2 * R_ + 1)))
    full = f.copy(); mm = np.zeros(f.shape[:2], np.uint8); mm[y0:y1, x0:x1] = m
    pl = cv2.inpaint(f, mm, 9, cv2.INPAINT_TELEA)
    return f, pl.astype(np.float32)
def crop(a, reg, pad=30):
    y0, y1, x0, x1 = reg
    return np.clip(a[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad], 0, 255).astype(np.uint8)
out = []
def row(name, t, reg, cols, tol, draw):
    f, pl = plate(t, reg, cols, tol)
    pl0 = pl.copy()
    draw(pl)
    a, b = crop(f, reg), crop(pl, reg)
    def sw(m):
        m=m.astype(np.uint8); cs,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        return 2*m.sum()/max(1,sum(cv2.arcLength(c,True) for c in cs))
    ga=clean(near(a,cols,tol)); gb=clean(near(b,cols,tol))
    P = crop(pl0, reg); lumP = P.mean(2).astype(np.float32)+1
    Gu = (ga|gb).astype(np.uint8)
    dist = cv2.distanceTransform(1-Gu, cv2.DIST_L2, 5)
    Dr = 1 - a.mean(2)/lumP; Dm = 1 - b.mean(2)/lumP
    prof=[]
    for lo,hi in [(1,3),(3,6),(6,10),(10,16),(16,24),(24,34)]:
        mk=(dist>=lo)&(dist<hi)
        prof.append(f'{lo}-{hi}:{Dr[mk].mean():+.2f}/{Dm[mk].mean():+.2f}')
    print(name, ' '.join(prof))
    print(f'{name:12s} stroke ref={sw(ga):.2f} mine={sw(gb):.2f} ratio={sw(ga)/max(1e-6,sw(gb)):.2f}  area ref={ga.sum()} mine={gb.sum()}')
    h = 220; s = h / a.shape[0]
    a = cv2.resize(a, (int(a.shape[1] * s), h)); b = cv2.resize(b, (int(b.shape[1] * s), h))
    r = np.hstack([a, np.full((h, 6, 3), 255, np.uint8), b])
    cv2.putText(r, name, (5, 22), 0, 0.7, (0, 255, 0), 2)
    out.append(r)
EV = {d['kind'] + (d.get('text') or ''): d for d in R.EVL}
row('title', 1.9, (120, 380, 100, 990), ['#FFFFFF', '#FDFA92'], 32, lambda p: R.comp(p, R.TITLE))
row('sub', 0.6, (1290, 1410, 180, 900), ['#FFFFFF'], 30, lambda p: R.comp(p, R.sub_layer('现在网上就在骂留学生')))
row('big_red+tag', 2.3, (1180, 1500, 200, 880), ['#A90C1F', '#F5F5F5', '#FFFFFF'], 45, lambda p: (R.comp(p, R.big_red()), R.comp(p, R.tag_layer('不值钱了', (410, 1278, 670, 1388), '#A90C1F'))))
row('gold', 6.4, (1200, 1460, 160, 910), ['#F4C122', '#AF962F'], 45, lambda p: R.comp(p, R.gold_italic()))
row('emph', 33.8, (1250, 1530, 120, 960), ['#FCCCD3', '#F17F84'], 38, lambda p: (R.comp(p, EV['emph1他们就用什么够不着就看扁']['L']), R.comp(p, EV['emph2来刷他们的虚拟存在感']['L'])))
row('chapter', 49.0, (80, 420, 70, 1010), ['#FFFFFF'], 25, lambda p: R.comp(p, R.chapter('留学家庭', (113, 110, 981, 386))))
row('popword', 44.45, (1040, 1220, 140, 910), ['#FDFC92'], 40, lambda p: (R.comp(p, R.pop_word('最稳', [167, 1066, 362, 1194])), R.comp(p, R.pop_word('最公平', [599, 1066, 883, 1194]))))
row('number', 19.0, (1100, 1290, 270, 880), ['#F3AB93'], 40, lambda p: R.comp(p, R.number_pop()))
row('cover_big', 0.0, (300, 640, 40, 300), ['#FAD7C7'], 30, lambda p: R.comp(p, R.place(*R.with_shadow(R.fit([('留学本质', '#FAD7C7')], R.F_AA, R.COVER_BIG_BOX), **R.STY['cover_big']), R.COVER_BIG_BOX[0], R.COVER_BIG_BOX[1])))
def cl(p):
    for segs, bx in [([('并非', '#FFFFFF'), ('镀金', '#E6CA6A')], R.COVER_L1_BOX), ([('而是', '#FFFFFF'), ('阶层重铸', '#E6CA6A')], R.COVER_L2_BOX)]:
        a, pad = R.with_shadow(R.fit(segs, R.F_AA, bx), **R.STY['cover_lines']); R.comp(p, R.place(a, pad, bx[0], bx[1]))
row('cover_lines', 0.0, (1170, 1470, 140, 940), ['#FFFFFF', '#E6CA6A'], 34, cl)
def tw(p):
    d = EV['typewriter']
    R.comp(p, d['q1'], 0.9); R.comp(p, d['q2'], 0.9)
    for chars, _, _ in d['tw']:
        for c in chars: R.comp(p, c)
row('typew', 10.0, (1060, 1620, 60, 1020), ['#FFFFFF', '#F1AA12', '#D9D9D9'], 35, tw)
W_ = max(r.shape[1] for r in out)
sheet = np.vstack([np.pad(r, ((0, 4), (0, W_ - r.shape[1]), (0, 0))) for r in out])
cv2.imwrite('/tmp/claude-0/compare.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
# cover
cov = R.build_cover(); ref = grab(0.0)
for nm,reg,cols in [('cov_big',(300,640,40,290),['#FAD7C7']),('cov_l2',(1305,1465,140,940),['#FFFFFF','#E6CA6A'])]:
    y0,y1,x0,x1=reg
    def sw(m):
        m=m.astype(np.uint8); cs,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        return 2*m.sum()/max(1,sum(cv2.arcLength(c,True) for c in cs))
    ga=clean(near(ref[y0:y1,x0:x1],cols,40),60); gb=clean(near(np.clip(cov,0,255).astype(np.uint8)[y0:y1,x0:x1],cols,40),60)
    print(nm,'stroke ref',round(sw(ga),2),'mine',round(sw(gb),2),'area',ga.sum(),gb.sum())
cv2.imwrite('/tmp/claude-0/cover_cmp.jpg', np.hstack([cv2.resize(ref, (540, 960)), cv2.resize(np.clip(cov, 0, 255).astype(np.uint8), (540, 960))]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(sheet.shape)
