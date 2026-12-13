import cv2, numpy as np, sys
ref = cv2.VideoCapture('/home/claude/ref/ref.mp4'); mine = cv2.VideoCapture('/home/claude/proj/video_hq.mp4')
def frames(cap, t0, n, step=1):
    out = []
    cap.set(1, int(round(t0 * 30)))
    for k in range(n * step):
        ok, f = cap.read()
        if k % step == 0 and ok: out.append(f)
    return out
def strip(name, tr, tm, n=12, step=1, w=150, cr=None, cm=None):
    rows = []
    for cap, t, lab, c in [(ref, tr, 'REF', cr), (mine, tm, 'MINE', cm)]:
        ims = []
        for k, f in enumerate(frames(cap, t, n, step)):
            if c: f = f[c[0]:c[1], c[2]:c[3]]
            h = int(w * f.shape[0] / f.shape[1])
            s = cv2.resize(f, (w, h)); cv2.putText(s, f'{lab} {t + k*step/30:.2f}', (3, 14), 0, 0.4, (0, 255, 0), 1); ims.append(s)
        rows.append(np.hstack(ims))
    img = np.vstack(rows)
    cv2.imwrite(f'/tmp/claude-0/strip_{name}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
S = {
 'punch_big': (1.10, 2.10, 12, 1),
 'tag': (1.73, 3.40, 8, 1),
 'gold': (5.80, 8.00, 14, 1),
 'golddim': (6.43, 8.90, 8, 1),
 'blurflash': (7.00, 9.70, 10, 1),
 'dissolve1': (8.83, 11.62, 14, 1),
 'number': (18.43, 23.08, 12, 1),
 'vblur': (26.63, 31.43, 12, 1),
 'emph1': (30.93, 36.40, 10, 1),
 'emph2': (32.53, 38.70, 14, 1),
 'flash_ch': (39.13, 41.98, 16, 1),
 'popword': (43.23, 47.28, 8, 1),
 'gongping': (43.97, 48.03, 8, 1),
 'chap2': (47.50, 52.05, 14, 1),
 'pullout': (2.60, 4.15, 12, 6),
 'slowpush': (12.37, 15.78, 12, 9),
 'endfade': (60.40, 69.95, 12, 1),
}
C = {
 'tag': ((1150,1550,150,930),(1380,1740,150,930)), 'gold': ((1100,1550,100,980),(1330,1780,100,980)), 'golddim': ((1150,1500,100,980),(1380,1730,100,980)),
 'number': ((1050,1420,200,900),(1330,1600,200,900)), 'emph1': ((1230,1530,80,1000),(1360,1700,80,1000)), 'emph2': ((1230,1530,80,1000),(1360,1700,80,1000)),
 'popword': ((1000,1420,100,980),(1150,1560,100,980)), 'gongping': ((1000,1420,100,980),(1150,1560,100,980)), 'chap2': ((0,700,0,1080),(0,700,0,1080)), 'flash_ch': ((0,700,0,1080),(0,700,0,1080)),
}
WID = {'tag':220,'gold':200,'golddim':220,'number':200,'emph1':240,'emph2':180,'popword':260,'gongping':260,'chap2':180,'flash_ch':160}
for k in (sys.argv[1:] or S):
    tr, tm, n, st = S[k]; cr, cm = C.get(k, (None, None)); strip(k, tr, tm, n, st, WID.get(k, 150), cr, cm)
print('ok')
