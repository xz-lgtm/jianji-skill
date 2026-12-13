"""QA — put reference frames and our frames side by side (animation / transition / zoom checks).
Usage: python3 qa_compare.py <ref.mp4> <mine.mp4> <out_dir> name=ref_t:my_t:n[:y0,y1,x0,x1[:y0,y1,x0,x1]] ...
Example: gold=5.80:8.02:9:950,1750,60,1020:1180,1980,60,1020"""
import os, sys, cv2, numpy as np
ref, mine, od = cv2.VideoCapture(sys.argv[1]), cv2.VideoCapture(sys.argv[2]), sys.argv[3]; os.makedirs(od, exist_ok=True)
def grab(cap, t, n):
    cap.set(1, int(round(t * 30))); return [cap.read()[1] for _ in range(n)]
for spec in sys.argv[4:]:
    name, rest = spec.split('='); p = rest.split(':'); tr, tm, n = float(p[0]), float(p[1]), int(p[2])
    cr = [int(v) for v in p[3].split(',')] if len(p) > 3 else [0, 1920, 0, 1080]; cm = [int(v) for v in p[4].split(',')] if len(p) > 4 else cr
    rows = []
    for cap, t, lab, c in [(ref, tr, 'R', cr), (mine, tm, 'M', cm)]:
        ims = []
        for k, f in enumerate(grab(cap, t, n)):
            if f is None: f = np.zeros((1920, 1080, 3), np.uint8)
            f = f[c[0]:c[1], c[2]:c[3]]; w = 200; s = cv2.resize(f, (w, int(w * f.shape[0] / f.shape[1])))
            cv2.putText(s, f'{lab}{t + k / 30:.2f}', (3, 16), 0, 0.5, (0, 255, 0), 1); ims.append(s)
        rows.append(np.hstack(ims))
    hmax = max(r.shape[1] for r in rows); img = np.vstack([np.pad(r, ((0, 4), (0, hmax - r.shape[1]), (0, 0))) for r in rows])
    cv2.imwrite(os.path.join(od, f'{name}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 85]); print('wrote', name)
