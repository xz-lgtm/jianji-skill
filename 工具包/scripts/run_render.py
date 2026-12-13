"""Step 4b — render the whole video (or only changed parts) in parallel chunks, safely inside one
device_bash call (default budget 160 s). Run it repeatedly until it prints 'ALL CHUNKS DONE'.
Usage: python3 run_render.py <project_dir> [--workers 3] [--chunk 60] [--budget 160] [--redo 12.0-15.5 ...]
  --redo a-b   delete the chunks overlapping seconds a..b so only those get re-rendered (revisions!)"""
import os, sys, json, time, subprocess, glob, argparse
ap = argparse.ArgumentParser(); ap.add_argument('proj'); ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--chunk', type=int, default=60); ap.add_argument('--budget', type=float, default=160); ap.add_argument('--redo', nargs='*', default=[])
a = ap.parse_args(); P = os.path.abspath(a.proj); WK = os.path.join(P, 'work'); PD = os.path.join(WK, 'parts'); os.makedirs(PD, exist_ok=True)
E = json.load(open(os.path.join(WK, 'edl.json'))); NF = E['nframes']; C = a.chunk
for r in a.redo:
    t0, t1 = [float(x) for x in r.split('-')]
    for s in range(0, NF, C):
        if s / 30 <= t1 and (s + C) / 30 >= t0:
            fp = os.path.join(PD, f'part_{s:05d}.mp4')
            if os.path.exists(fp): os.remove(fp); print('redo chunk', s)
sp = os.path.join(WK, 'speed.json'); spf = json.load(open(sp))['s_per_frame'] if os.path.exists(sp) else 0.6
todo = [s for s in range(0, NF, C) if not os.path.exists(os.path.join(PD, f'part_{s:05d}.mp4'))]
for f in glob.glob(os.path.join(PD, '*.tmp.mp4')): os.remove(f)
T = time.time(); run = []; done_t = []
render = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'render.py')
while todo or run:
    run = [(p, s, t) for p, s, t in run if p.poll() is None or done_t.append((s, time.time() - t, p.returncode)) and False]
    est = spf * C * 1.25 + 8
    while todo and len(run) < a.workers and time.time() - T + est < a.budget:
        s = todo.pop(0); e = min(NF, s + C)
        p = subprocess.Popen([sys.executable, render, P, 'range', str(s), str(e), os.path.join(PD, f'part_{s:05d}.mp4')], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        run.append((p, s, time.time()))
    if not run: break
    time.sleep(0.5)
ok = [d for d in done_t if d[2] == 0]
if ok:
    json.dump({'s_per_frame': max(0.05, sum(d[1] / min(C, NF - d[0]) for d in ok) / len(ok))}, open(sp, 'w'))
left = [s for s in range(0, NF, C) if not os.path.exists(os.path.join(PD, f'part_{s:05d}.mp4'))]
print(f'rendered {len(ok)} chunks in {time.time() - T:.0f}s; failed {len(done_t) - len(ok)}; remaining {len(left)} of {len(range(0, NF, C))}')
print('ALL CHUNKS DONE' if not left else 'run again to continue')
