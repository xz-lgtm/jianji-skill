"""Step 3 — build the edit decision list from plan.json + analysis.
Usage: python3 edl.py <project_dir>      -> <project_dir>/work/edl.json (+ printed timeline)
Everything is anchored to WORDS (ASR char times), so the reference rhythm transfers to any read of the script.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

P = os.path.abspath(sys.argv[1]); WK = os.path.join(P, 'work')
plan = json.load(open(os.path.join(P, 'plan.json')))
FPS = S.FPS; T0 = S.COVER_FRAMES / FPS
segs = json.load(open(os.path.join(WK, 'segs.json')))
toks = json.load(open(os.path.join(WK, 'asr_tokens.json')))
faces = {int(k): v for k, v in json.load(open(os.path.join(WK, 'faces.json'))).items()}
info = json.load(open(os.path.join(WK, 'info.json')))
fix = plan.get('fixes', {})

# ---------------------------------------------------------------- speech fixes (stutters / retakes): remove raw ranges
nopause = set()
for a, b in fix.get('cut', []):
    out = []
    for s, e in segs:
        if e <= a or s >= b: out.append([s, e]); continue
        if s < a: out.append([s, a]); nopause.add(round(a, 3))
        if e > b: out.append([b, e])
    segs = out

# ---------------------------------------------------------------- kept intervals -> new timeline
iv = []
for i, (s, e) in enumerate(segs):
    s0 = max(0, s - S.PAUSE_PRE)
    if i + 1 < len(segs):
        e1 = e + 0.01 if round(e, 3) in nopause else min(e + S.PAUSE_KEEP, segs[i + 1][0] - S.PAUSE_PRE)
    else:
        e1 = min(e + 0.12, info['dur'])
    iv.append([round(s0, 3), round(e1, 3)])
t = T0; lay = []
for s, e in iv:
    lay.append({'src': [s, e], 'new': [round(t, 4), round(t + e - s, 4)]}); t += e - s
TOTAL = END = t

def f(traw):
    for L in lay:
        s, e = L['src']
        if traw < s: return L['new'][0]
        if traw <= e: return L['new'][0] + traw - s
    return TOTAL

drops = fix.get('drop_tokens', [])
chars = [(c, tt + S.ONSET_LAG) for c, tt in toks if not any(c == d[0] and abs(tt - d[1]) < 0.02 for d in drops)]
text = ''.join(c for c, _ in chars)
print(text)

def find(ph, start=0):
    k = text.find(ph, start)
    if k < 0: raise SystemExit(f'phrase not found in ASR text after index {start}: {ph}')
    return k
def onset_k(k): return f(chars[k][1])
def cut_k(k):
    traw = chars[k][1]
    for L in lay:
        s, e = L['src']
        if s - 0.2 <= traw <= e and traw - s < 0.35: return round(L['new'][0], 4)
    return round(f(traw) - 0.05, 4)

# ---------------------------------------------------------------- shots
shots = []; ptr = 0; shot_k = {}
for sp in plan['shots']:
    at = sp['at']
    if at == '@start': t0 = T0; k = 0
    elif isinstance(at, str) and at.startswith('+'): t0 = shots[-1]['t0'] + float(at[1:]); k = shot_k[shots[-1]['id']]
    else:
        k = find(at, ptr); ptr = k
        t0 = onset_k(k) + sp.get('offset', 0) if sp.get('align') == 'onset' else cut_k(k) + sp.get('offset', 0)
    t0 = round(t0, 4); shot_k[sp['id']] = k
    sh = {'id': sp['id'], 'type': sp['type'], 't0': t0}
    if sp['type'] == 'B':
        tin = sp.get('tin', 'cut'); nfr = sp.get('tin_frames', {'dissolve': S.TRANS['dissolve'], 'blurflash': 3, 'vblur': 8, 'flash': 12}.get(tin, 0))
        sh.update(clip=sp['clip'], tin=tin, tin_dur=nfr / FPS, clip_in=sp.get('clip_in', 0.3))
        if sp.get('bzoom'): sh['bzoom'] = sp['bzoom']
    else:
        sh['zoom_spec'] = sp.get('zoom', [['static', 1.0]])
    shots.append(sh)
for i, s in enumerate(shots):
    s['t1'] = shots[i + 1]['t0'] if i + 1 < len(shots) else END
    if s['type'] == 'B' and i + 1 < len(shots) and shots[i + 1].get('tin') == 'dissolve':
        s['t1'] = shots[i + 1]['t0'] + shots[i + 1]['tin_dur']
def zoom_kf(sh):
    t0 = sh['t0']; kf = []
    for z in sh.pop('zoom_spec'):
        if z[0] == 'static': kf = [[t0, z[1]]]
        elif z[0] == 'punch':
            p = cut_k(find(z[1], shot_k[sh['id']])); kf = [[t0, 1.0], [p, 1.0], [p + S.PUNCH_FRAMES / FPS, z[2]]]
        elif z[0] == 'hold_pull': kf = [[t0, z[1]], [t0 + z[2], z[1]], [t0 + z[2] + z[3], 1.0]]
        elif z[0] == 'push': kf = [[t0, 1.0], [t0 + z[2], 1.0 + z[1] * z[2]]]
        elif z[0] == 'push_to_end': kf = [[t0, 1.0], [END, 1.0 + z[1] * (END - t0)]]
    return [[round(a, 4), round(b, 5)] for a, b in kf]
for sh in shots:
    if sh['type'] == 'A': sh['zoom'] = zoom_kf(sh)
SH = {s['id']: s for s in shots}

# ---------------------------------------------------------------- subtitles
subs = []; ptr = 0
for item in plan['subs']:
    disp = item[0]; key = item[1] if len(item) > 1 and item[1] else disp
    k = find(key, ptr); ptr = k + 1
    kend = k + len(key) - 1
    if len(item) > 2 and item[2]: kend = find(item[2], k) + len(item[2]) - 1
    st = cut_k(k); on = onset_k(k)
    st = st + S.SUB_DELAY if abs(st - on) > 0.06 and st < on else on + S.SUB_DELAY
    subs.append({'text': disp, 't0': round(st, 4), 'kend': kend})
for i, s in enumerate(subs):
    traw = chars[s['kend']][1]; e_speech = f(traw) + 0.2
    for j, L in enumerate(lay):
        if L['src'][0] <= traw <= L['src'][1]: e_speech = L['new'][0] + (segs[j][1] - L['src'][0]) + 0.05
    nxt = subs[i + 1]['t0'] if i + 1 < len(subs) else END
    s['t1'] = round(nxt if nxt - e_speech < 0.35 else e_speech, 4)

# ---------------------------------------------------------------- overlay events + their sound effects
ev = []; sfx = []; emph_n = 0
def E(kind, t0, t1, **kw):
    d = {'kind': kind, 't0': round(t0, 4), 't1': round(t1, 4)}; d.update(kw); ev.append(d)
def X(kind, t):
    if kind in plan.get('sfx_off', []): return
    for fn, al, dbv, off in S.SFX[kind]: sfx.append({'file': fn, 't': round(t + off, 4), 'align': al, 'peak_db': dbv, 'kind': kind})
def ev_k(e, ph):
    base = shot_k[e['shot']] if e.get('shot') in shot_k else 0
    if e.get('after'): base = find(e['after'], base)
    return find(ph, base)
for e in plan['events']:
    k = e['kind']
    if k == 'big_red':
        sh = SH[e['shot']]; E('big_red', onset_k(ev_k(e, e['at'])) - 0.03, sh['t1'], text=e['text'])
        if e.get('tag'):
            tt = onset_k(find(e['tag']['at'], ev_k(e, e['at']))); E('tag_red', tt - 0.05, sh['t1'], text=e['tag']['text']); X('big_red_tag', tt)
    elif k == 'gold':
        sh = SH[e['shot']]; kk = ev_k(e, e['at']); tg = onset_k(kk)
        tz = onset_k(find(e['tag']['at'], kk)) if e.get('tag') else None
        E('gold_italic', tg - 0.05, sh['t1'], text=e['text'], dim_at=(tz - 0.03) if tz else 1e9); X('gold', tg)
        if tz: E('tag_dark', tz - 0.03, sh['t1'], text=e['tag']['text']); X('gold_tag', tz)
    elif k == 'typewriter':
        E('typewriter', SH[e['shots'][0]]['t0'], SH[e['shots'][-1]]['t1'], lines=e['lines'])
    elif k == 'number':
        sh = SH[e['shot']]; tn = onset_k(ev_k(e, e['at'])); E('number_pop', tn - 0.03, sh['t1'], text=e['text']); X('number', tn)
    elif k == 'qmark':
        sh = SH[e['shot']]; E('qmark', sh['t0'], sh['t1'])
    elif k == 'emph':
        sh = SH[e['shot']]; p = cut_k(ev_k(e, e['line2_at']))
        E('emph1', sh['t0'], sh['t1'], text=e['line1']); E('emph2', p + 0.03, sh['t1'], text=e['line2'])
        X(e.get('sfx', 'emph_a' if emph_n % 2 == 0 else 'emph_b'), p); emph_n += 1
    elif k == 'chapter':
        s0, s1 = SH[e['shots'][0]], SH[e['shots'][-1]]
        E('chapter', s0['t0'], s1['t1'], text=e['text'], fade_out=e.get('fade_out', 0))
        if s0.get('tin') == 'cut': X('chapter_cut', s0['t0'])
    elif k == 'pop':
        sh = SH[e['shot']]; words = e['words']
        for i, w in enumerate(words):
            tp = onset_k(ev_k(e, w['at'])) + w.get('delay', 0)
            E('pop_word', tp, sh['t1'], text=w['text'], mode=w.get('mode', 'whole'), slot=i, nslots=len(words)); X('pop', tp)
for sh in shots:
    if sh['type'] == 'B' and sh['tin'] in ('blurflash', 'vblur', 'flash'): X(sh['tin'], sh['t0'])
for a in plan.get('sfx_extra', []):
    sfx.append({'file': a[0], 't': a[1], 'align': a[2], 'peak_db': a[3], 'kind': 'extra'})

hide = [(e['t0'], e['t1']) for e in ev if e['kind'] in ('big_red', 'gold_italic', 'number_pop', 'emph1', 'typewriter')]
subs2 = []
for s in subs:
    a, b = s['t0'], s['t1']
    for h0, h1 in hide:
        if h0 <= a + 0.05 and b <= h1 + 0.05: a = b
        elif h0 <= a + 0.05 < h1: a = h1
        elif a < h0 < b: b = min(b, h0)
    if b - a > 0.1: subs2.append({'text': s['text'], 't0': round(a, 4), 't1': round(b, 4)})

# ---------------------------------------------------------------- layout: keep every lower text below the chin, title above
fk = np.array(sorted(faces)); fps_src = info['fps']
med = lambda key: float(np.median([v[key] for v in faces.values()]))
AX = round(med('cx')); AY = round(med('mouth') + 0.6 * (med('bot') - med('mouth')))
def face_at(tsrc): return faces[int(fk[np.argmin(np.abs(fk - tsrc * fps_src))])]
def zoom_at(sh, t):
    kf = sh['zoom']
    if t <= kf[0][0]: return kf[0][1]
    for (a0, z0), (a1, z1) in zip(kf, kf[1:]):
        if a0 <= t <= a1: return z0 + (z1 - z0) * (t - a0) / max(1e-6, a1 - a0)
    return kf[-1][1]
chins = []
for sh in shots:
    if sh['type'] != 'A': continue
    for fi in range(int(sh['t0'] * FPS), int(sh['t1'] * FPS)):
        tt = fi / FPS
        ts = next((L['src'][0] + tt - L['new'][0] for L in lay if L['new'][0] <= tt < L['new'][1]), None)
        if ts is None: continue
        fc = face_at(ts); z = zoom_at(sh, tt); chins.append(AY + (fc['bot'] - AY) * z)
c90, c97 = np.percentile(chins, S.LAYOUT['chin_pct'])
G = S.GEO; Lm = S.LAYOUT
SUB_CY = max(G['sub']['cy'], round(c90 + Lm['sub_margin']))
DY_SUB = SUB_CY - G['sub']['cy']
layout = dict(anchor=[AX, AY], chin_p90=round(float(c90)), chin_p97=round(float(c97)), SUB_CY=SUB_CY, DY_SUB=DY_SUB,
              DY_BIG=max(DY_SUB, round(c97 - G['big_red']['top'] + Lm['big_margin'])),
              DY_EMPH=max(DY_SUB, round(c90 + Lm['emph_margin'] - 1276)),
              DY_Q=max(DY_SUB, round(c97 + Lm['q_margin'] - G['qmark']['box'][1])))
layout.update(plan.get('layout', {}))
# cover: big word above the hair, two lines below the chin (measured on the cover frame)
cs = plan['cover'].get('src', 0.0); fc = face_at(cs); hair = fc['top'] - 0.30 * (fc['bot'] - fc['top'])
cg = G['cover']
big_bot = min(hair - cg['big_margin'], 620); l1_top = fc['bot'] + cg['line_margin']
layout['cover'] = dict(src=cs, big_top=round(big_bot - cg['big_h']), l1_top=round(l1_top),
                       l2_top=round(l1_top + cg['l1_h'] + cg['gap']), hair=round(hair), chin=round(fc['bot']))
layout.update({k: v for k, v in plan.get('layout', {}).items() if k == 'cover'})

out = {'fps': FPS, 'T0': T0, 'total': round(END, 4), 'nframes': int(round(END * FPS)), 'raw': S.resolve(plan['raw'], P),
       'raw_fps': fps_src, 'broll_dir': S.resolve(plan.get('broll_dir', 'broll'), P), 'intervals': lay, 'shots': shots, 'subs': subs2,
       'events': ev, 'sfx': sfx, 'layout': layout, 'title': plan['title'], 'cover': plan['cover'],
       'label': plan.get('label'), 'bgm': S.resolve(plan['bgm'], P) if plan.get('bgm') else None, 'bgm_semitones': plan.get('bgm_semitones', S.AUDIO['bgm_semitones'])}
json.dump(out, open(os.path.join(WK, 'edl.json'), 'w'), ensure_ascii=False, indent=1)
print(f'total {END:.2f}s  frames {out["nframes"]}  layout {layout}')
for s in shots:
    print(f"{s['id']:5s} {s['type']} {s['t0']:6.2f}-{s['t1']:6.2f} ({s['t1'] - s['t0']:.2f}) {s.get('clip', '')} {s.get('tin', '')} {s.get('zoom', '')}")
for s in subs2: print(f"   sub {s['t0']:6.2f}-{s['t1']:6.2f} {s['text']}")
for e in ev: print(f"   {e['kind']:12s} {e['t0']:6.2f}-{e['t1']:6.2f} {e.get('text', '')}")
print('   sfx', [(os.path.basename(x['file'])[:12], x['t']) for x in sfx])
