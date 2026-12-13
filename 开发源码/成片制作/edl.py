# Build edit decision list for the 1:1 packaging replica
import json, numpy as np
FPS = 30
T0 = 0.1            # cover frame length (3 frames)
PAUSE = 0.10        # silence kept after each speech tail
PRE = 0.02

segs = json.load(open('segs45.json'))
toks = json.load(open('asr_tokens.json'))
ONS = 0.09          # token time -> acoustic onset

# merge overlapping segments
m = []
for s, e in segs:
    if m and s <= m[-1][1] + 0.01:
        m[-1][1] = max(m[-1][1], e)
    else:
        m.append([s, e])
segs = m

# stutter fix: "还真 ... 真的说不定" -> keep "还" only from first part
fixed = []
for s, e in segs:
    if abs(s - 77.64) < 0.05:
        fixed.append([s, 77.89])
    else:
        fixed.append([s, e])
segs = fixed

# kept source intervals
iv = []
for i, (s, e) in enumerate(segs):
    s0 = max(0, s - PRE)
    if i + 1 < len(segs):
        nxt = segs[i + 1][0] - PRE
        e1 = min(e + PAUSE, nxt) if not abs(e - 77.89) < 0.01 else e + 0.01
    else:
        e1 = e + 0.12
    iv.append([round(s0, 3), round(e1, 3)])
# new-time layout
t = T0
lay = []
for s, e in iv:
    lay.append({'src': [s, e], 'new': [round(t, 4), round(t + e - s, 4)]})
    t += e - s
TOTAL = t
print('intervals', len(lay), 'total', round(TOTAL, 2))
pauses = [lay[i + 1]['src'][0] - segs[i][1] for i in range(len(segs) - 1)]

def f(traw):
    """raw time -> new time (times in cut gaps snap to next interval start)"""
    for L in lay:
        s, e = L['src']
        if traw < s:
            return L['new'][0]
        if traw <= e:
            return L['new'][0] + traw - s
    return TOTAL

# token stream (drop the stuttered first '真')
chars = []
for c, tt in toks:
    if c == '真' and abs(tt - 77.80) < 0.02:
        continue
    chars.append((c, tt + ONS))
text = ''.join(c for c, _ in chars)
print(text)

_pos = {'i': 0}
def find(ph, start=None):
    i0 = _pos['i'] if start is None else start
    k = text.find(ph, i0)
    assert k >= 0, ph
    return k

def onset(ph, start=None):
    k = find(ph, start)
    return f(chars[k][1]), k

def seg_start_new(traw):
    for L in lay:
        s, e = L['src']
        if s - 0.001 <= traw + 0.25 and traw <= e:
            if traw - s < 0.3:
                return L['new'][0]
    return None

def cut_before(ph, start=None):
    k = find(ph, start)
    traw = chars[k][1]
    for L in lay:
        s, e = L['src']
        if s - 0.2 <= traw <= e and traw - s < 0.35:
            return round(L['new'][0], 4)
    return round(f(traw) - 0.05, 4)

def end_of(ph, start=None):
    """new time where the speech interval containing last char ends (excluding kept pause)"""
    k = find(ph, start) + len(ph) - 1
    traw = chars[k][1]
    for i, L in enumerate(lay):
        s, e = L['src']
        if s <= traw <= e:
            return round(L['new'][0] + (segs[i][1] - s), 4)
    return f(traw) + 0.2

def fr(x):
    return int(round(x * FPS))

# ---------------- shots ----------------
c = cut_before
shots = []
def A(name, t0, zoom):
    shots.append({'id': name, 'type': 'A', 't0': t0, 'zoom': zoom})
def B(name, t0, clip, tin='cut', dur=0, clip_in=0.0):
    shots.append({'id': name, 'type': 'B', 't0': t0, 'clip': clip, 'tin': tin, 'tin_dur': dur, 'clip_in': clip_in})

p_shuo = c('说留学生')
A('A1', T0, [[T0, 1.0], [p_shuo, 1.0], [p_shuo + 7 / FPS, 1.16]])
a2 = c('其实哈')
A('A2', a2, [[a2, 1.16], [a2 + 0.70, 1.16], [a2 + 0.70 + 1.87, 1.0]])
a3 = c('往往啊')
A('A3', a3, [[a3, 1.087]])
b1 = c('就留学其实')
B('B1', b1, 'B01_讲座', 'blurflash', 3 / FPS, 0.2)
b2 = b1 + 1.90
B('B2', b2, 'B02_毕业', 'dissolve', 13 / FPS, 0.5)
a4 = c('很扎心哈')
A('A4', a4, [[a4, 1.0]])
a5 = c('就你知道全国')
A('A5', a5, [[a5, 1.0], [a5 + 3.2, 1.0 + 0.025 * 3.2]])
b3 = c('就在北京')
B('B3', b3, 'B03_北京', 'cut', 0, 0.0)
b4 = onset('上海')[0] - 0.30
B('B4', b4, 'B04_上海', 'dissolve', 13 / FPS, 0.3)
a5b = c('我跟你说')
A('A5b', a5b, [[a5b, 1.087]])
a6 = c('那现在网上为什么')
A('A6', a6, [[a6, 1.0]])
a7 = c('因为互联网')
A('A7', a7, [[a7, 1.0], [a7 + 2.24, 1.086]])
b5 = c('一个月薪三千')
B('B5', b5, 'B05_女生手机', 'vblur', 8 / FPS, 0.5)
b6 = onset('看不起一个')[0] - 0.05
B('B6', b6, 'B06_开会', 'dissolve', 14 / FPS, 0.3)
a8 = c('他们就用什么')
p_lai = c('来刷他们')
A('A8', a8, [[a8, 1.0], [p_lai, 1.0], [p_lai + 7 / FPS, 1.114]])
a9 = c('那要是普通家庭')
A('A9', a9, [[a9, 1.0]])
b7 = c('咱别多想')
B('B7', b7, 'B07_教室', 'flash', 12 / FPS, 0.3)
b8 = onset('高考虽然')[0] + 0.20
B('B8', b8, 'B08_手写', 'dissolve', 11 / FPS, 0.5)
a11 = c('那如果恰好')
A('A11', a11, [[a11, 1.0]])
b9 = c('当然我们很幸运')
B('B9', b9, 'B09_母女手机', 'cut', 0, 0.3)
b10 = onset('给我们选择')[0] - 0.20
B('B10', b10, 'B10_飞机', 'dissolve', 9 / FPS, 0.0)
a12 = c('这条路走得好')
p_zou = c('走的不好')
A('A12', a12, [[a12, 1.0], [p_zou, 1.0], [p_zou + 7 / FPS, 1.083]])
a13 = c('那留学生是不是')
A('A13', a13, [[a13, 1.0]])
b11 = c('我觉得龟兔')
B('B11', b11, 'B11_乌龟', 'cut', 0, 0.3)
b12 = onset('就是谁走到')[0] - 0.20
B('B12', b12, 'B12_马拉松', 'dissolve', 12 / FPS, 0.3)
a14 = onset('谁会赢')[0] - 0.06
A('A14', a14, [[a14, 1.0], [TOTAL, 1.0 + 0.024 * (TOTAL - a14)]])
BZ = {'B1': [1.0, 1.015, 'easeout'], 'B2': [1.0, 1.22, 'linear'], 'B3': [1.0, 1.022, 'linear'], 'B6': [1.04, 1.0, 'linear'],
      'B11': [1.0, 1.05, 'linear'], 'B12': [1.0, 1.05, 'linear']}
for s_ in shots:
    if s_['id'] in BZ: s_['bzoom'] = BZ[s_['id']]
END = TOTAL
for i, s in enumerate(shots):
    s['t1'] = shots[i + 1]['t0'] if i + 1 < len(shots) else END
    if shots[i]['type'] == 'B' and i + 1 < len(shots) and shots[i + 1].get('tin') == 'dissolve':
        s['t1'] = shots[i + 1]['t0'] + shots[i + 1]['tin_dur']

# ---------------- subtitles ----------------
SUBS = [
    ('现在网上都在骂留学生', None),
    ('其实哈', None), ('在中国骂留学生最凶的这批人', None),
    ('往往啊', None),
    ('很扎心哈', None), ('就你知道全国', None), ('能够出国的人占多少吗', None),
    ('就在北京上海', '就在北京', '上海'), ('能让孩子出国留学的家庭', None), ('我跟你说', None),
    ('那现在网上为什么还有那么多人', None), ('动不动就骂留学生太水', None),
    ('因为互联网最大本事', None), ('就是让你瞧不上', None), ('你本来够不着的生活呀', None),
    ('一个月薪3000的人', '一个月薪三千的人'), ('也敢看不起一个毕业回来', None), ('年薪几十万的留学生', None),
    ('那要是普通家庭的孩子', None),
    ('咱别多想', None), ('踏踏实实的就走高考这条路', None),
    ('高考虽然很辛苦', None), ('但它一定是最稳最公平的', '但他一定是最稳最公平的'),
    ('那如果恰好', None), ('我们是在这0.7%的家庭里', '我们是在这百分之零点七的家庭里'),
    ('当然我们很幸运', None), ('家长用资源给我们选择了一条捷径', None),
    ('那留学生', None), ('是不是就比普通家庭的孩子', None), ('更容易成功一些呢', None),
    ('我觉得龟兔赛跑吧', None), ('就是谁走到最后谁会赢', None), ('还真的说不定', None),
]
subs = []
for item in SUBS:
    disp, key = item[0], item[1]
    key = key or disp
    k = find(key)
    _pos['i'] = k + 1
    kend = k + len(key) - 1
    if len(item) > 2:
        kend = find(item[2], k) + len(item[2]) - 1
    st = cut_before(key, k)
    on = f(chars[k][1])
    st = st + 0.03 if abs(st - on) > 0.06 and st < on else on + 0.03
    subs.append({'text': disp, 'key': key, 't0': round(st, 4), 'k': k, 'kend': kend})
for i, s in enumerate(subs):
    e_speech = None
    traw = chars[s['kend']][1]
    for j, L in enumerate(lay):
        if L['src'][0] <= traw <= L['src'][1]:
            e_speech = L['new'][0] + (segs[j][1] - L['src'][0]) + 0.05
    nxt = subs[i + 1]['t0'] if i + 1 < len(subs) else END
    s['t1'] = round(nxt if nxt - e_speech < 0.35 else e_speech, 4)
_pos['i'] = 0

# ---------------- overlay events ----------------
ev = []
def E(kind, t0, t1, **kw):
    d = {'kind': kind, 't0': round(t0, 4), 't1': round(t1, 4)}
    d.update(kw); ev.append(d)

sh = {s['id']: s for s in shots}
# 1. big keyword 留学生 + tag 不值钱了
k_lxs = onset('留学生', find('说留学生'))[0]
E('big_red', k_lxs - 0.03, sh['A1']['t1'], text='留学生')
t_tag = onset('不值钱')[0]
E('tag_red', t_tag - 0.05, sh['A1']['t1'], text='不值钱了')
# 2. 是离留学 / 最远的人
t_shi = onset('是离留学')[0]
t_zy = onset('最远的人')[0]
E('gold_italic', t_shi - 0.05, sh['A3']['t1'], text='是离留学', dim_at=t_zy - 0.03)
E('tag_dark', t_zy - 0.03, sh['A3']['t1'], text='最远的人')
# 3. typewriter quote over B1/B2
E('typewriter', sh['B1']['t0'], sh['B2']['t1'], lines=[[['留学从来不是', '#FFFFFF'], ['教育选择', '#F1AA12']], [['本质上其实就是', '#FFFFFF'], ['家庭阶层的分水岭', '#F1AA12']]])
# 4. number pop
t_num = onset('百分之二十')[0]
E('number_pop', t_num - 0.03, sh['A5b']['t1'], text='20%都不到')
# 5. question stickers
for sid in ['A6', 'A9', 'A13']:
    E('qmark', sh[sid]['t0'], sh[sid]['t1'])
# 6. emphasis 1
E('emph1', sh['A8']['t0'], sh['A8']['t1'], text='他们就用什么够不着就看扁')
E('emph2', p_lai + 0.03, sh['A8']['t1'], text='来刷他们的虚拟存在感')
# 7. chapter 普通家庭 on B7..B8
E('chapter', sh['B7']['t0'], sh['B8']['t1'], text='普通家庭', fade_out=0.22)
t_zw = onset('最稳')[0]
t_zgp = onset('最公平')[0]
E('pop_word', t_zw, sh['B8']['t1'], text='最稳', box=[167, 1066, 362, 1194], mode='whole')
E('pop_word', t_zgp + 0.03, sh['B8']['t1'], text='最公平', box=[599, 1066, 883, 1194], mode='perchar')
# 8. chapter 留学家庭 on B9..B10
E('chapter', sh['B9']['t0'], sh['B10']['t1'], text='留学家庭', fade_out=0)
# 9. emphasis 2
E('emph1', sh['A12']['t0'], sh['A12']['t1'], text='这条路走得好事半功倍')
E('emph2', p_zou + 0.03, sh['A12']['t1'], text='走的不好事倍功半')

# subtitles hidden while big keyword / number pop / emphasis lines on screen, or typewriter
hide = [(e['t0'], e['t1']) for e in ev if e['kind'] in ('big_red', 'gold_italic', 'number_pop', 'emph1', 'typewriter')]
subs2 = []
for s in subs:
    a, b = s['t0'], s['t1']
    for h0, h1 in hide:
        if h0 <= a + 0.05 and b <= h1 + 0.05:
            a = b
        elif h0 <= a + 0.05 < h1:
            a = h1
        elif a < h0 < b:
            b = min(b, h0)
    if b - a > 0.1:
        s2 = dict(s); s2['t0'] = round(a, 4); s2['t1'] = round(b, 4); subs2.append(s2)

# ---------------- SFX ----------------
MK = '/home/claude/proj/sfx_mk/'
# (file, anchor time, align 'peak'|'onset', target sample peak dBFS)
sfx = [
    (MK + 'mk1492_Cinematic_whoosh_fast_transition.mp3', t_tag - 0.05, 'peak', -8),   # 噪声涌起 -> 不值钱了
    ('ROLL:' + MK + 'mk1117_Classic_click.mp3', t_shi - 0.05, 'onset', -10),         # 滚动咔哒x10 -> 是离留学
    (MK + 'mk2150_Impact_of_a_blow.mp3', t_zy - 0.03, 'peak', -5),                    # 重击 -> 最远的人
    (MK + 'mk2299_Short_bass_hit.mp3', t_zy - 0.03, 'peak', -9),
    (MK + 'mk586_Attention_bell_ding.mp3', t_num - 0.03, 'onset', -7),                # 叮 -> 20%都不到
    (MK + 'mk174_Fast_sweep_transition.mp3', p_lai + 0.03, 'peak', -7),              # 唰 -> 红字金句1 + 快推
    (MK + 'mk1490_Fast_whoosh_transition.mp3', sh['B7']['t0'] + 0.02, 'peak', -7),    # 闪白转场 + 普通家庭
    (MK + 'mk1430_Camera_shutter_hard_click.mp3', t_zw, 'onset', -3),                 # 快门 -> 最稳
    (MK + 'mk1430_Camera_shutter_hard_click.mp3', t_zgp + 0.03, 'onset', -3),         # 快门 -> 最公平
    (MK + 'mk2585_On_or_off_light_switch_tap.mp3', sh['B9']['t0'] + 0.02, 'onset', -8),  # 轻点 -> 留学家庭
    (MK + 'mk2161_Air_in_a_hit.mp3', p_zou, 'peak', -5),                             # 重击+唰 -> 红字金句2 + 快推
    (MK + 'mk2299_Short_bass_hit.mp3', p_zou, 'peak', -10),
    (MK + 'mk1490_Fast_whoosh_transition.mp3', sh['B1']['t0'] + 0.03, 'peak', -8),   # 模糊闪转场
    (MK + 'mk168_Fast_air_sweep_transition.mp3', sh['B5']['t0'] + 0.03, 'peak', -7), # 竖向模糊转场
]
out = {'fps': FPS, 'T0': T0, 'total': round(END, 4), 'nframes': fr(END), 'intervals': lay, 'shots': shots,
       'subs': subs2, 'events': ev, 'sfx': [{'file': a, 't': round(b, 4), 'align': c, 'peak_db': d} for a, b, c, d in sfx],
       'anchor': [484, 1250]}
json.dump(out, open('edl.json', 'w'), ensure_ascii=False, indent=1)
for s in shots:
    print(f"{s['id']:4s} {s['type']} {s['t0']:6.2f}-{s['t1']:6.2f} ({s['t1']-s['t0']:.2f}) {s.get('clip','')} {s.get('tin','')}")
print('---subs')
for s in subs2:
    print(f"{s['t0']:6.2f}-{s['t1']:6.2f} {s['text']}")
print('---events')
for e in ev:
    print(f"{e['kind']:12s} {e['t0']:6.2f}-{e['t1']:6.2f} {e.get('text','')}")
print('---sfx', [(a.split('/')[-1][:14], round(b, 2)) for a, b, c, d in sfx])
print('max pause kept', round(max(pauses), 3))
