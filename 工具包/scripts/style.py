"""Reference style 「留学的本质并非是镀金_而是阶层重铸」— every number here was measured
frame-by-frame from the reference (1080x1920, 30 fps). Geometry is in REFERENCE coordinates (the
reference presenter is a medium shot); edl.py computes per-project DY offsets that move the lower text
group below the new presenter's chin, so nothing ever covers the face.
Do not "eyeball" changes here: re-measure with qa_compare.py against the reference first."""
import os
KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS = 1080, 1920, 30
COVER_FRAMES = 3                      # cover image = first 3 frames, then the talk starts

FONT = dict(
    aa=os.path.join(KIT, 'fonts/AaYanSong.ttf'),            # Aa研宋: title, subtitles, emphasis pair, number pop, cover
    fz=os.path.join(KIT, 'fonts/FZFengYaSong-B.ttf'),       # 方正风雅宋 Bold: big red word, gold italic, chapter, 最稳/最公平
    sm=os.path.join(KIT, 'fonts/SmileySans-Oblique.ttf'),   # 得意黑: typewriter quote, white tags, quote marks
    q=os.path.join(KIT, 'fonts/QMark-NotoSansCJK-Black.otf'),  # heavy '?' sticker
)

# ---------------------------------------------------------------- edit rhythm
PAUSE_PRE, PAUSE_KEEP = 0.02, 0.10    # every pause ends up <= 0.19 s (reference max pause 0.19 s)
VAD_DB, VAD_MERGE = -45.0, 0.10       # speech = 10 ms frames above -45 dBFS; gaps < 100 ms merged
TAIL_DB, TAIL_MAX = -62.0, 0.12       # keep decaying tail while > -62 dB (max 120 ms)
HEAD_DB, HEAD_MAX = -58.0, 0.04       # keep soft attack while > -58 dB (max 40 ms) — breaths (~-55 dB, flat) are dropped
ONSET_LAG = 0.09                      # SenseVoice token time + 0.09 s = acoustic onset of that character
SUB_DELAY = 0.03                      # subtitles switch ~1 frame after the word boundary
PUNCH_FRAMES = 7                      # all punch-in zooms are 7-frame LINEAR ramps
ZOOM_ANCHOR = (484, 1250)             # zoom about (face x, mouth/chin y) so the chin does not drop into the text zone

# ---------------------------------------------------------------- colours
C = dict(white='#FFFFFF', title_yel='#FFF68B', red='#A90C1F', gold='#F4C122', num='#F3AB93',
         emph1='#FFCCD4', emph2='#FF8984', tw_or='#F1AA12', pop='#FDFC92', tag_red='#A90C1F',
         tag_dark='#9E0F26', tag_bg=(245, 245, 245), cover_big='#FAD7C7', cover_gold='#E6CA6A',
         qmark='#E2DE98', quote='#D9D9D9', ai_label=232)

# ---------------------------------------------------------------- shadows (fitted per element, both sides, 6 distance bands)
# grow = dilate px, blur = gaussian sigma, off = (dx,dy) down-right, op = opacity
SHADOW = {
    'title':       dict(blur=5,   off=(5, 5),   op=0.90, grow=4),
    'sub':         dict(blur=3,   off=(2, 2),   op=0.90, grow=4),
    'cover_big':   dict(blur=9,   off=(20, 20), op=0.90, grow=4),   # long, far drop shadow
    'cover_lines': dict(blur=11,  off=(7, 7),   op=0.90, grow=6),
    'big_red':     None,                                            # reference big red word has NO shadow
    'gold':        dict(blur=8,   off=(9, 9),   op=0.90, grow=9),
    'emph':        dict(blur=4,   off=(4, 4),   op=0.80, grow=4),
    'chapter':     dict(blur=8,   off=(9, 9),   op=0.60, grow=9),
    'pop':         dict(blur=5,   off=(7, 7),   op=0.80, grow=6),
    'number':      dict(blur=4,   off=(4, 5),   op=0.50, grow=1),
    'typew':       dict(blur=2.5, off=(4, 4),   op=0.75, grow=1),
    'tag':         dict(blur=6,   off=(0, 3),   op=0.25, grow=0),
}

# ---------------------------------------------------------------- geometry (reference coordinates)
GEO = dict(
    title=dict(glyph_h=(100, 98), pitch=92.5, x1=132, top=(143, 253), max_w=1000),
    sub=dict(glyph_h=64, pitch=62, cy=1347, max_w=1000),
    big_red=dict(top=1212, h=254, per_char=195.7, cx=542.5),
    tag=dict(h=111, per_char=65, text_w=0.842, text_h=0.613, rad=8, cy_red=1333.5, cy_dark=1338.5),
    gold=dict(top=1225, h=208, per_char=170.25, cx=535.5, skew=12, squeeze=0.82, dim=0.38),
    number=dict(h=103, squeeze=0.81),                     # sits in the subtitle line (subtitle hidden meanwhile)
    qmark=dict(box=(452, 1092, 628, 1488), op=0.62),
    emph1=dict(glyph_h=70, pitch=65, cy=1312),
    emph2=dict(glyph_h=82, pitch=75, cy=1448),
    typew=dict(glyph_h=68, pitch=(56.5, 57), cy=(1251, 1356), q1=(100, 1082), q2=(902, 1536), quote_size=190,
               cursor=(26, 62), cursor_hold=0.17),
    chapter=dict(top=112, h=274, squeeze=0.76, cx=540, clip_y=515, max_w=1000),
    pop=dict(top=1066, h=128, squeeze=0.76, left_x=167, right_x1=883),
    cover=dict(big_h=278, big_w_per_char=241, l1_h=120, l2_h=139, gap=11, big_margin=10, line_margin=28, cx=540),
)

# ---------------------------------------------------------------- animation (frame-exact copies of the reference)
ANIM = dict(
    big_red_in=3, big_red_dx=60, big_red_mblur=45,          # slide in from right with horizontal motion blur
    tag_red_in=6, tag_red_dy=38,                            # fade in + slide down 38 px, ease-out
    gold_frames=13, gold_turn=450, gold_radius=200, gold_mblur=0.2,   # drum roll: copies on a cylinder, 4 per turn
    tag_dark_scale=(0.97, 4),                               # 1-frame half opacity, scale 97%->100% over 4 frames
    number_in=9, number_dy=90,                              # drop from 90 px above + fade, ease-out
    emph1_fade=8,                                           # line 1 fades in over 8 frames from shot start
    chapter_off=[321, 233, 163, 108, 67, 37, 18, 6, 0], chapter_delay=2, chapter_fade_out_end=0.26,
    pop_scale=[0.3, 0.65, 1.0, 1.0, 1.01], pop_perchar_starts='edges_first',   # 最公平: outer chars first, middle +2f
    end_fade=7,                                             # last 7 frames fade to black; title stays; sound hard-cuts
)
TW_L1 = [0, .10, .16, .30, .33, .36, .36, .53, .53, .56]   # typewriter per-char appear times (10 chars)
TW_L2 = [.63, .63, .63, .66, .73, .76, .93, .96, 1.0, 1.0, 1.16, 1.16, 1.20, 1.23, 1.26]   # (15 chars)

# ---------------------------------------------------------------- transitions (incoming B-roll only)
TRANS = dict(
    blurflash=dict(L=[1400, 900, 450], gain=[0.45, 1.75, 1.0]),      # 3 frames: vertical streak blur + dark/bright flash
    vblur=dict(L=[1800, 800, 450, 280, 170, 100, 50, 18]),           # 8 frames of decaying vertical streak blur
    flash=dict(A=[0.88, 0.80, 0.62, 0.48, 0.36, 0.27, 0.19, 0.13, 0.08, 0.04, 0.015, 0],
               L=[1400, 1100, 800, 560, 400, 280, 190, 120, 70, 35, 12, 0]),   # white flash + streak, 12 frames
    dissolve=13,                                                     # default dissolve frames (9-14 in reference)
)
BROLL_LOOK = dict(vig_inner=0.45, vig_strength=0.43, blur_r=(0.62, 1.25), bottom=0.75)   # corners ~57% brightness

# ---------------------------------------------------------------- layout safety for close-ups
LAYOUT = dict(sub_margin=103, big_margin=24, emph_margin=34, q_margin=4, chin_pct=(90, 97))   # tuned on 留学本质 v2 (accepted)

# ---------------------------------------------------------------- audio
AUDIO = dict(voice_chain='highpass=f=95:poles=2,equalizer=f=250:t=q:w=1:g=2,equalizer=f=3200:t=q:w=1.2:g=-3,'
                         'acompressor=threshold=-24dB:ratio=5:attack=4:release=70:makeup=8dB:knee=4,loudnorm=I=-10:LRA=4:TP=-1.5',
             final_lufs=-9.0, bgm_under_voice_db=20, bgm_semitones=-2,
             bgm=os.path.join(KIT, 'bgm/The_Long_Road_mixkit.mp3'))
S = lambda n: os.path.join(KIT, 'sfx', n)
# kind -> list of (file, align 'peak'|'onset', sample-peak dBFS, offset s). ROLL: = 10 clicks 65 ms apart
SFX = {
    'big_red_tag': [(S('whoosh_swell.mp3'), 'peak', -8, -0.05)],
    'gold':        [('ROLL:' + S('tick_click.mp3'), 'onset', -10, -0.05)],
    'gold_tag':    [(S('impact.mp3'), 'peak', -5, -0.03), (S('bass_hit.mp3'), 'peak', -9, -0.03)],
    'number':      [(S('ding.mp3'), 'onset', -7, -0.03)],
    'emph_a':      [(S('sweep_high.mp3'), 'peak', -7, 0.03)],
    'emph_b':      [(S('air_hit.mp3'), 'peak', -5, 0.0), (S('bass_hit.mp3'), 'peak', -10, 0.0)],
    'pop':         [(S('shutter.mp3'), 'onset', -3, 0.0)],
    'chapter_cut': [(S('tap.mp3'), 'onset', -8, 0.02)],
    'blurflash':   [(S('whoosh_fast.mp3'), 'peak', -8, 0.03)],
    'vblur':       [(S('air_sweep.mp3'), 'peak', -7, 0.03)],
    'flash':       [(S('whoosh_fast.mp3'), 'peak', -7, 0.02)],
}


def resolve(p, base):
    """plan paths: absolute, relative to the project folder, or using {DESKTOP} / {DOWNLOADS}
    (works both on the Mac VM, where they live under ~/mnt/, and on a normal machine)."""
    p = os.path.expanduser(p)
    for key, sub in (('{DESKTOP}', 'Desktop'), ('{DOWNLOADS}', 'Downloads')):
        if key in p:
            root = os.path.expanduser('~/mnt/' + sub)
            if not os.path.isdir(root): root = os.path.expanduser('~/' + sub)
            p = p.replace(key, root)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))
