"""Step 2 — conform downloaded B-roll to 1080x1920 30 fps (cover-crop), trimmed.
Usage: python3 prep_broll.py <project_dir>
plan.json "broll_sources": {"B01_讲座": {"src": "/path/to/download.mp4", "ss": 0.3, "dur": 6}, ...}"""
import os, sys, json, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S
P = os.path.abspath(sys.argv[1]); plan = json.load(open(os.path.join(P, 'plan.json'))); od = S.resolve(plan.get('broll_dir', 'broll'), P); os.makedirs(od, exist_ok=True)
for name, s in plan.get('broll_sources', {}).items():
    o = os.path.join(od, name + '.mp4')
    if os.path.exists(o): continue
    src = S.resolve(s['src'], P)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(s.get('ss', 0.3)), '-t', str(s.get('dur', 6)), '-i', src, '-an', '-vf',
                    'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', o], check=True)
    print('prepared', name)
