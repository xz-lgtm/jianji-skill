"""Step 6 — join the rendered chunks, add the mastered sound, write the deliverable (Desktop).
Usage: python3 finalize.py <project_dir> <out.mp4> [--copy]
Default re-encodes once (x264 crf 20, ~3-5 Mbps, small enough to upload); --copy just joins the chunks (bigger, faster)."""
import os, sys, json, glob, subprocess, time
P = os.path.abspath(sys.argv[1]); WK = os.path.join(P, 'work'); out = os.path.abspath(sys.argv[2]); T = time.time()
E = json.load(open(os.path.join(WK, 'edl.json')))
parts = [p for p in sorted(glob.glob(os.path.join(WK, 'parts', 'part_*.mp4'))) if not p.endswith('.tmp.mp4')]
lst = os.path.join(WK, 'parts.txt'); open(lst, 'w').write(''.join(f"file '{p}'\n" for p in parts))
vc = ['-c:v', 'copy'] if '--copy' in sys.argv else ['-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p']
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-i', os.path.join(WK, 'a_final.wav'),
                '-map', '0:v', '-map', '1:a'] + vc + ['-c:a', 'aac', '-b:a', '192k', '-ar', '44100', '-shortest', '-movflags', '+faststart', out], check=True)
d = subprocess.run(['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration,size', '-of', 'csv=p=0', out], capture_output=True, text=True).stdout.strip()
print(f'wrote {out}  (duration,size) {d}  expected {E["total"]:.2f}s  in {time.time() - T:.0f}s')
