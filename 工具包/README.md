# 剪辑skill 工具包（自动化口播剪辑）

全部在你自己的 Mac 上跑（Claude 通过 device_bash 调用）。风格数值都在 `scripts/style.py`，是逐帧实测原片得到的，不要凭感觉改。

一个项目 = 一个文件夹，里面只有 `plan.json`（模板见 `examples/留学本质/plan.json`），中间文件自动写到 `work/`。

```
python3 scripts/analyze.py   <项目>          # 音频/停顿/人脸/AI标识/逐字时间
python3 scripts/prep_broll.py <项目>          # 下载的素材统一成 1080x1920 30fps
python3 scripts/edl.py       <项目>          # 按台词词语生成镜头、字幕、花字、音效、版式
python3 scripts/render.py    <项目> still 3.8 9.2 ...   # 抽帧检查
python3 scripts/run_render.py <项目>          # 分块并行渲染，重复执行直到 ALL CHUNKS DONE
python3 scripts/audio.py     <项目>          # 人声处理 + 底乐 + 音效，-9 LUFS
python3 scripts/finalize.py  <项目> <桌面/成片.mp4>
python3 scripts/run_render.py <项目> --redo 42-45   # 只重渲改动的那几秒
python3 scripts/qa_compare.py 原片.mp4 成片.mp4 输出文件夹 名字=原片秒:成片秒:帧数[:裁剪]
```

素材：音效 Mixkit（免费可商用），底乐 Mixkit《The Long Road》降 2 个半音，B-roll 来自 Pexels（免费可商用）。
