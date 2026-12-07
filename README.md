# video-dubbing · 字幕对位配音 Skill

给已有视频按画面字幕的位置，把一批真人录音逐句插进去，合成一条完整音轨。

适用于：视频本身几乎无声（原音轨只剩底噪）、手里有一堆录音机导出的 wav、字幕是烧录在画面里的。

## 它做什么

整条链路固化自一次真实任务（200 秒 1080p 双语短片，14 段录音、36 句字幕）：

1. **去重** —— 录音按 MD5 分组，只报重复、不删文件
2. **体检原音轨** —— 分清哪些区间本来静、哪些有原声，同时测 peak（不只是 RMS）
3. **重建字幕表** —— 5fps 全片抽帧 + PaddleOCR-json 常驻进程 OCR + 文本相似度聚类，得到 0.2 秒精度时间轴
4. **转写录音** —— faster-whisper 批量转写，与字幕句逐句配对
5. **测语音边界** —— 找每段录音的起止点，供裁剪
6. **处理音频** —— 裁剪 + 高通降噪 + 语音响度归一化 + 限幅 + 淡入淡出（必要时 atempo 贴合窗口）
7. **混音** —— 按「字幕起点 + 0.12s」插到原音轨上，插入区间做 duck
8. **验收** —— 成品定点转写抽查 + 整片解码，视频流 `-c:v copy` 不重编码

## 安装

把本仓库整个目录放到 skill 目录下即可：

```bash
git clone https://github.com/zuoyexingchen-uw4r/video-dubbing-skill.git
cp -r video-dubbing-skill ~/.workbuddy/skills/video-dubbing
```

项目内复用则放到 `<project>/.workbuddy/skills/video-dubbing`。

## 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/dedupe_audio.py` | MD5 分组去重，只报告/复制，不删除 |
| `scripts/ocr_frames.py` | 常驻进程批量 OCR 帧目录，输出带时间的文本块 |
| `scripts/cluster_subtitles.py` | 文本聚类重建字幕时间轴，可输出中英配对行 |
| `scripts/transcribe.py` | 批量转写 wav / 视频音轨，自动转 16k 单声道 |
| `scripts/measure_speech.py` | 测每段录音的语音起止点 |
| `scripts/prep_audio.py` | 裁剪 + 降噪 + 响度归一化 + 限幅 + 淡入淡出 + 变速 |
| `scripts/mix_align.py` | 按时间点把配音混入原音轨，自动 duck 与限幅 |
| `scripts/verify_align.py` | 成品定点转写抽查 + 电平报告 + 失败自动重试 |

每个脚本都带 `--help`，参数化程度足够，不需要改代码。

## 三个最容易翻车的点

1. **faster-whisper 不重采样。** `transcribe(numpy_array)` 假定输入就是 16 kHz。喂 48 kHz 数组等于 3 倍慢放，模型会稳定输出幻觉，看起来却像「对位错了」。同一段录音，48k 直喂得到 `Oh, I hate the fiction of the searchin'...`，转 16k 后是全对的 `Oh, they cut the blocks right out of the frozen river.`
2. **抽帧别用 1~2fps。** 2fps 会在半秒级切换处漏句，并把后段整体推后——实测偏差 1.45 秒。5fps 才稳。
3. **「原音轨几乎无声」不等于没有高峰值。** 某任务整体 RMS −31.6 dB，但 77 秒处有 −0.64 dB 的镜头音效，混音不加限幅必削波。看 peak，不要只看 RMS。

更多踩坑见 [`references/pitfalls.md`](references/pitfalls.md)，共 18 条，每条对应一次真实返工。

## 环境依赖

- `ffmpeg` / `ffprobe`
- [Umi-OCR](https://github.com/hiroi-sora/Umi-OCR) 自带的 `PaddleOCR-json.exe`（OCR 引擎，常驻进程模式）
- `pip install faster-whisper numpy`

## 许可

MIT
