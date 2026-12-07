---
name: video-dubbing
description: 给已有视频按字幕时间轴插入真人录音配音（配音/补音/对位混音）。适用于视频本身几乎无声或原音轨为空的片子、需要把一批录音片段（如 Windows 录音机导出的 wav）对齐到画面字幕位置、或字幕烧录在画面里需要先 OCR 出精确时间轴的场景。核心链路为：录音按 MD5 去重 → 5fps 全片抽帧 + PaddleOCR 重建 0.2 秒精度字幕表 → faster-whisper 转写录音并与字幕句配对 → 裁剪降噪归一化 → 按时间点混入原音轨 → 重新转写抽查验收 → 合成新视频（视频流直接复制）。不用于视频剪辑、转码、字幕压制或 TTS 合成。
agent_created: true
---

# 视频对位配音

把真人录音逐句对齐到视频字幕位置，合成一条完整音轨。整套流程已在一次真实的 200 秒留学生短片配音任务中跑通并逐点验收，本 skill 是该次任务的固化版本。

## 触发条件

用户提到下列任一诉求时使用：

- 「给这个视频配音 / 补上声音 / 把录音插进视频」
- 「这些 wav 对应视频里的哪句话」/「对齐一下时间」
- 视频原音轨为空（RMS 约 -52 dB，只剩环境底噪），需要补人声
- 字幕烧录在画面里，需要先拿到精确时间轴

## 前置检查

开工前确认三件事，缺什么补什么：

1. **ffmpeg / ffprobe**：确认在 PATH 里（`ffmpeg -version`）；若为绿色版解压目录，直接写可执行文件全路径。先用 `ffprobe -v error -show_streams` 看轨道结构。
2. **OCR 引擎**：Umi-OCR 自带的 PaddleOCR-json 常驻进程，位于
   `<UmiOCR>/UmiOCR-data/plugins/win7_x64_PaddleOCR-json/PaddleOCR-json.exe`
   （`<UmiOCR>` 为 Umi-OCR 解压目录）。
   **不要**调 `Umi-OCR.exe --path/--output` 那条命令行（带 GUI 侧假设，返回不稳定）；直接起 `PaddleOCR-json.exe`，走 stdin/stdout JSON 协议，1080p 单张约 0.19 s。
3. **语音识别**：`pip install faster-whisper`，模型 `medium`（追求精度用 `large-v3-turbo`）。脚本默认 `HF_ENDPOINT=https://hf-mirror.com`，否则权重拉不下来。首次运行要下载模型，给足超时。

## 工作流

### Step 1 — 清点素材与去重

```bash
ls -la ~/Downloads/*.wav            # 同时看修改时间，新增批次一眼看出
python scripts/dedupe_audio.py --dir ~/Downloads --ext wav --report dupes.json
```

只按 MD5 判重。**文件名相近（`2336.wav` 与 `2336(1).wav`）不等于重复**：本次任务里这类成对文件恰恰是相邻两句台词，哈希不同、内容不同，必须都保留。录音机的 `(1)` 后缀通常只是下载重名产物。

### Step 2 — 原音轨体检

```bash
ffprobe -v error -show_format -show_streams video.mp4
ffmpeg -y -v error -i video.mp4 -vn -ac 2 -ar 48000 -c:a pcm_s16le orig_48k.wav
```

用 1 秒窗 RMS 扫一遍，**同时打印整轨 peak 和 rms**，分清哪些区间本来就静、哪些有原声。若逐秒 RMS 在 -50 dB 量级，说明音轨基本为空，配音要铺满全片而不是叠在音乐上。

注意：逐秒静音不等于整轨没有高峰值——本次原片整体 RMS -31.6 dB，但 77.12 s 有一个 -0.64 dB 的镜头音效。**只看 RMS 就判「空轨」会削波**，必须看 peak。这一步决定 Step 6 的 duck 与 limit 策略。

### Step 3 — 抽帧 + OCR → 字幕时间轴

```bash
mkdir -p f5 && ffmpeg -y -v error -i video.mp4 -vf "fps=5" f5/%05d.jpg
python scripts/ocr_frames.py --exe "<PaddleOCR-json.exe>" --frames f5 --fps 5 --out ocr_f5.json
python scripts/cluster_subtitles.py --ocr ocr_f5.json --out subs.json --pairs pairs.json \
       --y-min 800 --y-max 1050 --sim 0.78 --min-hits 3
```

- **帧率必须 5fps，不要图省事用 1~2fps。** 2fps 会在半秒级切换处漏句，并把后半段整体推后（本次实测偏差 1.45 秒）。
- `--y-min/--y-max` 圈定字幕带：先跑一次 `cluster_subtitles.py` 不加限值，看文本块 y 值分布（1080p 上字幕在 930~1000，片头大标题在 830 附近、地图标注在 560~650），再按分布收紧。不加 `--y-max` 会把片尾大字、角标一起收进来。
- 聚类比「完全相同字符串才归一类」稳得多：OCR 抖动会让同一句话每次字符略有差异。
- 烧录字幕常被画面角标压住（如「武汉·面食」这类地名条），字幕框只露半边。这类句子表现为 y 值偏离、文本被截断，用 `--min-hits 2` 复核一遍，别当噪声丢掉。
- 双语字幕用 `--pairs` 生成中英对照行，两种语言的时间窗互相印证，能发现单语 OCR 的错位。

### Step 4 — 录音转写并与字幕配对

```bash
python scripts/transcribe.py --input ~/Downloads --lang en --model medium --out stt.json
```

把每段文本与 Step 3 的句子表逐句比对（同语言逐字比，跨语言靠语义），再核对时间顺序：录音时间戳单调递增通常与视频播放顺序一致。

**ASR 一定会有误听**，例如 "a taste of yours" → "a taste of US"、"breakfast greeting" → "breakfast grating"。配对以「句子语义 + 时间先后」为准，不要盲信转写文本。

### Step 5 — 测语音边界 → 裁剪清单

```bash
python scripts/measure_speech.py --dir ~/Downloads --ext wav --out speech.json
```

录音机片段开头普遍有 0.1~0.6 s 房间噪声，结尾拖尾更长。按测出的边界写 manifest（`start`/`end` 取 `speech_start`/`speech_end`，各留 20 ms 余量）：

```json
{"items": [
  {"src": "C:/Users/me/Downloads/录音机-20261206-2359.wav", "start": 0.10, "end": 3.78,
   "out": "proc/p_2359.wav", "tempo": 1.10}
]}
```

`tempo` 只在录音明显长于字幕窗口时才加，1.05~1.10 人耳几乎无感；超过 1.15 开始变调，宁可让尾音稍压过下一句字幕的出现点。

### Step 6 — 处理与混音

```bash
python scripts/prep_audio.py --manifest takes.json --ffmpeg ffmpeg --sr 48000
python scripts/mix_align.py --base orig_48k.wav --placements place.json --out mixed.wav
```

插入时间统一取 **字幕 `start` + 0.12 s**：字幕比人声早半帧出现是正常的，卡 0 会导致配音抢拍。`place.json` 形如 `[{"file": "proc/p_2359.wav", "t": 5.70}, ...]`。

### Step 7 — 合成

```bash
ffmpeg -y -v error -i video.mp4 -i mixed.wav \
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -movflags +faststart out.mp4
```

`-c:v copy` 是硬要求：视频不重编码，产物与原片帧数、画质完全一致，几秒完成。

### Step 8 — 验收

```bash
python scripts/verify_align.py --audio mixed.wav --expect expect.json --lang en --model medium
ffmpeg -v error -i out.mp4 -f null -                                   # 全片解码
ffprobe -v error -count_frames -select_streams v:0 \
        -show_entries stream=nb_read_frames -of csv=p=0 out.mp4        # 帧数比对
```

三条都过才算完成：每个插入点转写落在预期句子上；未配音的空白段仍是 -52 dB 左右；成品帧数与原始视频一致、解码零报错。

两条验收本身的注意事项：

- **送进 Whisper 的必须是 16 kHz。** `faster_whisper` 的 `transcribe(numpy_array)` 不重采样，48 kHz 数组会被当成 16 kHz，听成 3 倍慢放，输出稳定幻觉——这是最容易误判成「对位错了」的坑。`verify_align.py` 内置重采样；自写脚本时读数后立刻断言 `sr == 16000`。
- **单次转写结果不能当结论。** medium 模型对 3 秒孤立片段极不稳定，同一文件两次可能一次全错一次全对。脚本会对失败点换解码参数重试（`OK (retry n)` 即通过）；仍未通过时先看该窗 RMS 是否在 -20~-24 dB，再怀疑对位。

## 关键数值

| 项目 | 取值 | 说明 |
|---|---|---|
| 抽帧率 | 5 fps | 2fps 会漏句并造成整体后移 |
| 字幕时间精度 | 0.2 s | 由 5fps 帧间隔决定 |
| 插入偏移 | 字幕 start + 0.12 s | 人声略晚于字幕出现 |
| 降噪链 | `highpass=f=85,afftdn=nr=10:nf=-50` | 去空调/电流低频，不伤齿音 |
| 语音响度 | -18 dBFS（有声帧 RMS） | 多段之间听感一致 |
| 峰值上限 | 段内 -1 dBFS，混音 -0.64 dBFS | 16-bit 写入留余量，否则削波 |
| 淡入/淡出 | 5 ms / 60 ms | 消除拼接爆音 |
| 原轨 duck | ×0.75（仅插入区间） | 保留环境连续性 |
| 配音增益 | ×0.9 | 给混音留 3 dB 余量 |
| 贴合加速 | atempo 1.05~1.10 | 再高就变调 |
| ASR 输入采样率 | 16 kHz | faster-whisper 不重采样，喂 48k 必幻觉 |
| 验收窗有声判定 | 相对峰值 -25 dB | 比底噪高、比语音低，-35 dB 会失效 |

## 交付

- 成品**另存新文件**（`xxx_配音版.mp4`），不覆盖原片；改版用 `_v2`、`_v3` 递增，旧产物一律不动。
- 按台词命名的录音副本目录：文件名取该段第一句，≤50 字符，按词边界截断，去掉 `? : " / \ | *` 等 Windows 非法字符。
- 字幕时间轴表 + 录音转写对照文档：机器听写原文与校对后台词并列，方便人工复核。

## 硬性规则

1. 视频流一律 `-c:v copy`，不改画质、不改帧数。
2. 旧版本产物不覆盖、不删除；每次修订另存。
3. 去重只在 MD5 完全一致时执行；文件名相近的必须逐段转写过再判断。
4. 改动个人目录（下载文件夹等）前先说明；只复制不移动，不删源文件。
5. 交付前必须完成 Step 8 的转写抽查与整片解码，不接受「看起来对」就交付。

## 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/ocr_frames.py` | 常驻进程批量 OCR 帧目录，输出带时间的文本块 |
| `scripts/cluster_subtitles.py` | 文本聚类重建字幕时间轴，可输出中英配对行 |
| `scripts/transcribe.py` | 批量转写 wav / 视频音轨（自动转 16k 单声道） |
| `scripts/measure_speech.py` | 测每段录音的语音起止点 |
| `scripts/prep_audio.py` | 裁剪 + 降噪 + 响度归一化 + 限幅 + 淡入淡出 + 变速 |
| `scripts/mix_align.py` | 按时间点把配音混入原音轨，自动 duck 与限幅 |
| `scripts/dedupe_audio.py` | MD5 分组去重，只报告/复制，不删除 |
| `scripts/verify_align.py` | 成品定点转写抽查 + 电平报告 |

各脚本 `--help` 有完整参数说明；踩坑细节见 `references/pitfalls.md`。
