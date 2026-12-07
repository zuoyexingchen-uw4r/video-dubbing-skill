#!/usr/bin/env python3
"""Transcribe audio (or a video's soundtrack) with faster-whisper, one JSON per file.

Design notes that matter in practice:
  * HF_ENDPOINT defaults to hf-mirror.com — the OpenAI weights download is otherwise
    unreliable from mainland China.
  * vad_filter is disabled for short voiceover clips: VAD silently eats quiet
    sentence openings, which is exactly what gets checked later.
  * Output keeps per-segment times so a clip can be trimmed or window-fitted.

Usage:
    python transcribe.py --input wav16 --lang en --model medium --out stt.json
    python transcribe.py --input take.wav --lang zh --model small --out stt.json
    python transcribe.py --input movie.mp4 --lang en --out stt.json   # video is fine
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import wave

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma"}
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v"}


def load_wav(path):
    w = wave.open(path, "rb")
    sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
    raw = w.readframes(w.getnframes())
    w.close()
    if sw == 2:
        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648.0
    else:
        a = np.frombuffer(raw, np.uint8).astype(np.float32) / 128.0 - 1.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def to_wav16(src, ffmpeg, tmpdir):
    """Normalize anything to 16 kHz mono PCM, which is what Whisper wants."""
    ext = os.path.splitext(src)[1].lower()
    dst = os.path.join(tmpdir, "n" + str(abs(hash(src))) + ".wav")
    cmd = [ffmpeg, "-y", "-v", "error", "-i", src]
    if ext in VIDEO_EXT:
        cmd += ["-vn"]
    cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst]
    subprocess.run(cmd, check=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="file or directory")
    ap.add_argument("--lang", default=None, help="'en' / 'zh' / omit for auto-detect")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--out", default="stt.json")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--vad", action="store_true", help="enable VAD (off by default)")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    if os.path.isdir(args.input):
        files = sorted(
            p for p in glob.glob(os.path.join(args.input, "*")) if os.path.splitext(p)[1].lower() in AUDIO_EXT | VIDEO_EXT
        )
    else:
        files = [args.input]
    if not files:
        sys.exit(f"no audio/video files in {args.input}")

    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    tmpdir = tempfile.mkdtemp(prefix="stt_")
    res = []
    for f in files:
        wav = to_wav16(f, args.ffmpeg, tmpdir)
        audio, sr = load_wav(wav)
        assert sr == 16000, f"expected 16 kHz, got {sr}: faster-whisper does not resample"
        segs, info = model.transcribe(
            audio,
            language=args.lang,
            beam_size=5,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=args.vad,
        )
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        res.append(
            {
                "file": os.path.basename(f),
                "dur": round(len(audio) / sr, 2),
                "lang": info.language,
                "text": text,
                "segs": [{"s": round(s.start, 2), "e": round(s.end, 2), "t": s.text.strip()} for s in segs],
            }
        )
        print(f"{os.path.basename(f):36s} [{info.language}] {text}", flush=True)
        os.remove(wav)

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"saved {len(res)} -> {args.out}")


if __name__ == "__main__":
    main()
