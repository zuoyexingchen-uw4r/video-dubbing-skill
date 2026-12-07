#!/usr/bin/env python3
"""Re-transcribe the finished mix at chosen time points to prove the lines landed.

Listening is unreliable at this scale; transcribing a 5 s window around each
insert point and diffing against the intended line catches misplacement,
overlapping lines, and accidental silence immediately.

Important: a single ASR pass can hallucinate on short isolated clips. Measured on
one 3 s take, the same file came back as "Oh, and I hate the fiction of the
switchin' weather" on one run and perfectly correct on the next. A textbook
mistake is therefore to read one bad transcript as a placement error. This script
re-runs a failed point with different decoding settings before calling it a
failure; if it still misses, check the level -- RMS tells you far more than text.

Usage:
    python verify_align.py --audio out.wav --points 5.70,33.72,69.52 --lang en
    python verify_align.py --audio out.wav --expect expected.json   # {t: "intended line"}

Also reports per-window RMS so silent/empty inserts stand out.
"""

import argparse
import json
import os
import re
import wave

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

WORD = re.compile(r"[a-z0-9']+", re.I)
CJK = re.compile(r"[\u4e00-\u9fff]")


def head_words(text, n=3):
    """First n content words, kanji-aware so zh lines compare the same way."""
    if CJK.search(text):
        return "".join(CJK.findall(text))[:4]
    return "".join(WORD.findall(text.lower())[:n])


def matches(expected, got):
    a, b = head_words(expected), head_words(got)
    return bool(a) and (a in b or b.startswith(a[: max(3, len(a) // 2)]))


def trim_speech(seg, sr, floor=-25.0, pad=0.15):
    """Keep only the voiced part of the window.

    Feeding Whisper 6 s of a 3 s line followed by 3 s of room tone is the main
    cause of hallucinated transcripts here -- it invents text over the silence.

    floor is relative to the frame peak and must be tighter than the speech/noise
    gap: measured room tone sat 31 dB under the voice (-51 vs -20 dB), so the
    intuitive -35 dB threshold classified the whole window as speech and did
    nothing. -25 dB separates them cleanly.
    """
    hop = max(int(sr * 0.02), 1)
    n = len(seg) // hop
    if n < 2:
        return seg, True
    e = np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    db = 20 * np.log10(e + 1e-9)
    idx = np.where(db > db.max() + floor)[0]
    if len(idx) == 0:
        return seg, False
    a = max(0, int(idx[0] * hop - pad * sr))
    b = min(len(seg), int((idx[-1] + 1) * hop + pad * sr))
    return seg[a:b], True


def to_16k(d, sr, target=16000):
    """Resample to 16 kHz before handing samples to Whisper.

    faster-whisper assumes any raw numpy array is already 16 kHz -- it does not
    resample. Feeding it 48 kHz audio makes it "hear" a 3x slowed, pitch-shifted
    signal and hallucinate a completely different sentence. This was the single
    most confusing failure encountered while building this skill.
    """
    if sr == target:
        return d
    if sr % target == 0:  # integer decimation: box filter doubles as anti-alias
        f = sr // target
        n = len(d) // f * f
        return d[:n].reshape(-1, f).mean(axis=1)
    n = int(len(d) * target / sr)
    xp = np.linspace(0, 1, len(d), endpoint=False)
    x = np.linspace(0, 1, n, endpoint=False)
    return np.interp(x, xp, d).astype(np.float32)


def read_wav(path):
    w = wave.open(path, "rb")
    sr, ch = w.getframerate(), w.getnchannels()
    raw = w.readframes(w.getnframes())
    w.close()
    d = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        d = d.reshape(-1, ch).mean(axis=1)
    return d, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--points", default=None, help="comma separated seconds")
    ap.add_argument("--expect", default=None, help='JSON {"5.70": "intended line"}')
    ap.add_argument("--lang", default=None)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--retries", type=int, default=2, help="re-decode attempts before failing a point")
    ap.add_argument("--no-trim", action="store_true", dest="no_trim", help="disable voiced-region trimming")
    args = ap.parse_args()
    args.trim = not args.no_trim

    if args.expect:
        expect = {float(k): v for k, v in json.load(open(args.expect, encoding="utf-8")).items()}
        points = sorted(expect)
    else:
        points = [float(x) for x in (args.points or "").split(",") if x.strip()]
        expect = {}
    if not points:
        raise SystemExit("give --points or --expect")

    from faster_whisper import WhisperModel

    data, sr = read_wav(args.audio)
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    # varying beam/temperature makes each attempt decode differently, so a genuine
    # match is not an artefact of one lucky pass
    attempts = [(5, 0.0), (1, 0.2), (3, 0.4), (1, 0.6), (5, 0.2)][: 1 + max(0, args.retries)]

    for t in points:
        s = int(max(0, t - 0.05) * sr)
        e = min(int((t + args.window) * sr), len(data))
        seg = data[s:e].astype(np.float32)
        rms = 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9)
        seg = to_16k(seg, sr)
        if args.trim:
            seg, voiced = trim_speech(seg, 16000)
            if not voiced:
                print(f"{t:7.2f}s rms={rms:6.1f}dB  SILENT (no speech in window)")
                continue
        got, verdict = "", ""
        for i, (beam, temp) in enumerate(attempts):
            segs, _ = model.transcribe(
                seg, language=args.lang, beam_size=beam, temperature=temp,
                condition_on_previous_text=False,
            )
            got = " ".join(x.text.strip() for x in segs).strip()
            if t in expect:
                if matches(expect[t], got):
                    verdict = "  OK" if i == 0 else f"  OK (retry {i})"
                    break
                verdict = "  <- CHECK"
            else:
                verdict = ""
                break
        print(f"{t:7.2f}s rms={rms:6.1f}dB  {got}{verdict}")



if __name__ == "__main__":
    main()
