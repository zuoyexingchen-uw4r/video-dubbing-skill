#!/usr/bin/env python3
"""Measure speech start/end in each take, so prep_audio.py knows what to trim.

Voice-recorder clips almost always start with 0.1-0.6 s of room tone and end with
a longer tail. Trimming to the speech boundary lets the line land exactly on the
caption without a leading gap.

Windows Voice Recorder writes 32-bit float WAV, which the stdlib `wave` module
reports as sampwidth=4 without telling int from float. Everything is therefore
pre-converted to 16-bit PCM mono via ffmpeg (pass --ffmpeg "" to read as-is).

Usage:
    python measure_speech.py --dir ~/Downloads --ext wav --out speech.json
"""

import argparse
import glob
import json
import os
import subprocess
import tempfile
import wave

import numpy as np


def load(path, ffmpeg, tmpdir):
    if ffmpeg:
        dst = os.path.join(tmpdir, "m.wav")
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", dst],
            check=True,
        )
        path = dst
    w = wave.open(path, "rb")
    sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
    raw = w.readframes(w.getnframes())
    w.close()
    if sw != 2:
        raise SystemExit(f"{path}: {sw * 8}-bit not supported, pass --ffmpeg to convert")
    d = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        d = d.reshape(-1, ch).mean(axis=1)
    return d, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ext", default="wav")
    ap.add_argument("--out", default="speech.json")
    ap.add_argument("--ffmpeg", default="ffmpeg", help='"" to read PCM directly')
    ap.add_argument("--floor", type=float, default=-38.0, help="dB below peak to count as speech")
    ap.add_argument("--pad", type=float, default=0.02, help="seconds kept around the boundary")
    args = ap.parse_args()

    tmpdir = tempfile.mkdtemp(prefix="meas_")
    rows = []
    for f in sorted(glob.glob(os.path.join(args.dir, f"*.{args.ext}"))):
        d, sr = load(f, args.ffmpeg or None, tmpdir)
        hop = int(sr * 0.02)
        n = max(len(d) // hop, 1)
        e = np.array([np.sqrt((d[i * hop : (i + 1) * hop] ** 2).mean()) for i in range(n)])
        db = 20 * np.log10(e + 1e-9)
        idx = np.where(db > db.max() + args.floor)[0]
        a = max(0.0, idx[0] * 0.02 - args.pad)
        b = min(len(d) / sr, (idx[-1] + 1) * 0.02 + args.pad)
        rows.append(
            {
                "file": os.path.basename(f),
                "dur": round(len(d) / sr, 3),
                "speech_start": round(a, 3),
                "speech_end": round(b, 3),
            }
        )
        print(f"{os.path.basename(f):38s} dur={len(d) / sr:5.2f}s  speech={a:5.2f}-{b:5.2f}s")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print(f"saved {len(rows)} -> {args.out}")


if __name__ == "__main__":
    main()
