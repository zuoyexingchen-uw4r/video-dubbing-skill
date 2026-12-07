#!/usr/bin/env python3
"""Trim, denoise, and loudness-normalize voiceover takes so they sit together.

Chain per item: ffmpeg atrim + highpass + afftdn  ->  numpy speech-RMS gain
                ->  peak limit  ->  fade in/out  ->  optional atempo.

Why the order matters:
  * Normalize *after* trimming and denoising, otherwise the silence you cut and
    the noise you removed skew the measured speech level.
  * Measure RMS over voiced frames only (frames above 5% of peak); a take with a
    long silent tail would otherwise be boosted far too much.
  * Limit the peak to -1 dBFS before writing 16-bit PCM, or a loud consonant clips.
  * 5 ms fade-in / 60 ms fade-out removes the click at splice points.

Manifest:
    {"items": [
        {"src": "C:/Users/me/Downloads/take.wav", "start": 0.10, "end": 3.78,
         "out": "proc/p_take.wav", "tempo": 1.05}
    ]}
  start/end  seconds to keep (measure with measure_speech.py)
  tempo      optional playback speed to fit a tighter subtitle window

Usage:
    python prep_audio.py --manifest takes.json --ffmpeg ffmpeg --sr 48000
"""

import argparse
import json
import os
import subprocess
import wave

import numpy as np


def read_wav(path):
    w = wave.open(path, "rb")
    raw = w.readframes(w.getnframes())
    sr = w.getframerate()
    w.close()
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, sr


def write_wav(path, data, sr):
    w = wave.open(path, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((np.clip(data, -1.0, 1.0) * 32767).astype(np.int16).tobytes())
    w.close()


def normalize(d, sr, target_rms, peak_ceiling):
    frame = int(sr * 0.02)
    n = len(d) // frame
    if n < 1:
        return d, 0.0
    e = np.sqrt((d[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    voiced = d[: n * frame].reshape(n, frame)[e > e.max() * 0.05]
    rms = np.sqrt((voiced ** 2).mean()) if len(voiced) else 1e-9
    gain = 10 ** ((target_rms - 20 * np.log10(rms + 1e-9)) / 20)
    d = d * gain
    pk = np.abs(d).max()
    if pk > 0 and 20 * np.log10(pk) > peak_ceiling:
        d *= 10 ** (peak_ceiling / 20) / pk
    return d, gain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--target-rms", type=float, default=-18.0, help="dBFS for voiced speech")
    ap.add_argument("--peak", type=float, default=-1.0, help="dBFS peak ceiling")
    ap.add_argument("--highpass", type=int, default=85)
    ap.add_argument("--nr", type=float, default=10.0, help="afftdn noise reduction dB")
    ap.add_argument("--fade-in", type=float, default=0.005)
    ap.add_argument("--fade-out", type=float, default=0.06)
    args = ap.parse_args()

    items = json.load(open(args.manifest, encoding="utf-8"))["items"]
    for it in items:
        out = it["out"]
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        tmp = out + ".tmp.wav"
        af = (
            f"atrim={it['start']}:{it['end']},asetpts=N/SR/TB,"
            f"highpass=f={args.highpass},afftdn=nr={args.nr}:nf=-50"
        )
        subprocess.run(
            [args.ffmpeg, "-y", "-v", "error", "-i", it["src"], "-af", af,
             "-ac", "1", "-ar", str(args.sr), "-c:a", "pcm_s16le", tmp],
            check=True,
        )
        d, sr = read_wav(tmp)
        d, gain = normalize(d, sr, args.target_rms, args.peak)
        fi, fo = int(args.fade_in * sr), int(args.fade_out * sr)
        d[:fi] *= np.linspace(0, 1, fi)
        d[-fo:] *= np.linspace(1, 0, fo)
        write_wav(tmp, d, sr)

        if it.get("tempo") and abs(it["tempo"] - 1.0) > 1e-3:
            subprocess.run(
                [args.ffmpeg, "-y", "-v", "error", "-i", tmp, "-af", f"atempo={it['tempo']}",
                 "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", out],
                check=True,
            )
            os.remove(tmp)
        else:
            os.replace(tmp, out)

        d2, _ = read_wav(out)
        print(
            f"{os.path.basename(out):34s} {len(d2) / sr:5.2f}s "
            f"gain={20 * np.log10(gain):+5.1f}dB peak={20 * np.log10(np.abs(d2).max() + 1e-9):+5.1f}dB"
        )


if __name__ == "__main__":
    main()
