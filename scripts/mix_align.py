#!/usr/bin/env python3
"""Place prepared voiceover clips onto the original soundtrack at exact times.

Subtlety that decides whether the result sounds dubbed or broken:
  * Duck the original bed slightly (default 0.75) under each line, instead of
    lowering the whole track — keeps music/room tone continuous elsewhere.
  * Keep the clip gain below 1.0 (default 0.9) and limit the final mix to
    -0.64 dBFS; the mix is written as 16-bit PCM and any overshoot clips.
  * Clips are truncated, never time-shifted, if they run past the end of the film.

Placements:
    [{"file": "proc/p_take.wav", "t": 5.70}, ...]

Usage:
    python mix_align.py --base orig_48k.wav --placements place.json --out mixed.wav
"""

import argparse
import json
import os
import wave

import numpy as np


def read_wav(path):
    w = wave.open(path, "rb")
    sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
    raw = w.readframes(w.getnframes())
    w.close()
    if sw != 2:
        raise SystemExit(f"{path}: only 16-bit PCM supported")
    d = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    return (d.reshape(-1, ch) if ch > 1 else d), ch, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="original soundtrack, 16-bit PCM")
    ap.add_argument("--placements", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duck", type=float, default=0.75, help="gain on the bed under each line")
    ap.add_argument("--gain", type=float, default=0.9, help="gain on each voiceover clip")
    ap.add_argument("--limit", type=float, default=0.93, help="peak ceiling (linear)")
    args = ap.parse_args()

    base, ch, sr = read_wav(args.base)
    n = len(base)
    mono = base.ndim == 1

    for p in json.load(open(args.placements, encoding="utf-8")):
        clip, _, csr = read_wav(p["file"])
        if csr != sr:
            raise SystemExit(f"{p['file']}: sample rate {csr} != base {sr}")
        s = int(round(p["t"] * sr))
        e = min(s + len(clip), n)
        clip = clip[: e - s]
        base[s:e] *= args.duck
        if mono:
            base[s:e] += clip * args.gain
        else:
            for c in range(base.shape[1]):
                base[s:e, c] += clip * args.gain
        print(f"{os.path.basename(p['file']):34s} {p['t']:7.2f} -> {p['t'] + len(clip) / sr:7.2f}  len={len(clip) / sr:.2f}s")

    pk = np.abs(base).max()
    print(f"mix peak {20 * np.log10(pk + 1e-9):+.2f} dB", end="")
    if pk > args.limit:
        base *= args.limit / pk
        print(" -> limited")
    else:
        print()

    w = wave.open(args.out, "wb")
    w.setnchannels(1 if mono else base.shape[1])
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((np.clip(base, -1, 1) * 32767).astype(np.int16).tobytes())
    w.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
