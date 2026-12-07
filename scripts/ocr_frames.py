#!/usr/bin/env python3
"""Batch-OCR extracted frames with a resident PaddleOCR-json process.

One process handles all images (no per-image startup cost), which is what makes
5 fps full-movie scanning practical: ~0.19 s per 1080p frame on a normal laptop.

Usage:
    python ocr_frames.py --exe <PaddleOCR-json.exe> --frames f5 --fps 5 --out ocr_f5.json

Output JSON: [{"t": 0.0, "f": "00001.jpg", "items": [{"text": "...", "box": [...]}]}]
"""

import argparse
import glob
import json
import os
import subprocess
import sys


class OcrServer:
    def __init__(self, exe):
        self.exe = exe
        self.p = subprocess.Popen(
            [exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=os.path.dirname(os.path.abspath(exe)),
            text=True,
            encoding="utf-8",
            errors="ignore",
        )

    def ask(self, path):
        self.p.stdin.write(json.dumps({"image_path": path.replace("\\", "/")}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                return None
            if line.lstrip().startswith("{"):
                return json.loads(line)

    def close(self):
        try:
            self.p.kill()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True, help="path to PaddleOCR-json.exe")
    ap.add_argument("--frames", required=True, help="frame directory (jpg/png)")
    ap.add_argument("--fps", type=float, default=5.0, help="frame extraction rate used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--progress", type=int, default=100)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.frames, "*.jpg")))
    if not files:
        files = sorted(glob.glob(os.path.join(args.frames, "*.png")))
    if not files:
        sys.exit(f"no frames found in {args.frames}")

    srv = OcrServer(args.exe)
    out = []
    for i, f in enumerate(files):
        r = srv.ask(os.path.abspath(f))
        items = []
        if r and r.get("code") == 100:
            for d in (r.get("data") or []):
                items.append({"text": d["text"], "box": d["box"]})
        out.append({"t": round(i / args.fps, 3), "f": os.path.basename(f), "items": items})
        if i % args.progress == 0:
            print(f"{i}  t={i / args.fps:.2f}s  {[x['text'] for x in items]}", flush=True)
    srv.close()

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print(f"done: {len(out)} frames -> {args.out}")


if __name__ == "__main__":
    main()
