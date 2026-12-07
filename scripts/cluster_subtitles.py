#!/usr/bin/env python3
"""Rebuild a subtitle timeline from per-frame OCR by text clustering.

Frame-by-frame OCR is noisy: the same caption comes back with slightly different
characters on different frames, and two consecutive captions can interleave.
Clustering by text similarity (difflib ratio) is far more stable than grouping
identical strings, and it recovers the true first/last appearance time.

Usage:
    python cluster_subtitles.py --ocr ocr_f5.json --out subs.json --y-min 470 --sim 0.78
    python cluster_subtitles.py --ocr ocr_f5.json --pairs pairs.json      # CN/EN paired lines

Key options:
    --y-min   ignore text above this pixel row (drops logos, watermarks, station bugs)
    --sim     similarity threshold for merging variants (0.78 works well for CJK+EN)
    --min-hits  drop clusters seen on fewer frames than this (filters OCR garbage)
"""

import argparse
import difflib
import json
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
PUNCT = r"[\s，。、,.!?？！:：;；'’\"“”·／/（）()\[\]—…]"


def norm(s):
    return re.sub(PUNCT, "", s).lower()


def cluster(blocks, sim_threshold):
    clusters = []
    for b in blocks:
        best, best_score = None, 0.0
        for c in clusters:
            if c["cn"] != b["cn"]:
                continue
            score = difflib.SequenceMatcher(None, c["n"], b["n"]).ratio()
            if score > best_score:
                best_score, best = score, c
        if best is not None and best_score >= sim_threshold:
            best["ts"].append(b["t"])
            best["raws"].append(b["raw"])
            best["ys"].append(b["y"])
            if len(b["n"]) > len(best["n"]):  # keep the longest variant as代表
                best["n"] = b["n"]
                best["rep"] = b["raw"]
        else:
            clusters.append(
                {"cn": b["cn"], "n": b["n"], "rep": b["raw"], "ts": [b["t"]], "raws": [b["raw"]], "ys": [b["y"]]}
            )
    res = []
    for c in clusters:
        ts = sorted(c["ts"])
        res.append(
            {
                "cn": c["cn"],
                "text": c["rep"],
                "start": round(ts[0], 3),
                "end": round(ts[-1], 3),
                "hits": len(ts),
                "y": int(sum(c["ys"]) / len(c["ys"])),
                "variants": sorted(set(c["raws"]), key=len, reverse=True)[:3],
            }
        )
    res.sort(key=lambda r: r["start"])
    return res


def build_pairs(clusters):
    """Pair each CN caption with the EN caption that overlaps in time (bilingual subs)."""
    cn = [c for c in clusters if c["cn"]]
    en = [c for c in clusters if not c["cn"]]
    pairs = []
    for a in cn:
        best, best_ov = None, 0.0
        for b in en:
            ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if ov > best_ov:
                best_ov, best = ov, b
        if best is not None and best_ov > 0:
            pairs.append(
                {
                    "start": round(min(a["start"], best["start"]), 3),
                    "end": round(max(a["end"], best["end"]), 3),
                    "cn": a["text"],
                    "en": best["text"],
                }
            )
    pairs.sort(key=lambda p: p["start"])
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--out", default="clusters.json")
    ap.add_argument("--pairs", default=None, help="write CN/EN paired lines to this file")
    ap.add_argument("--y-min", type=int, default=0, help="ignore text above this y pixel")
    ap.add_argument("--y-max", type=int, default=100000, help="ignore text below this y pixel")
    ap.add_argument("--sim", type=float, default=0.78)
    ap.add_argument("--min-hits", type=int, default=3)
    args = ap.parse_args()

    frames = json.load(open(args.ocr, encoding="utf-8"))
    blocks = []
    for f in frames:
        for it in f["items"]:
            if it["box"][0][1] < args.y_min or it["box"][0][1] > args.y_max:
                continue
            n = norm(it["text"])
            if len(n) < 2:
                continue
            blocks.append(
                {
                    "t": f["t"],
                    "raw": it["text"],
                    "n": n,
                    "y": it["box"][0][1],
                    "cn": bool(CJK.search(it["text"])),
                }
            )

    clusters = cluster(blocks, args.sim)
    kept = [c for c in clusters if c["hits"] >= args.min_hits]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(kept, fh, ensure_ascii=False, indent=1)

    print(f"{'区间':>18} {'帧数':>5} {'y':>5}  文本")
    for c in kept:
        print(f"[{c['start']:7.2f}-{c['end']:7.2f}] {c['hits']:5d} {c['y']:5d}  {c['text']}")

    if args.pairs:
        pairs = build_pairs(kept)
        with open(args.pairs, "w", encoding="utf-8") as fh:
            json.dump(pairs, fh, ensure_ascii=False, indent=1)
        print(f"\npaired {len(pairs)} CN/EN lines -> {args.pairs}")


if __name__ == "__main__":
    main()
