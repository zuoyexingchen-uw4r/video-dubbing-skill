#!/usr/bin/env python3
"""Group identical audio takes by MD5, without deleting anything.

Voice-recorder downloads routinely contain a byte-identical duplicate
("take.wav" vs "take (1).wav"). MD5 catches those. What MD5 must NOT be used for
is deciding that "take.wav" and "take (1).wav" are the same when their hashes
differ — in practice those are two adjacent lines of dialogue and both are needed.

Usage:
    python dedupe_audio.py --dir ~/Downloads --ext wav --report dupes.json
    python dedupe_audio.py --dir ~/Downloads --copy-unique-to ./unique/   # copy, never move
"""

import argparse
import glob
import hashlib
import json
import os
import shutil


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ext", default="wav")
    ap.add_argument("--report", default="dupes.json")
    ap.add_argument("--copy-unique-to", default=None, help="copy the deduped set here")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, f"*.{args.ext}")))
    if not files:
        raise SystemExit(f"no *.{args.ext} in {args.dir}")

    groups = {}
    for f in files:
        groups.setdefault(md5(f), []).append(f)

    dupes, unique = [], []
    for h, fs in groups.items():
        fs.sort(key=lambda p: (len(os.path.basename(p)), os.path.getmtime(p)))
        unique.append(fs[0])
        if len(fs) > 1:
            dupes.append({"md5": h, "keep": os.path.basename(fs[0]), "duplicates": [os.path.basename(p) for p in fs[1:]]})

    print(f"总文件 {len(files)}，去重后 {len(unique)}，重复组 {len(dupes)}")
    for d in dupes:
        print(f"  {d['md5'][:12]}  keep={d['keep']}  drop={d['duplicates']}")

    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump({"unique": [os.path.basename(p) for p in unique], "duplicates": dupes}, fh, ensure_ascii=False, indent=1)

    if args.copy_unique_to:
        os.makedirs(args.copy_unique_to, exist_ok=True)
        for p in unique:
            shutil.copy2(p, os.path.join(args.copy_unique_to, os.path.basename(p)))
        print(f"copied {len(unique)} unique files -> {args.copy_unique_to}")


if __name__ == "__main__":
    main()
