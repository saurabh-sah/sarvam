"""Deduplicate a variant's per-clip JSONL and per-word CSV (keep first occurrence)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-clip", required=True)
    ap.add_argument("--in-word", required=True)
    ap.add_argument("--out-clip", required=True)
    ap.add_argument("--out-word", required=True)
    args = ap.parse_args()

    seen: set[str] = set()
    clip_rows = []
    with Path(args.in_clip).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = str(r.get("clip_id"))
            if cid in seen:
                continue
            seen.add(cid)
            clip_rows.append(r)
    with Path(args.out_clip).open("w", encoding="utf-8") as f:
        for r in clip_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    seen_w: set[tuple[str, str]] = set()
    word_rows = []
    with Path(args.in_word).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        for r in reader:
            key = (str(r.get("clip_id")), str(r.get("word_index")))
            if key in seen_w:
                continue
            seen_w.add(key)
            word_rows.append(r)
    with Path(args.out_word).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(word_rows)

    print(json.dumps({
        "clip_rows_unique": len(clip_rows),
        "word_rows_unique": len(word_rows),
        "out_clip": args.out_clip,
        "out_word": args.out_word,
    }, indent=2))


if __name__ == "__main__":
    main()
