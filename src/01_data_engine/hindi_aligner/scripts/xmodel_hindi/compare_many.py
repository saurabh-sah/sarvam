"""Compare N aligner variants on the SAME matched reference words.

Variants are matched to the Whisper pseudo-reference; errors are aggregated only
on reference words matched by ALL variants for a clip, so the comparison is fair.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

_PUNCT = set('।॥,.?!;:"\'()[]{}<>–—“”‘’/\\|-')
_TOLS = [20, 50, 100, 200]


def norm_word(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace("\u200c", "").replace("\u200d", "").replace("\u093c", "")
    s = "".join(ch for ch in s if ch not in _PUNCT)
    return re.sub(r"\s+", "", s).strip().lower()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group_words(path: str) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for row in read_csv(Path(path)):
        g[str(row["clip_id"])].append(row)
    for cid in g:
        g[cid].sort(key=lambda x: int(x.get("word_index", 0)))
    return g


def match_idx(ref_words: list[dict], hyp_words: list[dict]) -> dict[int, dict]:
    refn = [norm_word(w.get("w", "")) for w in ref_words]
    hypn = [norm_word(w.get("word", w.get("w", ""))) for w in hyp_words]
    sm = difflib.SequenceMatcher(a=refn, b=hypn, autojunk=False)
    out: dict[int, dict] = {}
    for m in sm.get_matching_blocks():
        for k in range(m.size):
            out[m.a + k] = hyp_words[m.b + k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--variant", action="append", required=True,
                    help="label=/path/to/per_word.csv (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-prob", type=float, default=0.5)
    args = ap.parse_args()

    variants: list[tuple[str, str]] = []
    for spec in args.variant:
        label, path = spec.split("=", 1)
        variants.append((label, path))

    ref = {}
    for r in read_jsonl(Path(args.ref)):
        if r.get("status") != "ok":
            continue
        ws = [w for w in r.get("words", []) if float(w.get("prob", 1.0)) >= args.min_prob]
        if ws:
            ref[str(r["clip_id"])] = ws

    hyp = {label: group_words(path) for label, path in variants}
    stats = {label: {"s": [], "e": [], "correct": {t: 0 for t in _TOLS}} for label, _ in variants}
    n_common = 0
    clips = 0
    for cid, rws in ref.items():
        maps = {}
        for label, _ in variants:
            hw = hyp[label].get(cid)
            if not hw:
                maps = {}
                break
            maps[label] = match_idx(rws, hw)
        if not maps:
            continue
        common = set.intersection(*(set(m) for m in maps.values()))
        if not common:
            continue
        clips += 1
        for idx in common:
            rw = rws[idx]
            for label, _ in variants:
                hw = maps[label][idx]
                se = abs(float(hw["start"]) - float(rw["start"])) * 1000.0
                ee = abs(float(hw["end"]) - float(rw["end"])) * 1000.0
                stats[label]["s"].append(se)
                stats[label]["e"].append(ee)
                for t in _TOLS:
                    if se <= t and ee <= t:
                        stats[label]["correct"][t] += 1
            n_common += 1

    out_variants = []
    for label, _ in variants:
        s = stats[label]
        row = {
            "variant": label,
            "start_mae_ms": round(sum(s["s"]) / len(s["s"]), 3) if s["s"] else None,
            "end_mae_ms": round(sum(s["e"]) / len(s["e"]), 3) if s["e"] else None,
        }
        for t in _TOLS:
            row[f"f1@{t}"] = round(s["correct"][t] / n_common, 6) if n_common else None
        out_variants.append(row)

    out = {
        "note": "Same matched-word ablation; cross-model agreement vs Whisper large-v3, NOT human accuracy.",
        "clips": clips,
        "common_reference_words": n_common,
        "variants": out_variants,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    order = [v["variant"] for v in out_variants]
    print("| Variant | Start MAE | End MAE | F1@50 | F1@100 | F1@200 |")
    print("|---|---:|---:|---:|---:|---:|")
    for v in out_variants:
        print(f"| {v['variant']} | {v['start_mae_ms']} ms | {v['end_mae_ms']} ms | "
              f"{v['f1@50']} | {v['f1@100']} | {v['f1@200']} |")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
