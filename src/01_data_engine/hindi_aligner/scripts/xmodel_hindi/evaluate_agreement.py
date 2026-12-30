"""Cross-model boundary agreement between an aligner variant and a Whisper reference.

IMPORTANT: this measures AGREEMENT WITH ANOTHER MODEL, not human accuracy.
Unmatched words count as errors (conservative precision/recall).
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
from typing import Any

_PUNCT = set('।॥,.?!;:"\'()[]{}<>–—“”‘’/\\|-')
_TOLS = [20, 50, 100, 200]


def norm_word(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = s.replace("\u200c", "").replace("\u200d", "")
    s = s.replace("\u093c", "")  # nukta
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\s+", "", s)
    return s.strip().lower()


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


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1)))))
    return s[idx]


def match_clip(ref_words: list[dict], hyp_words: list[dict]) -> list[tuple[dict, dict]]:
    refn = [norm_word(w.get("w", "")) for w in ref_words]
    hypn = [norm_word(w.get("word", w.get("w", ""))) for w in hyp_words]
    sm = difflib.SequenceMatcher(a=refn, b=hypn, autojunk=False)
    pairs: list[tuple[dict, dict]] = []
    for m in sm.get_matching_blocks():
        for k in range(m.size):
            pairs.append((hyp_words[m.b + k], ref_words[m.a + k]))
    return pairs


def aggregate(rows: list[dict]) -> dict[str, Any]:
    n_hyp = sum(r["n_hyp"] for r in rows)
    n_ref = sum(r["n_ref"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    start_err = [e for r in rows for e in r["start_err"]]
    end_err = [e for r in rows for e in r["end_err"]]
    out: dict[str, Any] = {
        "clips": len(rows),
        "total_hyp_words": n_hyp,
        "total_ref_words": n_ref,
        "matched_words": matched,
        "match_rate": round(matched / max(1, max(n_hyp, n_ref)), 6),
        "start_mae_ms": round(sum(start_err) / len(start_err), 3) if start_err else None,
        "end_mae_ms": round(sum(end_err) / len(end_err), 3) if end_err else None,
        "start_median_ae_ms": round(pct(start_err, 50), 3) if start_err else None,
        "end_median_ae_ms": round(pct(end_err, 50), 3) if end_err else None,
        "start_p90_ae_ms": round(pct(start_err, 90), 3) if start_err else None,
        "end_p90_ae_ms": round(pct(end_err, 90), 3) if end_err else None,
    }
    for tol in _TOLS:
        correct = sum(r["correct"][tol] for r in rows)
        precision = correct / n_hyp if n_hyp else 0.0
        recall = correct / n_ref if n_ref else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        out[f"f1@{tol}"] = round(f1, 6)
        out[f"precision@{tol}"] = round(precision, 6)
        out[f"recall@{tol}"] = round(recall, 6)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp-word", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--min-prob", type=float, default=0.5, help="drop reference words below this ASR probability")
    ap.add_argument("--min-match", type=float, default=0.30, help="exclude clips below this match rate")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_by_clip: dict[str, list[dict]] = {}
    ref_src: dict[str, str] = {}
    for r in read_jsonl(Path(args.ref)):
        if r.get("status") != "ok":
            continue
        words = [w for w in r.get("words", []) if float(w.get("prob", 1.0)) >= args.min_prob]
        if words:
            ref_by_clip[str(r["clip_id"])] = words
            ref_src[str(r["clip_id"])] = str(r.get("source_id", "unknown"))

    hyp_by_clip: dict[str, list[dict]] = defaultdict(list)
    hyp_src: dict[str, str] = {}
    for row in read_csv(Path(args.hyp_word)):
        cid = str(row["clip_id"])
        hyp_by_clip[cid].append(row)
        hyp_src[cid] = str(row.get("source_id", "unknown"))

    clip_rows: list[dict] = []
    for cid, ref_words in ref_by_clip.items():
        hyp_words = hyp_by_clip.get(cid)
        if not hyp_words:
            continue
        hyp_words = sorted(hyp_words, key=lambda x: int(x.get("word_index", 0)))
        pairs = match_clip(ref_words, hyp_words)
        start_err: list[float] = []
        end_err: list[float] = []
        correct = {tol: 0 for tol in _TOLS}
        for hw, rw in pairs:
            se = abs(float(hw["start"]) - float(rw["start"])) * 1000.0
            ee = abs(float(hw["end"]) - float(rw["end"])) * 1000.0
            start_err.append(se)
            end_err.append(ee)
            for tol in _TOLS:
                if se <= tol and ee <= tol:
                    correct[tol] += 1
        matched = len(pairs)
        match_rate = matched / max(1, max(len(hyp_words), len(ref_words)))
        clip_rows.append({
            "clip_id": cid,
            "source_id": hyp_src.get(cid, ref_src.get(cid, "unknown")),
            "n_hyp": len(hyp_words),
            "n_ref": len(ref_words),
            "matched": matched,
            "match_rate": round(match_rate, 6),
            "start_err": start_err,
            "end_err": end_err,
            "correct": correct,
        })

    # Fair comparison set: clips with usable match rate.
    usable = [r for r in clip_rows if r["match_rate"] >= args.min_match]
    overall = aggregate(clip_rows)
    usable_agg = aggregate(usable)

    per_source: dict[str, list[dict]] = defaultdict(list)
    for r in usable:
        per_source[r["source_id"]].append(r)
    source_metrics = []
    for src, rows in sorted(per_source.items()):
        m = aggregate(rows)
        m["source_id"] = src
        source_metrics.append(m)

    metrics = {
        "label": args.label,
        "reference": "faster-whisper large-v3 word timestamps (PSEUDO-REFERENCE, not human gold)",
        "method": "monotonic normalized-word SequenceMatcher matching; unmatched words count as errors",
        "min_prob": args.min_prob,
        "min_match": args.min_match,
        "note": "Cross-model AGREEMENT only. Do not report as human word-boundary accuracy.",
        "overall_all_clips": overall,
        "overall_usable_clips": usable_agg,
        "per_source": source_metrics,
    }
    (out_dir / f"agreement_metrics_{args.label}.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (out_dir / f"agreement_per_clip_{args.label}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "source_id", "n_hyp", "n_ref", "matched", "match_rate",
                    "start_mae_ms", "end_mae_ms"] + [f"correct@{t}" for t in _TOLS])
        for r in clip_rows:
            w.writerow([r["clip_id"], r["source_id"], r["n_hyp"], r["n_ref"], r["matched"], r["match_rate"],
                        round(sum(r["start_err"]) / len(r["start_err"]), 3) if r["start_err"] else "",
                        round(sum(r["end_err"]) / len(r["end_err"]), 3) if r["end_err"] else ""]
                       + [r["correct"][t] for t in _TOLS])

    print(json.dumps({"label": args.label, "all": overall, "usable": usable_agg}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
