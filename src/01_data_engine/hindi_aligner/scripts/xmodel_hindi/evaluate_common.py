"""Fair ORIGINAL vs REVISED comparison on the SAME matched reference words.

Both variants are matched to the Whisper reference; errors are aggregated only
on reference words matched by BOTH variants, removing the match-rate confound.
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


def match_idx(ref_words: list[dict], hyp_words: list[dict]) -> dict[int, dict]:
    refn = [norm_word(w.get("w", "")) for w in ref_words]
    hypn = [norm_word(w.get("word", w.get("w", ""))) for w in hyp_words]
    sm = difflib.SequenceMatcher(a=refn, b=hypn, autojunk=False)
    out: dict[int, dict] = {}
    for m in sm.get_matching_blocks():
        for k in range(m.size):
            out[m.a + k] = hyp_words[m.b + k]
    return out


def agg(errs: list[float], signed: list[float], correct: dict[int, int], n_ref: int) -> dict:
    out = {
        "n": len(errs),
        "mae_ms": round(sum(errs) / len(errs), 3) if errs else None,
        "signed_bias_ms": round(sum(signed) / len(signed), 3) if signed else None,
    }
    for tol in _TOLS:
        out[f"f1@{tol}"] = round(correct[tol] / n_ref, 6) if n_ref else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--rev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-prob", type=float, default=0.5)
    args = ap.parse_args()

    ref = {}
    for r in read_jsonl(Path(args.ref)):
        if r.get("status") != "ok":
            continue
        ws = [w for w in r.get("words", []) if float(w.get("prob", 1.0)) >= args.min_prob]
        if ws:
            ref[str(r["clip_id"])] = ws

    def group(path: str) -> dict[str, list[dict]]:
        g: dict[str, list[dict]] = defaultdict(list)
        for row in read_csv(Path(path)):
            g[str(row["clip_id"])].append(row)
        for cid in g:
            g[cid].sort(key=lambda x: int(x.get("word_index", 0)))
        return g

    go, gr = group(args.orig), group(args.rev)
    o_s, o_e, r_s, r_e = [], [], [], []
    o_ss, o_es, r_ss, r_es = [], [], [], []
    oc = {t: 0 for t in _TOLS}
    rc = {t: 0 for t in _TOLS}
    n_common = 0
    clips = 0
    for cid, rws in ref.items():
        if cid not in go or cid not in gr:
            continue
        mo = match_idx(rws, go[cid])
        mr = match_idx(rws, gr[cid])
        common = set(mo) & set(mr)
        if not common:
            continue
        clips += 1
        for idx in common:
            rw = rws[idx]
            ow, vw = mo[idx], mr[idx]
            ose = abs(float(ow["start"]) - float(rw["start"])) * 1000.0
            oee = abs(float(ow["end"]) - float(rw["end"])) * 1000.0
            rse = abs(float(vw["start"]) - float(rw["start"])) * 1000.0
            ree = abs(float(vw["end"]) - float(rw["end"])) * 1000.0
            o_s.append(ose); o_e.append(oee); r_s.append(rse); r_e.append(ree)
            o_ss.append(float(ow["start"]) - float(rw["start"]))
            o_es.append(float(ow["end"]) - float(rw["end"]))
            r_ss.append(float(vw["start"]) - float(rw["start"]))
            r_es.append(float(vw["end"]) - float(rw["end"]))
            for t in _TOLS:
                if ose <= t and oee <= t:
                    oc[t] += 1
                if rse <= t and ree <= t:
                    rc[t] += 1
            n_common += 1

    out = {
        "note": "Common-reference-word comparison; cross-model agreement, not human accuracy.",
        "clips": clips,
        "common_reference_words": n_common,
        "original": {"start": agg(o_s, o_ss, oc, n_common), "end": agg(o_e, o_es, oc, n_common)},
        "revised": {"start": agg(r_s, r_ss, rc, n_common), "end": agg(r_e, r_es, rc, n_common)},
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
