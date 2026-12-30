"""Edge-specific cross-model analysis: first-word onset and final-word offset.

Uses the existing edge_diagnostics (leading/trailing silence estimates) to see
whether pinned edges coincide with real silence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_agreement import match_clip, read_csv, read_jsonl


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    i = max(0, min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1)))))
    return s[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--hyp-word", required=True)
    ap.add_argument("--per-clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--min-prob", type=float, default=0.5)
    args = ap.parse_args()

    ref = {}
    for r in read_jsonl(Path(args.ref)):
        if r.get("status") != "ok":
            continue
        ws = [w for w in r.get("words", []) if float(w.get("prob", 1.0)) >= args.min_prob]
        if ws:
            ref[str(r["clip_id"])] = ws

    meta = {str(r["clip_id"]): r for r in read_jsonl(Path(args.per_clip))}

    hyp: dict[str, list[dict]] = {}
    for row in read_csv(Path(args.hyp_word)):
        hyp.setdefault(str(row["clip_id"]), []).append(row)
    for cid in hyp:
        hyp[cid].sort(key=lambda x: int(x.get("word_index", 0)))

    first_err: list[float] = []
    last_err: list[float] = []
    lead_sil_first_err: list[float] = []
    trail_sil_last_err: list[float] = []
    pinned_first = 0
    pinned_last = 0
    lead_sil_clips = 0
    trail_sil_clips = 0
    n = 0

    for cid, rws in ref.items():
        hws = hyp.get(cid)
        if not hws:
            continue
        pairs = match_clip(rws, hws)
        if not pairs:
            continue
        n += 1
        h_first, r_first = pairs[0]
        h_last, r_last = pairs[-1]
        fe = abs(float(h_first["start"]) - float(r_first["start"])) * 1000.0
        le = abs(float(h_last["end"]) - float(r_last["end"])) * 1000.0
        first_err.append(fe)
        last_err.append(le)

        m = meta.get(cid, {})
        ed = m.get("edge_diagnostics", {}) or {}
        lead = float(ed.get("leading_silence_estimate_s") or 0.0)
        trail = float(ed.get("trailing_silence_estimate_s") or 0.0)
        dur = float(m.get("duration") or 0.0)

        if lead > 0.2:
            lead_sil_clips += 1
            lead_sil_first_err.append(fe)
            if float(h_first["start"]) <= 0.05:
                pinned_first += 1
        if trail > 0.2:
            trail_sil_clips += 1
            trail_sil_last_err.append(le)
            if dur and float(h_last["end"]) >= dur - 0.05:
                pinned_last += 1

    out = {
        "label": args.label,
        "reference": "faster-whisper large-v3 (pseudo-reference, not human gold)",
        "clips_evaluated": n,
        "first_word_start_mae_ms": round(sum(first_err) / len(first_err), 3) if first_err else None,
        "first_word_start_median_ms": round(pct(first_err, 50), 3) if first_err else None,
        "first_word_start_p90_ms": round(pct(first_err, 90), 3) if first_err else None,
        "final_word_end_mae_ms": round(sum(last_err) / len(last_err), 3) if last_err else None,
        "final_word_end_median_ms": round(pct(last_err, 50), 3) if last_err else None,
        "final_word_end_p90_ms": round(pct(last_err, 90), 3) if last_err else None,
        "leading_silence_clips": lead_sil_clips,
        "pinned_first_start_at_zero_in_leading_silence": pinned_first,
        "first_start_mae_ms_in_leading_silence": round(sum(lead_sil_first_err) / len(lead_sil_first_err), 3) if lead_sil_first_err else None,
        "trailing_silence_clips": trail_sil_clips,
        "pinned_final_end_at_duration_in_trailing_silence": pinned_last,
        "final_end_mae_ms_in_trailing_silence": round(sum(trail_sil_last_err) / len(trail_sil_last_err), 3) if trail_sil_last_err else None,
        "note": "Cross-model agreement only; not human accuracy.",
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
