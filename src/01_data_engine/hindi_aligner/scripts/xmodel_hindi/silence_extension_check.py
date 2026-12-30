"""Reference-independent check: do word edges fall inside detected silence?

Uses edge_diagnostics.leading_silence_estimate_s / trailing_silence_estimate_s
already stored in per_clip_results.jsonl. This does not depend on Whisper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", required=True)
    ap.add_argument("--margin", type=float, default=0.10)
    args = ap.parse_args()

    lead_clips = 0
    trail_clips = 0
    first_in_lead = 0
    last_in_trail = 0
    lead_excess = []
    trail_excess = []
    for line in Path(args.per_clip).open("r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        words = r.get("words") or []
        if not words:
            continue
        ed = r.get("edge_diagnostics") or {}
        dur = float(r.get("duration") or 0.0)
        lead = float(ed.get("leading_silence_estimate_s") or 0.0)
        trail = float(ed.get("trailing_silence_estimate_s") or 0.0)
        first_start = float(words[0].get("start", 0.0))
        last_end = float(words[-1].get("end", 0.0))
        if lead > 0.2:
            lead_clips += 1
            if first_start < lead - args.margin:
                first_in_lead += 1
                lead_excess.append((lead - first_start) * 1000.0)
        if trail > 0.2:
            trail_clips += 1
            speech_end = max(0.0, dur - trail)
            if last_end > speech_end + args.margin:
                last_in_trail += 1
                trail_excess.append((last_end - speech_end) * 1000.0)

    out = {
        "clips_with_leading_silence_gt_200ms": lead_clips,
        "first_word_starts_inside_leading_silence": first_in_lead,
        "first_word_inside_lead_rate": round(first_in_lead / lead_clips, 6) if lead_clips else None,
        "first_word_mean_excess_into_silence_ms": round(sum(lead_excess) / len(lead_excess), 3) if lead_excess else None,
        "clips_with_trailing_silence_gt_200ms": trail_clips,
        "final_word_ends_inside_trailing_silence": last_in_trail,
        "final_word_inside_trail_rate": round(last_in_trail / trail_clips, 6) if trail_clips else None,
        "final_word_mean_excess_into_silence_ms": round(sum(trail_excess) / len(trail_excess), 3) if trail_excess else None,
        "margin_seconds": args.margin,
        "note": "Reference-independent acoustic check; silence estimates are heuristic RMS diagnostics.",
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
