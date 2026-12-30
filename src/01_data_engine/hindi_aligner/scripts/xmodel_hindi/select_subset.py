"""Select a deterministic whole-clip subset from the shuffled sample by duration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", required=True)
    ap.add_argument("--out-per-clip", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--target-hours", type=float, default=5.0)
    args = ap.parse_args()

    rows = []
    with Path(args.per_clip).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    target = args.target_hours * 3600.0
    selected = []
    total = 0.0
    for r in rows:  # already in shuffled execution order
        selected.append(r)
        total += float(r.get("duration") or 0.0)
        if total >= target:
            break

    out = Path(args.out_per_clip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "source": str(args.per_clip),
        "selection_order": "existing shuffled execution order (seeded 20261127)",
        "target_hours": args.target_hours,
        "selected_clips": len(selected),
        "selected_seconds": round(total, 6),
        "selected_hours": round(total / 3600.0, 6),
        "overrun_seconds": round(total - target, 6),
        "first_clip": selected[0]["clip_id"] if selected else None,
        "last_clip": selected[-1]["clip_id"] if selected else None,
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
