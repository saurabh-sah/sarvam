"""Compare cross-model agreement metrics across aligner variants."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    md = Path(args.metrics_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    specs = [
        ("original", "ORIGINAL (blank=1, both, char, ratio)"),
        ("revised_final_vad", "REVISED (FINAL_VAD, blank=0, none, stride)"),
    ]
    rows = []
    for key, label in specs:
        p = md / f"agreement_metrics_{key}.json"
        if not p.exists():
            continue
        m = load(p)["overall_usable_clips"]
        rows.append({"variant": key, "label": label, **m})

    cols = ["clips", "match_rate", "start_mae_ms", "end_mae_ms", "start_median_ae_ms",
            "end_median_ae_ms", "start_p90_ae_ms", "end_p90_ae_ms",
            "f1@20", "f1@50", "f1@100", "f1@200", "precision@200", "recall@200"]

    (out / "xmodel_comparison.json").write_text(
        json.dumps({"variants": rows, "columns": cols,
                    "note": "Cross-model AGREEMENT with faster-whisper large-v3. Not human accuracy."},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (out / "xmodel_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "label"] + cols)
        for r in rows:
            w.writerow([r["variant"], r["label"]] + [r.get(c) for c in cols])

    lines = [
        "# Cross-model boundary agreement — ORIGINAL vs REVISED",
        "",
        "Reference: faster-whisper large-v3 word timestamps (**pseudo-reference, not human gold**).",
        "Unmatched words count as errors. This measures agreement with another model, not accuracy.",
        "",
        "| Variant | Clips | Match | Start MAE | End MAE | Start P90 | End P90 | F1@50 | F1@100 | F1@200 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r.get('clips')} | {r.get('match_rate')} | {r.get('start_mae_ms')} ms | "
            f"{r.get('end_mae_ms')} ms | {r.get('start_p90_ae_ms')} ms | {r.get('end_p90_ae_ms')} ms | "
            f"{r.get('f1@50')} | {r.get('f1@100')} | {r.get('f1@200')} |"
        )
    (out / "xmodel_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
