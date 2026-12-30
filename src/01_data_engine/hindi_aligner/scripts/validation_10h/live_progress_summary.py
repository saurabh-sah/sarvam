from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir).resolve()
    records = [json.loads(line) for line in (out_dir / "per_clip_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise SystemExit("no per-clip records")
    config = json.loads((out_dir / "config_frozen.json").read_text(encoding="utf-8"))
    runtime = json.loads((out_dir / "runtime_metrics.json").read_text(encoding="utf-8")) if (out_dir / "runtime_metrics.json").exists() else {}
    statuses = Counter(str(r.get("status")) for r in records)
    durations = [float(r.get("duration", 0)) for r in records]
    elapsed = [float(r.get("elapsed_sec", 0)) for r in records]
    words = sum(int(r.get("aligned_words", 0)) for r in records)
    supported = sum(int(r.get("supported_words_total", 0)) for r in records)
    oov = sum(int(r.get("oov_words_total", 0)) for r in records)
    total_words = sum(int(r.get("total_original_words", 0)) for r in records)
    complete = (
        int(runtime.get("completed_clips_total", 0)) == 2589
        and len(records) == 2589
        and statuses.get("ok", 0) == 2589
    )
    summary: dict[str, Any] = {
        "status": "complete_final" if complete else "interim_not_final",
        "run_id": str(records[0].get("run_id", "")),
        "source": "remote H100 run at ~/sarvam_hp_validation/validation_10h",
        "processed_clips": len(records),
        "target_clips": 2589,
        "status_counts": dict(statuses),
        "processed_audio_hours": round(sum(durations) / 3600, 6),
        "aligned_words": words,
        "original_words": total_words,
        "supported_words": supported,
        "oov_words": oov,
        "word_coverage_full": round(words / total_words, 6) if total_words else 0.0,
        "mean_clip_sec": round(statistics.fmean(elapsed), 6),
        "p50_clip_sec": round(statistics.median(elapsed), 6),
        "p90_clip_sec": round(sorted(elapsed)[max(0, int(0.9 * len(elapsed)) - 1)], 6),
        "blank_id": config.get("effective_blank_id"),
        "config_hash": config.get("config_hash"),
        "dataset_revision": config.get("dataset_revision"),
        "model_revision": config.get("model_revision"),
        "device": config.get("device"),
        "versions": config.get("versions"),
        "runtime_metrics_present": bool(runtime),
        "boundary_accuracy": "not_computed_no_human_gold",
    }
    (out_dir / "live_progress_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "live_progress_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["field", "value"])
        for key, value in summary.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            writer.writerow([key, value])
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
