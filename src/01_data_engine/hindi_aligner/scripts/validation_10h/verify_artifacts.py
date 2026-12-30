from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

from validation_common import read_csv_dicts, read_jsonl

REQUIRED = [
    "dataset_inventory.csv",
    "inventory_report.md",
    "inventory_metadata.json",
    "sample_manifest.csv",
    "sample_manifest.jsonl",
    "sample_summary.json",
    "per_clip_results.jsonl",
    "per_word_results.csv",
    "failure_cases.jsonl",
    "metrics.json",
    "source_metrics.csv",
    "speaker_metrics.csv",
    "boundary_errors.csv",
    "worst_examples.csv",
    "run_metadata.json",
    "validation_report.md",
    "manual_review_queue.csv",
]
REPORT_SECTIONS = [
    "## FACTS",
    "## MEASURED RESULTS",
    "## PRIOR RESULT COMPARISON",
    "## HEURISTIC FLAGS",
    "## UNVERIFIED ASSUMPTIONS",
    "## RECOMMENDATIONS",
    "## FINAL AUDIT",
]


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.out_dir).resolve()
    problems: list[str] = []

    for name in REQUIRED:
        path = out_dir / name
        if not path.exists():
            problems.append(f"missing file: {name}")
        elif path.stat().st_size == 0 and name != "failure_cases.jsonl":
            problems.append(f"empty file: {name}")

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    sample_summary = json.loads((out_dir / "sample_summary.json").read_text(encoding="utf-8"))
    inventory_meta = json.loads((out_dir / "inventory_metadata.json").read_text(encoding="utf-8"))
    manifest = read_csv_dicts(out_dir / "sample_manifest.csv")
    records = read_jsonl(out_dir / "per_clip_results.jsonl")
    failures = read_jsonl(out_dir / "failure_cases.jsonl")
    word_rows = read_csv_dicts(out_dir / "per_word_results.csv")

    manifest_ids = [r["clip_id"] for r in manifest]
    result_ids = [str(r["clip_id"]) for r in records]
    if len(manifest_ids) != len(set(manifest_ids)):
        problems.append("duplicate sample manifest IDs")
    if manifest_ids != result_ids:
        problems.append("per-clip result IDs do not match shuffled sample order")
    if any(bool_value(r.get("synthetic", False)) for r in manifest):
        problems.append("synthetic clip present in sample manifest")
    if len(result_ids) != len(set(result_ids)):
        problems.append("duplicate per-clip result IDs")

    non_ok = sum(1 for r in records if r.get("status") != "ok")
    if non_ok != len(failures):
        problems.append(f"failure rows {len(failures)} != non-ok clips {non_ok}")
    if len({str(r["clip_id"]) for r in failures}) != len(failures):
        problems.append("duplicate failure case IDs")

    expected_words = sum(int(r.get("aligned_words", 0)) for r in records)
    if expected_words != len(word_rows):
        problems.append(f"word rows {len(word_rows)} != expected {expected_words}")
    word_keys = [(r["clip_id"], r["word_index"]) for r in word_rows]
    if len(word_keys) != len(set(word_keys)):
        problems.append("duplicate word rows")

    if not metrics.get("audit", {}).get("passed"):
        problems.append("metrics audit did not pass")
    boundary = metrics.get("boundary_accuracy", {})
    if boundary.get("status") != "not_computed":
        problems.append("boundary_accuracy is not marked not_computed")
    for key in ("start_mae_ms", "end_mae_ms", "identity_aware_f1", "bootstrap_cis"):
        if boundary.get(key) is not None:
            problems.append(f"unsupported boundary metric populated: {key}")

    with (out_dir / "boundary_errors.csv").open(newline="", encoding="utf-8") as f:
        boundary_rows = list(csv.reader(f))
    if len(boundary_rows) != 1:
        problems.append(f"boundary_errors.csv has {len(boundary_rows)} rows, expected header only")

    report = (out_dir / "validation_report.md").read_text(encoding="utf-8")
    for section in REPORT_SECTIONS:
        if section not in report:
            problems.append(f"validation_report.md missing {section}")
    for forbidden in ("Start MAE:", "End MAE:", "F1@20", "accurate percentage"):
        if forbidden in report:
            problems.append(f"validation_report.md contains unsupported claim text: {forbidden}")

    if sample_summary.get("selected_duration_seconds", 0) < 36000:
        problems.append("selected duration is below 10 hours")
    if inventory_meta.get("manifest_records", 0) < 40000:
        problems.append("inventory does not cover the full manifest")

    status_counts = collections.Counter(str(r.get("status")) for r in records)
    summary = {
        "out_dir": str(out_dir),
        "required_artifacts_checked": len(REQUIRED),
        "sample_clips": len(manifest_ids),
        "selected_hours": round(sample_summary.get("selected_duration_hours", 0), 6),
        "overrun_seconds": sample_summary.get("overrun_seconds", 0),
        "per_clip_rows": len(records),
        "status_counts": dict(status_counts),
        "word_rows": len(word_rows),
        "failure_rows": len(failures),
        "boundary_accuracy_status": boundary.get("status"),
        "audit_passed": metrics.get("audit", {}).get("passed"),
        "problems": problems,
        "passed": not problems,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
