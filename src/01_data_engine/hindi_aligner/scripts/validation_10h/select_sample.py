from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation_common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    read_csv_dicts,
    sha256_file,
    utc_now,
    write_csv,
)

RANDOM_SEED = 20261127
TARGET_HOURS = 10.0
TARGET_SECONDS = TARGET_HOURS * 3600.0


def is_eligible(row: dict[str, str]) -> bool:
    return str(row.get("eligible", "")).strip().lower() in {"1", "true", "yes"}


def select_rows(inventory: list[dict[str, str]], seed: int = RANDOM_SEED) -> tuple[list[dict[str, str]], float, list[dict[str, str]]]:
    eligible = [row for row in inventory if is_eligible(row)]
    canonical = sorted(eligible, key=lambda row: str(row["clip_id"]))
    shuffled = list(canonical)
    random.Random(seed).shuffle(shuffled)
    selected: list[dict[str, str]] = []
    accumulated = 0.0
    for row in shuffled:
        selected.append(row)
        accumulated += float(row["audio_duration"])
        if accumulated >= TARGET_SECONDS:
            break
    excluded = [row for row in inventory if not is_eligible(row)]
    return selected, accumulated, excluded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--inventory", default="")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    inventory_path = Path(args.inventory).resolve() if args.inventory else out_dir / "dataset_inventory.csv"
    inventory = read_csv_dicts(inventory_path)
    if not inventory:
        raise RuntimeError(f"No inventory rows found in {inventory_path}")

    selected, accumulated, excluded = select_rows(inventory, args.seed)
    selected_ids = [row["clip_id"] for row in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise RuntimeError("Duplicate clip IDs in random sample")
    if accumulated < TARGET_SECONDS:
        raise RuntimeError(f"Eligible pool exhausted before 10 h: {accumulated / 3600:.4f} h")

    # Reproducibility check: rebuild from the same inventory and compare exactly.
    again, again_seconds, _ = select_rows(inventory, args.seed)
    reproducible = [r["clip_id"] for r in again] == selected_ids and abs(again_seconds - accumulated) < 1e-9

    manifest_fields = [
        "selection_index", "clip_id", "audio_path", "transcript", "speaker_id", "session_id",
        "source_id", "duration", "original_sample_rate", "channel_count", "synthetic",
        "source_corpus", "content_sha256", "eligible", "condition",
    ]
    manifest_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(selected):
        manifest_rows.append(
            {
                "selection_index": idx,
                "clip_id": row["clip_id"],
                "audio_path": row["audio_path"],
                "transcript": row["transcript"],
                "speaker_id": row.get("speaker_id", "unknown"),
                "session_id": row.get("session_id", "unknown"),
                "source_id": row.get("source_id", "unknown"),
                "duration": float(row["audio_duration"]),
                "original_sample_rate": row.get("original_sample_rate", ""),
                "channel_count": row.get("channel_count", ""),
                "synthetic": str(row.get("synthetic", "")).lower() in {"1", "true", "yes"},
                "source_corpus": row.get("source_corpus", ""),
                "content_sha256": row.get("content_sha256", ""),
                "eligible": True,
                "condition": row.get("source_corpus", "unknown"),
            }
        )

    csv_path = out_dir / "sample_manifest.csv"
    jsonl_path = out_dir / "sample_manifest.jsonl"
    write_csv(csv_path, manifest_fields, manifest_rows)
    atomic_write_text(jsonl_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest_rows))

    excluded_by_reason: dict[str, dict[str, Any]] = {}
    for row in excluded:
        reason = row.get("exclusion_reason") or "unspecified"
        bucket = excluded_by_reason.setdefault(reason, {"count": 0, "clip_ids": []})
        bucket["count"] += 1
        bucket["clip_ids"].append(row["clip_id"])

    original_seconds = sum(float(row["audio_duration"]) for row in inventory)
    eligible_seconds = sum(float(row["audio_duration"]) for row in inventory if is_eligible(row))
    summary = {
        "run_id": args.run_id,
        "random_seed": args.seed,
        "target_hours": TARGET_HOURS,
        "selection_timestamp_utc": utc_now(),
        "original_dataset_clips": len(inventory),
        "original_dataset_duration_seconds": round(original_seconds, 6),
        "original_dataset_duration_hours": round(original_seconds / 3600.0, 6),
        "eligible_clips": sum(1 for row in inventory if is_eligible(row)),
        "eligible_duration_seconds": round(eligible_seconds, 6),
        "eligible_duration_hours": round(eligible_seconds / 3600.0, 6),
        "selected_clips": len(selected),
        "selected_duration_seconds": round(accumulated, 6),
        "selected_duration_hours": round(accumulated / 3600.0, 6),
        "overrun_seconds": round(accumulated - TARGET_SECONDS, 6),
        "first_selection_index": 0,
        "last_selection_index": len(selected) - 1,
        "selected_ids_in_execution_order": selected_ids,
        "sampling_algorithm": (
            "Filter canonical inventory to pre-declared eligible real-speech records; "
            "sort eligible records lexicographically by clip_id; random.Random(seed).shuffle; "
            "walk shuffled list without replacement, adding whole clips until cumulative "
            "actual WAV-header duration >= 10 hours. No waveform samples are shuffled or "
            "truncated and no quality-based changes are made after selection."
        ),
        "whole_clip_policy": "Complete original clips only; final clip may overrun 10.000 h.",
        "reproducibility_check": {
            "same_ids": reproducible,
            "same_duration": reproducible,
            "rerun_selected_clips": len(again),
            "rerun_duration_seconds": round(again_seconds, 6),
        },
        "source_inventory_path": str(inventory_path),
        "source_inventory_sha256": sha256_file(inventory_path),
        "sample_manifest_csv_sha256": sha256_file(csv_path),
        "sample_manifest_jsonl_sha256": sha256_file(jsonl_path),
        "excluded_records_by_reason": excluded_by_reason,
    }
    atomic_write_json(out_dir / "sample_summary.json", summary)
    print(
        json.dumps(
            {
                "selected_clips": len(selected),
                "selected_hours": round(accumulated / 3600.0, 6),
                "eligible_hours": round(eligible_seconds / 3600.0, 6),
                "reproducible": reproducible,
                "manifest_csv_sha256": summary["sample_manifest_csv_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
