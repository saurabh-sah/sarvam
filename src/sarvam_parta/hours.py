from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .validator import read_jsonl


def _union_length(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    total += current_end - current_start
    return total


def audit_hours(manifest_path: Path) -> dict[str, Any]:
    rows = read_jsonl(manifest_path)
    real_intervals: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    synthetic_intervals: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    synthetic_partial_sources: set[tuple[str, str]] = set()
    synthetic_file_durations: dict[tuple[str, str], float] = {}
    for _, row in rows:
        source = row.get("source", {})
        key = (str(source.get("corpus", "")), str(source.get("source_file", "")))
        try:
            interval = (float(source["start"]), float(source["end"]))
        except (KeyError, TypeError, ValueError):
            continue
        if source.get("synthetic") is True:
            synthetic_intervals[key].append(interval)
            try:
                declared_file_duration = float(source.get("source_file_duration", 0) or 0)
            except (TypeError, ValueError):
                declared_file_duration = 0.0
            # Every distinct generated file counts once, not the union of clips cut from it.
            # Prefer explicit full-file duration; otherwise infer only when the record covers from 0.
            inferred = max(interval[1], declared_file_duration)
            synthetic_file_durations[key] = max(synthetic_file_durations.get(key, 0.0), inferred)
            if interval[0] > 1e-6 or (declared_file_duration <= 0 and interval[0] <= 1e-6 and abs(interval[1] - float(row.get("duration", 0) or 0)) > 0.10):
                synthetic_partial_sources.add(key)
        else:
            real_intervals[key].append(interval)

    real_seconds = sum(_union_length(v) for v in real_intervals.values())
    synthetic_seconds = sum(synthetic_file_durations.values())
    return {
        "records": len(rows),
        "unique_real_source_files": len(real_intervals),
        "unique_synthetic_source_files": len(synthetic_intervals),
        "real_union_hours": real_seconds / 3600,
        "synthetic_union_hours_estimate": synthetic_seconds / 3600,
        "combined_hours_estimate": (real_seconds + synthetic_seconds) / 3600,
        "synthetic_partial_source_files_manual_review": [
            {"corpus": corpus, "source_file": source_file}
            for corpus, source_file in sorted(synthetic_partial_sources)
        ],
        "note": (
            "Real source intervals are counted by interval union per source file. Synthetic hours count each distinct "
            "generated source file once using source.source_file_duration when present (otherwise the largest observed "
            "source.end). Any listed partial synthetic source lacks enough metadata for a reliable full-file duration "
            "and needs manual accounting. Full-file TTS records should use start=0, end=duration and declare the full "
            "source_file_duration."
        ),
    }
