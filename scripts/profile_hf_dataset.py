#!/usr/bin/env python3
"""Profile IndicVoices metadata without decoding or retaining any audio.

The script removes the audio column before iterating, so it is intended to
estimate duration/scenario/quality distributions cheaply before extraction.
"""
from __future__ import annotations

import argparse
import ast
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def disable_audio_decoding(dataset: Any) -> Any:
    """Disable Hugging Face Audio decoding before iterating the stream.

    Important: removing an Audio column alone may still cause the decoder to be
    initialized while rows are materialized. The feature must first be switched
    to metadata/raw-byte mode. This profiler never needs decoded audio.
    """
    decode = getattr(dataset, "decode", None)
    if callable(decode):
        try:
            return decode(False)
        except (TypeError, AttributeError, NotImplementedError):
            pass

    features = getattr(dataset, "features", None)
    cast_column = getattr(dataset, "cast_column", None)
    if features and callable(cast_column):
        try:
            from datasets import Audio  # type: ignore[import-not-found]
            for name, feature in features.items():
                if feature.__class__.__name__ == "Audio":
                    dataset = dataset.cast_column(name, Audio(decode=False))
            return dataset
        except (ImportError, TypeError, AttributeError, ValueError):
            pass

    raise RuntimeError(
        "Could not disable automatic Audio decoding. Upgrade with "
        "`python -m pip install -U datasets`. Metadata profiling must not need TorchCodec."
    )


def parse_report(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ai4bharat/IndicVoices")
    parser.add_argument("--config", default="hindi")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--shuffle-buffer", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--min-duration", type=float, default=10.0)
    parser.add_argument("--max-duration", type=float, default=60.0)
    parser.add_argument("--output", default="reports/indicvoices_profile.json")
    args = parser.parse_args()
    if args.max_rows < 1 or args.shuffle_buffer < 1:
        parser.error("--max-rows and --shuffle-buffer must be positive")

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        print("Install dependencies with: python -m pip install -r requirements-pilot.txt", file=sys.stderr)
        return 2

    print(f"Loading metadata stream: {args.dataset}/{args.config} [{args.split}]")
    try:
        ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True, token=True)
        if "audio_filepath" not in ds.column_names:
            raise RuntimeError(f"Expected audio_filepath column; available: {ds.column_names}")
        # This must happen BEFORE iteration and BEFORE removing the column.
        # Otherwise row materialization may initialize TorchCodec on Windows.
        ds = disable_audio_decoding(ds)
        ds = ds.remove_columns(["audio_filepath"])
        if hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

        durations: list[float] = []
        buckets: Counter[str] = Counter()
        scenarios: Counter[str] = Counter()
        tasks: Counter[str] = Counter()
        states: Counter[str] = Counter()
        decisions: Counter[str] = Counter()
        speakers: set[str] = set()
        speaker_rows: Counter[str] = Counter()
        candidate_count = 0
        candidate_duration = 0.0
        missing_verbatim = 0
        parse_failures = 0
        noisy_candidate_count = 0
        transcript_chars: list[int] = []

        for idx, row in enumerate(ds):
            if idx >= args.max_rows:
                break
            try:
                duration = float(row.get("duration", 0) or 0)
            except (TypeError, ValueError):
                duration = 0.0
            if duration > 0:
                durations.append(duration)
                if duration < 1:
                    buckets["<1s"] += 1
                elif duration < 5:
                    buckets["1-5s"] += 1
                elif duration < 10:
                    buckets["5-10s"] += 1
                elif duration <= 30:
                    buckets["10-30s"] += 1
                elif duration <= 60:
                    buckets["30-60s"] += 1
                else:
                    buckets[">60s"] += 1

            scenario = str(row.get("scenario") or "UNKNOWN")
            task = str(row.get("task_name") or "UNKNOWN")
            state = str(row.get("state") or "UNKNOWN")
            scenarios[scenario] += 1
            tasks[task] += 1
            states[state] += 1
            speaker = str(row.get("speaker_id") or "").strip()
            if speaker:
                speakers.add(speaker)
                speaker_rows[speaker] += 1

            report = parse_report(row.get("verification_report"))
            if not report and row.get("verification_report"):
                parse_failures += 1
            decision = str(report.get("decision", "UNKNOWN")).lower()
            decisions[decision] += 1
            if report.get("noise_persistent") is True:
                noisy_candidate_count += 1

            transcript = str(row.get("verbatim") or "").strip()
            transcript_chars.append(len(transcript))
            if not transcript:
                missing_verbatim += 1
            if args.min_duration <= duration <= args.max_duration and transcript and speaker:
                candidate_count += 1
                candidate_duration += duration

        if not durations:
            raise RuntimeError("No usable durations observed; check dataset access/config/split")

        durations_sorted = sorted(durations)
        def percentile(p: float) -> float:
            pos = min(len(durations_sorted) - 1, max(0, round((len(durations_sorted) - 1) * p)))
            return round(durations_sorted[pos], 3)

        output = {
            "dataset": args.dataset,
            "config": args.config,
            "split": args.split,
            "sampled_rows": len(durations),
            "shuffle_seed": args.seed,
            "shuffle_buffer": args.shuffle_buffer,
            "duration_seconds": {
                "min": round(min(durations), 3),
                "median": round(statistics.median(durations), 3),
                "p90": percentile(0.90),
                "p95": percentile(0.95),
                "max": round(max(durations), 3),
                "mean": round(statistics.mean(durations), 3),
            },
            "duration_buckets": dict(buckets),
            "eligible_duration_transcript_speaker_candidates": {
                "min_duration_seconds": args.min_duration,
                "max_duration_seconds": args.max_duration,
                "count": candidate_count,
                "total_hours_if_all_used": round(candidate_duration / 3600, 4),
            },
            "unique_speakers_observed": len(speakers),
            "speakers_with_multiple_rows": sum(1 for _, n in speaker_rows.items() if n > 1),
            "missing_verbatim_rows": missing_verbatim,
            "unparsed_verification_reports": parse_failures,
            "rows_marked_persistent_noise": noisy_candidate_count,
            "transcript_character_count": {
                "median": round(statistics.median(transcript_chars), 1) if transcript_chars else 0,
                "p90": percentile_from(transcript_chars, 0.90),
            },
            "verification_decisions": dict(decisions.most_common()),
            "scenarios": dict(scenarios.most_common(30)),
            "task_names": dict(tasks.most_common(30)),
            "states": dict(states.most_common(20)),
            "warning": "This is a shuffled metadata sample, not a census of the whole split. No audio was exported and no records were approved for Part A.",
        }
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(output, ensure_ascii=False, indent=2))
        print(f"\nSaved profile to {path}")
        return 0
    except Exception as exc:
        print(f"Profile failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "connection" in str(exc).lower() or "server disconnected" in str(exc).lower():
            print("Check network connectivity, HF authentication and access approval, then retry.", file=sys.stderr)
        return 1


def percentile_from(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    pos = min(len(vals) - 1, max(0, round((len(vals) - 1) * p)))
    return float(vals[pos])


if __name__ == "__main__":
    raise SystemExit(main())
