from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.evaluation.metrics import ClipEvaluationInput, evaluate_alignments  # noqa: E402
from src.schema import Alignment, WordSpan  # noqa: E402
from validation_common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    mean,
    percentile,
    read_csv_dicts,
    read_jsonl,
    sha256_file,
    utc_now,
    write_csv,
)

BOUNDARY_HEADER = [
    "clip_id", "speaker_id", "condition", "original_index", "word",
    "ref_start", "ref_end", "pred_start", "pred_end", "start_error_ms", "end_error_ms",
]
WORST_HEADER = [
    "priority", "clip_id", "audio_path_hf", "audio_path_local", "transcript", "selection_index",
    "speaker_id", "source_id", "word_index", "original_index", "word", "predicted_start",
    "predicted_end", "duration", "ctc_score", "issue_category", "severity", "reason",
    "review_status", "reviewer", "review_notes",
]


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def group_metrics(records: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        groups[str(rec.get(key, "unknown"))].append(rec)
    rows = []
    for group, recs in sorted(groups.items()):
        total_words = sum(int(r.get("total_original_words", 0)) for r in recs)
        aligned = sum(int(r.get("aligned_words", 0)) for r in recs)
        supported = sum(int(r.get("supported_words_total", 0)) for r in recs)
        oov = sum(int(r.get("oov_words_total", 0)) for r in recs)
        scores = [
            float(w["score"])
            for r in recs for w in r.get("words", []) if w.get("score") is not None
        ]
        elapsed = [as_float(r.get("elapsed_sec")) for r in recs]
        rows.append(
            {
                key: group,
                "clips": len(recs),
                "audio_hours": round(sum(as_float(r.get("duration")) for r in recs) / 3600.0, 6),
                "ok_clips": sum(1 for r in recs if r.get("status") == "ok"),
                "partial_clips": sum(1 for r in recs if r.get("status") == "partial"),
                "failed_clips": sum(1 for r in recs if r.get("status") == "failed"),
                "failure_rate": round(sum(1 for r in recs if r.get("status") == "failed") / len(recs), 6),
                "total_original_words": total_words,
                "aligned_words": aligned,
                "word_coverage_full": round(aligned / total_words, 6) if total_words else 0.0,
                "supported_words_total": supported,
                "word_coverage_supported": round(aligned / supported, 6) if supported else 0.0,
                "oov_words": oov,
                "oov_word_rate": round(oov / total_words, 6) if total_words else 0.0,
                "invalid_timestamps": sum(int(r.get("structural", {}).get("invalid", 0)) for r in recs),
                "zero_duration_words": sum(int(r.get("structural", {}).get("zero_dur", 0)) for r in recs),
                "overlaps": sum(int(r.get("structural", {}).get("overlap", 0)) for r in recs),
                "out_of_range": sum(int(r.get("structural", {}).get("out_of_range", 0)) for r in recs),
                "non_monotonic": sum(int(r.get("structural", {}).get("non_monotonic", 0)) for r in recs),
                "mean_ctc_token_score": round(mean(scores), 6) if scores else "",
                "mean_elapsed_sec": round(mean(elapsed), 6) if elapsed else "",
                "p90_elapsed_sec": round(percentile(elapsed, 90), 6) if elapsed else "",
            }
        )
    return rows


def make_review_rows(records: list[dict[str, Any]], rng_seed: int) -> list[dict[str, Any]]:
    all_scores = [
        float(w["score"])
        for r in records for w in r.get("words", []) if w.get("score") is not None
    ]
    score_cut = percentile(all_scores, 1.0) if all_scores else None
    issues: list[dict[str, Any]] = []

    def add(rec: dict[str, Any], word: dict[str, Any] | None, category: str, severity: int, reason: str) -> None:
        issues.append(
            {
                "clip_id": rec["clip_id"],
                "audio_path_hf": rec.get("audio_path_hf", ""),
                "audio_path_local": rec.get("audio_path_local", ""),
                "transcript": rec.get("transcript", ""),
                "selection_index": rec.get("selection_index", ""),
                "speaker_id": rec.get("speaker_id", ""),
                "source_id": rec.get("source_id", ""),
                "word_index": word.get("word_index", "") if word else "",
                "original_index": word.get("original_index", "") if word else "",
                "word": word.get("word", "") if word else "",
                "predicted_start": word.get("start", "") if word else "",
                "predicted_end": word.get("end", "") if word else "",
                "duration": word.get("duration", "") if word else "",
                "ctc_score": word.get("score", "") if word else rec.get("ctc", {}).get("total_score", ""),
                "issue_category": category,
                "severity": severity,
                "reason": reason[:1000],
            }
        )

    transcript_words_by_clip = {
        str(r["clip_id"]): str(r.get("transcript", "")).split() for r in records
    }
    clean_words: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rec in records:
        if rec.get("status") == "failed":
            add(rec, None, "alignment_failed", 10, f"clip status=failed; reason={rec.get('reason')}")
        elif rec.get("status") == "partial":
            add(rec, None, "partial_alignment", 8, f"clip status=partial; reason={rec.get('reason')}")
        words = rec.get("words", [])
        st = rec.get("structural", {})
        edge = rec.get("edge_diagnostics", {})
        durd = rec.get("duration_diagnostics", {})
        adj = rec.get("adjacent_diagnostics", {})
        if st.get("invalid", 0):
            add(rec, None, "invalid_timestamp_clip", 9, f"{st['invalid']} invalid word spans in clip")
        for idx in rec.get("failed_words", []):
            tw = transcript_words_by_clip[str(rec["clip_id"])]
            if 0 <= int(idx) < len(tw):
                add(rec, {"word_index": idx, "original_index": idx, "word": tw[int(idx)]}, "oov_word_omitted", 7, "OOV/unsupported word omitted from CTC alignment")
        for i, w in enumerate(words):
            d = as_float(w.get("duration"))
            clean = True
            if d <= 0.001:
                add(rec, w, "zero_duration", 9, f"word duration {d:.6f}s")
                clean = False
            elif d < 0.05:
                add(rec, w, "extremely_short_word", 3, f"word duration {d:.3f}s < 50 ms")
                clean = False
            if d > 2.0:
                add(rec, w, "extremely_long_word", 3, f"word duration {d:.3f}s > 2 s")
                clean = False
            if i > 0:
                prev = words[i - 1]
                if as_float(w.get("start")) < as_float(prev.get("end")) - 1e-4:
                    add(rec, w, "overlap", 8, f"start {w.get('start')} precedes previous end {prev.get('end')}")
                    clean = False
                if w.get("start") == prev.get("start") and w.get("end") == prev.get("end"):
                    add(rec, w, "repeated_timestamps", 6, "identical start/end to previous word")
                    clean = False
                gap = as_float(w.get("start")) - as_float(prev.get("end"))
                if gap > 1.0:
                    add(rec, w, "large_internal_gap", 3, f"gap {gap:.3f}s after previous word")
                    clean = False
            if as_float(w.get("start")) < -1e-3 or as_float(w.get("end")) > as_float(rec.get("duration")) + 1e-3:
                add(rec, w, "out_of_range", 9, "timestamp outside [0, clip_duration]")
                clean = False
            if rec.get("ctc", {}).get("total_score") is not None and score_cut is not None and w.get("score") is not None and float(w["score"]) < score_cut:
                add(rec, w, "very_low_ctc_token_score", 3, f"word score {w['score']} < corpus 1st percentile {score_cut:.4f}")
                clean = False
            if i == 0 and edge.get("first_word_start_at_zero"):
                add(rec, w, "first_word_start_at_zero", 4, "first word starts at ~0; inspect leading silence")
                clean = False
            if i == len(words) - 1 and edge.get("final_word_end_pinned"):
                add(rec, w, "final_word_end_pinned", 4, "final word ends within 50 ms of clip duration")
                clean = False
            if clean and rec.get("status") == "ok":
                clean_words.append((rec, w))

    import random

    rng = random.Random(rng_seed)
    rng.shuffle(clean_words)
    for rec, w in clean_words[:50]:
        add(rec, w, "control_random_valid", 0, "random control from structurally valid, ok-status alignment; not a defect flag")

    issues.sort(key=lambda x: (-int(x["severity"]), int(x["selection_index"] or 0), int(x["word_index"] or -1)))
    for priority, row in enumerate(issues, 1):
        row["priority"] = priority
        row["review_status"] = ""
        row["reviewer"] = ""
        row["review_notes"] = ""
    return issues


def audit(manifest: list[dict[str, str]], records: list[dict[str, Any]], failures: list[dict[str, Any]], word_rows: list[dict[str, str]]) -> dict[str, Any]:
    manifest_ids = [r["clip_id"] for r in manifest]
    result_ids = [str(r["clip_id"]) for r in records]
    manifest_set, result_set = set(manifest_ids), set(result_ids)
    expected_words = sum(int(r.get("aligned_words", 0)) for r in records)
    word_key_counts = collections.Counter((r.get("clip_id", ""), r.get("word_index", "")) for r in word_rows)
    audit_obj = {
        "manifest_clips": len(manifest_ids),
        "manifest_unique_clips": len(manifest_set),
        "per_clip_result_rows": len(result_ids),
        "per_clip_unique_clips": len(result_set),
        "missing_clip_ids": sorted(manifest_set - result_set),
        "extra_clip_ids": sorted(result_set - manifest_set),
        "duplicate_per_clip_ids": [k for k, v in collections.Counter(result_ids).items() if v > 1],
        "non_ok_clips": sum(1 for r in records if r.get("status") != "ok"),
        "failure_case_rows": len(failures),
        "failure_case_unique_clips": len({str(r.get("clip_id")) for r in failures}),
        "expected_word_rows_from_per_clip": expected_words,
        "actual_word_rows": len(word_rows),
        "duplicate_word_rows": sum(1 for v in word_key_counts.values() if v > 1),
    }
    audit_obj["passed"] = (
        len(manifest_set) == len(result_ids) == len(result_set)
        and not audit_obj["missing_clip_ids"]
        and not audit_obj["extra_clip_ids"]
        and not audit_obj["duplicate_per_clip_ids"]
        and audit_obj["non_ok_clips"] == audit_obj["failure_case_rows"] == audit_obj["failure_case_unique_clips"]
        and expected_words == len(word_rows)
        and audit_obj["duplicate_word_rows"] == 0
    )
    return audit_obj


def prior_result_comparison(
    sample_ids: list[str],
    prior_selection_path: Path,
    prior_dir: Path,
) -> dict[str, Any]:
    selection: dict[str, Any] = {}
    if prior_selection_path.exists():
        selection = json.loads(prior_selection_path.read_text(encoding="utf-8"))
    prior_by_model: dict[str, dict[str, Any]] = {}
    if prior_dir.exists():
        for model_dir in sorted(p for p in prior_dir.iterdir() if p.is_dir()):
            quality_path = model_dir / "benchmark-1.5h" / "alignment_quality.csv"
            if not quality_path.exists():
                continue
            rows = read_csv_dicts(quality_path)
            prior_ids = {str(r.get("id", "")) for r in rows if r.get("id")}
            overlap = sorted(set(sample_ids) & prior_ids)
            scores = [
                float(r["mean_ctc_frame_score"])
                for r in rows
                if r.get("id") in overlap and r.get("mean_ctc_frame_score")
            ]
            prior_by_model[model_dir.name] = {
                "prior_clips": len(rows),
                "prior_unique_clips": len(prior_ids),
                "overlap_clips": len(overlap),
                "overlap_ids": overlap,
                "mean_ctc_frame_score_on_overlap": round(mean(scores), 6) if scores else None,
            }
    overlap_union = sorted({i for v in prior_by_model.values() for i in v["overlap_ids"]})
    same_model_error = next(
        (e for e in selection.get("model_errors", []) if str(e).startswith("Harveenchadha/vakyansh")),
        "",
    )
    return {
        "status": "limited_non_accuracy_comparison",
        "prior_selection_path": str(prior_selection_path) if prior_selection_path.exists() else "",
        "prior_benchmark_clips": selection.get("benchmark_clips"),
        "prior_benchmark_audio_hours": selection.get("benchmark_audio_hours"),
        "prior_reference_description": selection.get("reference", ""),
        "prior_reference_is_independent_human_gold": False,
        "prior_winner": selection.get("selected_for_full_run", ""),
        "prior_same_model_status": (
            "failed_before_alignment" if same_model_error else "not_available"
        ),
        "prior_same_model_error_summary": (
            same_model_error.splitlines()[0][:500] if same_model_error else ""
        ),
        "prior_overall_clip_count_union": overlap_union,
        "prior_overlap_clip_count_union": len(overlap_union),
        "per_prior_model": prior_by_model,
        "interpretation": (
            "Prior outputs used existing machine-generated hi_words as pseudo-references and the "
            "Vakyansh attempt failed before alignment, so no paired boundary-accuracy comparison "
            "is possible. Any overlap is compared only for clip coverage/CTC scores."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sample-manifest", required=True)
    parser.add_argument(
        "--prior-selection",
        default=r"C:\Users\Deepa\AppData\Local\Temp\opencode\hf_dataset_meta\new_hindi_timestamps\model_comparison\selection.json",
    )
    parser.add_argument(
        "--prior-dir",
        default=r"C:\Users\Deepa\AppData\Local\Temp\opencode\hf_dataset_meta\new_hindi_timestamps\model_comparison",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    sample_manifest = Path(args.sample_manifest).resolve()
    manifest = read_csv_dicts(sample_manifest)
    records = read_jsonl(out_dir / "per_clip_results.jsonl")
    failures_path = out_dir / "failure_cases.jsonl"
    # A clean run writes no failure rows, so the file is absent rather than empty.
    # Create an empty file (not a fabricated record) so downstream artifacts are consistent.
    if not failures_path.exists():
        failures_path.write_text("", encoding="utf-8")
    failures = read_jsonl(failures_path)
    word_rows = read_csv_dicts(out_dir / "per_word_results.csv")
    if not records:
        raise RuntimeError("No per_clip_results.jsonl records to finalize")
    run_meta_path = out_dir / "run_metadata.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {}
    runtime = json.loads((out_dir / "runtime_metrics.json").read_text(encoding="utf-8")) if (out_dir / "runtime_metrics.json").exists() else {}
    sample_summary = json.loads((out_dir / "sample_summary.json").read_text(encoding="utf-8")) if (out_dir / "sample_summary.json").exists() else {}
    inventory_meta = json.loads((out_dir / "inventory_metadata.json").read_text(encoding="utf-8")) if (out_dir / "inventory_metadata.json").exists() else {}
    prior_comparison = prior_result_comparison(
        [str(r["clip_id"]) for r in manifest],
        Path(args.prior_selection),
        Path(args.prior_dir),
    )

    eval_inputs = []
    for rec in records:
        words = [
            WordSpan(
                word=str(w["word"]), start=float(w["start"]), end=float(w["end"]),
                score=w.get("score"), original_index=w.get("original_index"), status=w.get("status", "ok"),
            )
            for w in rec.get("words", [])
        ]
        al = Alignment(
            start=words[0].start if words else 0.0,
            end=words[-1].end if words else 0.0,
            words=words,
            status=rec.get("status", "failed"),
            method=rec.get("method", "ctc_final_vad"),
            score=rec.get("ctc", {}).get("total_score"),
            failed_words=rec.get("failed_words", []),
            oov_words=rec.get("failed_words", []),
            oov_chars={int(k): v for k, v in rec.get("oov_chars", {}).items()},
            reason=rec.get("reason"),
            total_words=int(rec.get("total_original_words", len(words))),
            supported_words=int(rec.get("supported_words_total", len(words))),
        )
        eval_inputs.append(
            ClipEvaluationInput(
                clip_id=str(rec["clip_id"]),
                speaker_id=str(rec.get("speaker_id", "unknown")),
                session_id=str(rec.get("session_id", "unknown")),
                duration=float(rec.get("duration", 0.0)),
                alignment=al,
                reference_words=None,
                condition=str(rec.get("source_id", "unknown")),
            )
        )
    report = evaluate_alignments(eval_inputs)

    total_seconds = sum(as_float(r.get("duration")) for r in records)
    status_seconds = collections.defaultdict(float)
    for rec in records:
        status_seconds[str(rec.get("status"))] += as_float(rec.get("duration"))
    statuses = collections.Counter(str(r.get("status")) for r in records)
    total_words = sum(int(r.get("total_original_words", 0)) for r in records)
    aligned_words = sum(int(r.get("aligned_words", 0)) for r in records)
    supported_total = sum(int(r.get("supported_words_total", 0)) for r in records)
    oov_words = sum(int(r.get("oov_words_total", 0)) for r in records)
    oov_chars = sum(len(v) for r in records for v in r.get("oov_chars", {}).values())
    word_durations = [float(w["duration"]) for r in records for w in r.get("words", [])]
    gaps = [
        float(r["words"][i]["start"]) - float(r["words"][i - 1]["end"])
        for r in records for i in range(1, len(r.get("words", [])))
    ]
    elapsed = [as_float(r.get("elapsed_sec")) for r in records]
    speech_rates = [
        int(r.get("total_original_words", 0)) / as_float(r.get("duration"), 1e-9)
        for r in records if as_float(r.get("duration")) > 0
    ]
    duration_buckets = collections.Counter()
    for rec in records:
        d = as_float(rec.get("duration"))
        bucket = "0-10s" if d <= 10 else "10-20s" if d <= 20 else "20-40s" if d <= 40 else "40-60s"
        duration_buckets[bucket] += 1

    audit_obj = audit(manifest, records, failures, word_rows)
    source_rows = group_metrics(records, "source_id")
    speaker_rows = group_metrics(records, "speaker_id")
    write_csv(out_dir / "source_metrics.csv", list(source_rows[0].keys()) if source_rows else ["source_id"], source_rows)
    write_csv(out_dir / "speaker_metrics.csv", list(speaker_rows[0].keys()) if speaker_rows else ["speaker_id"], speaker_rows)
    write_csv(out_dir / "boundary_errors.csv", BOUNDARY_HEADER, [])

    review_rows = make_review_rows(records, int(sample_summary.get("random_seed", 20261127)))
    write_csv(out_dir / "worst_examples.csv", WORST_HEADER, review_rows)
    write_csv(out_dir / "manual_review_queue.csv", WORST_HEADER, review_rows)

    edge_counts = {
        "first_word_start_at_zero": sum(1 for r in records if r.get("edge_diagnostics", {}).get("first_word_start_at_zero")),
        "final_word_end_pinned": sum(1 for r in records if r.get("edge_diagnostics", {}).get("final_word_end_pinned")),
        "leading_silence_gt_200ms": sum(1 for r in records if as_float(r.get("edge_diagnostics", {}).get("leading_silence_estimate_s"), -1) > 0.2),
        "trailing_silence_gt_200ms": sum(1 for r in records if as_float(r.get("edge_diagnostics", {}).get("trailing_silence_estimate_s"), -1) > 0.2),
        "leading_silence_gt_1s": sum(1 for r in records if as_float(r.get("edge_diagnostics", {}).get("leading_silence_estimate_s"), -1) > 1.0),
        "trailing_silence_gt_1s": sum(1 for r in records if as_float(r.get("edge_diagnostics", {}).get("trailing_silence_estimate_s"), -1) > 1.0),
    }
    metrics = {
        "run_id": args.run_id,
        "finalized_at_utc": utc_now(),
        "config_hash": runtime.get("config_hash", ""),
        "source_manifest_sha256": sha256_file(sample_manifest),
        "per_clip_results_sha256": sha256_file(out_dir / "per_clip_results.jsonl"),
        "per_word_results_sha256": sha256_file(out_dir / "per_word_results.csv"),
        "failure_cases_sha256": sha256_file(out_dir / "failure_cases.jsonl"),
        "audio_hours": {
            "selected": round(total_seconds / 3600.0, 6),
            "ok": round(status_seconds["ok"] / 3600.0, 6),
            "partial": round(status_seconds["partial"] / 3600.0, 6),
            "failed": round(status_seconds["failed"] / 3600.0, 6),
        },
        "clip_counts": {
            "selected": len(manifest),
            "processed": len(records),
            "ok": statuses["ok"],
            "partial": statuses["partial"],
            "failed": statuses["failed"],
            "alignment_success_rate": round(statuses["ok"] / max(1, len(records)), 6),
            "partial_rate": round(statuses["partial"] / max(1, len(records)), 6),
            "failure_rate": round(statuses["failed"] / max(1, len(records)), 6),
        },
        "word_counts": {
            "total_original_words": total_words,
            "aligned_words": aligned_words,
            "supported_words": supported_total,
            "oov_words": oov_words,
            "word_coverage_full": round(aligned_words / total_words, 6) if total_words else 0.0,
            "word_coverage_supported": round(aligned_words / supported_total, 6) if supported_total else 0.0,
            "oov_word_rate": round(oov_words / total_words, 6) if total_words else 0.0,
            "oov_character_instances": oov_chars,
        },
        "structural": {
            "invalid_timestamp_count": report.operational.invalid_timestamp_count,
            "invalid_timestamp_rate": report.operational.invalid_timestamp_rate,
            "zero_duration_count": report.operational.zero_duration_count,
            "zero_duration_rate": round(report.operational.zero_duration_count / max(1, len(word_durations)), 6),
            "negative_duration_count": report.operational.negative_duration_count,
            "out_of_range_count": report.operational.out_of_range_count,
            "out_of_range_rate": round(report.operational.out_of_range_count / max(1, len(word_durations)), 6),
            "overlap_count": report.operational.overlap_count,
            "overlap_rate": round(report.operational.overlap_count / max(1, len(gaps)), 6),
            "non_monotonic_count": report.operational.monotonicity_violations,
            "non_monotonic_rate": round(report.operational.monotonicity_violations / max(1, len(gaps)), 6),
        },
        "word_duration_seconds": {
            "count": len(word_durations),
            "min": min(word_durations) if word_durations else None,
            "p50": percentile(word_durations, 50),
            "p90": percentile(word_durations, 90),
            "p99": percentile(word_durations, 99),
            "max": max(word_durations) if word_durations else None,
            "lt_50ms": sum(1 for d in word_durations if d < 0.05),
            "gt_2s": sum(1 for d in word_durations if d > 2.0),
            "le_1ms": sum(1 for d in word_durations if d <= 0.001),
        },
        "adjacent_seconds": {
            "count": len(gaps),
            "mean_gap": mean(gaps),
            "p90_gap": percentile(gaps, 90),
            "max_gap": max(gaps) if gaps else None,
            "gaps_gt_1s": sum(1 for g in gaps if g > 1.0),
            "overlaps": sum(1 for g in gaps if g < -1e-4),
        },
        "edge_diagnostics": edge_counts,
        "recording_profile": {
            "duration_buckets": dict(duration_buckets),
            "speech_rate_words_per_sec": {
                "p10": percentile(speech_rates, 10),
                "p50": percentile(speech_rates, 50),
                "p90": percentile(speech_rates, 90),
            },
            "noise_or_quality_metadata": "not_available_in_dataset",
            "code_switching_metadata": "not_available; OOV words/chars used as heuristic only",
        },
        "throughput": runtime,
        "memory": {
            "peak_process_rss_mb": runtime.get("peak_process_rss_mb"),
            "current_process_rss_mb": runtime.get("current_process_rss_mb"),
            "peak_vram_mb": runtime.get("peak_vram_mb"),
            "cpu_utilization_percent_mean": runtime.get("mean_cpu_percent"),
            "gpu_utilization": runtime.get("gpu_utilization"),
        },
        "boundary_accuracy": {
            "status": "not_computed",
            "reason": "No independent human word-boundary timestamps exist for the selected sample.",
            "start_mae_ms": None,
            "end_mae_ms": None,
            "identity_aware_f1": None,
            "bootstrap_cis": None,
            "note": "Dataset hi_words are machine-generated and are never used as reference timestamps.",
        },
        "previous_result_comparison": prior_comparison,
        "manual_review": {
            "flagged_rows": sum(1 for r in review_rows if r["issue_category"] != "control_random_valid"),
            "random_control_rows": sum(1 for r in review_rows if r["issue_category"] == "control_random_valid"),
        },
        "audit": audit_obj,
    }
    atomic_write_json(out_dir / "metrics.json", metrics)

    completed = {**run_meta, "status": "completed" if audit_obj["passed"] else "completed_with_audit_findings", "finalized_at_utc": utc_now(), "audit": audit_obj}
    atomic_write_json(run_meta_path, completed)

    top_failures = collections.Counter(
        str(r.get("reason", "unknown_reason")).split(":")[0] for r in records if r.get("status") != "ok"
    )
    top_sources = sorted(source_rows, key=lambda r: r["failure_rate"], reverse=True)[:10]
    top_speakers = sorted(speaker_rows, key=lambda r: r["failure_rate"], reverse=True)[:10]

    report_lines = [
        "# Validation 10h — Evidence-Based Report",
        "",
        f"- Run ID: `{args.run_id}`",
        f"- Finalized: `{utc_now()}`",
        f"- Audit passed: **{audit_obj['passed']}**",
        "",
        "## FACTS",
        "",
        f"1. Original dataset discovered: `{inventory_meta.get('dataset_repo', 'team2-2-59/sarvam-midterm-dataset')}` at revision `{inventory_meta.get('dataset_revision', 'unknown')}`.",
        f"2. Original audio duration measured from WAV headers: **{inventory_meta.get('actual_duration_hours_from_wav_headers', 0):.4f} h** across `{inventory_meta.get('manifest_records', 0):,}` clips.",
        f"3. Eligible real-speech pool after pre-declared exclusions: `{sample_summary.get('eligible_clips', 0):,}` clips / **{sample_summary.get('eligible_duration_hours', 0):.4f} h**. Synthetic records ({inventory_meta.get('groups', {}).get('synthetic', {}).get('hours', 0):.4f} h) were excluded before sampling and are not a substitute for real speech.",
        f"4. Random sample: seed `{sample_summary.get('random_seed', 20261127)}`, `{sample_summary.get('selected_clips', 0):,}` whole clips, **{sample_summary.get('selected_duration_hours', 0):.4f} h** (overrun `{sample_summary.get('overrun_seconds', 0):.3f} s`).",
        f"5. Selection reproducibility: IDs and duration identical on rerun = **{sample_summary.get('reproducibility_check', {}).get('same_ids', False)}**.",
        f"6. Model from pushed code: `{run_meta.get('model_id', 'Harveenchadha/vakyansh-wav2vec2-hindi-him-4200')}` at revision `{run_meta.get('model_revision', 'unknown')}`; git commit `{run_meta.get('git_commit', 'unknown')}`.",
        f"7. Frozen configuration: boundary_mode=`{run_meta.get('boundary_mode', 'final_vad')}`, edge_mode=`{run_meta.get('edge_mode', 'none')}`, blank_id=`{run_meta.get('effective_blank_id', run_meta.get('blank_id_override', 'calibrated'))}`, backend=`{run_meta.get('backend', 'auto')}`, frame_map=`{run_meta.get('frame_map_mode', 'stride')}`.",
        f"8. Device: `{run_meta.get('device', 'unknown')}`; torch `{run_meta.get('versions', {}).get('torch', 'unknown')}`, torchaudio `{run_meta.get('versions', {}).get('torchaudio', 'unknown')}`, transformers `{run_meta.get('versions', {}).get('transformers', 'unknown')}`, Python `{run_meta.get('versions', {}).get('python', 'unknown')}`.",
        "9. Independent human word timestamps were not available. Dataset `hi_words` are machine-generated and were not used as references.",
        "",
        "## MEASURED RESULTS",
        "",
        f"- Processed: `{len(records):,}` clips / **{metrics['audio_hours']['selected']:.4f} h**; ok `{statuses['ok']:,}`, partial `{statuses['partial']:,}`, failed `{statuses['failed']:,}`.",
        f"- Word coverage: **{metrics['word_counts']['word_coverage_full']:.4%}** overall (`{aligned_words:,}/{total_words:,}`); supported-word coverage **{metrics['word_counts']['word_coverage_supported']:.4%}** (`{aligned_words:,}/{supported_total:,}`).",
        f"- OOV words: `{oov_words:,}` (**{metrics['word_counts']['oov_word_rate']:.4%}**); OOV character instances `{oov_chars:,}`.",
        f"- Invalid timestamps: `{metrics['structural']['invalid_timestamp_count']:,}` (word-level rate **{metrics['structural']['invalid_timestamp_rate']:.4%}**); zero-duration `{metrics['structural']['zero_duration_count']:,}`, out-of-range `{metrics['structural']['out_of_range_count']:,}`, overlaps `{metrics['structural']['overlap_count']:,}`, non-monotonic `{metrics['structural']['non_monotonic_count']:,}`.",
        f"- Throughput: `{runtime.get('clips_per_sec') or 0:.4f}` clips/s, `{runtime.get('audio_hours_per_wall_hour') or 0:.4f}` audio-h per wall-h, P50/P90 clip time `{runtime.get('p50_clip_sec') or 0:.3f}`/`{runtime.get('p90_clip_sec') or 0:.3f}` s.",
        f"- Peak process RSS: **{runtime.get('peak_process_rss_mb') or 0:.1f} MiB**; peak VRAM `{runtime.get('peak_vram_mb') or 0:.1f} MiB` ({'CUDA run; utilization not sampled' if str(run_meta.get('device', '')).lower() == 'cuda' else 'CPU-only run'}); mean process CPU `{runtime.get('mean_cpu_percent') or 0:.1f}%`.",
        f"- First-word starts at ~zero: `{edge_counts['first_word_start_at_zero']:,}` clips; final-word end pinned to clip duration: `{edge_counts['final_word_end_pinned']:,}` clips.",
        f"- Manual review queue: `{metrics['manual_review']['flagged_rows']:,}` heuristic flags plus `{metrics['manual_review']['random_control_rows']:,}` random controls.",
        "",
        "### Biggest failure categories",
        "",
    ]
    for reason, count in top_failures.most_common(10):
        report_lines.append(f"- `{reason}`: {count}")
    if not top_failures:
        report_lines.append("- None recorded.")
    report_lines.extend(["", "### Highest failure-rate sources", ""])
    for row in top_sources:
        report_lines.append(f"- `{row['source_id']}`: {row['failure_rate']:.2%} over {row['clips']} clips")
    report_lines.extend(["", "### Highest failure-rate speakers", ""])
    for row in top_speakers:
        report_lines.append(f"- `{row['speaker_id']}`: {row['failure_rate']:.2%} over {row['clips']} clips")
    report_lines.extend(
        [
            "",
            "## PRIOR RESULT COMPARISON",
            "",
            f"- Prior dataset-side model comparison: `{prior_comparison.get('prior_benchmark_clips', 0)}` clips / `{prior_comparison.get('prior_benchmark_audio_hours', 0)}` h, using `{prior_comparison.get('prior_reference_description', 'machine-generated timings')}` as reference (not human gold).",
            f"- Prior same-model attempt status: `{prior_comparison.get('prior_same_model_status')}`; `{prior_comparison.get('prior_same_model_error_summary', 'no error detail')}`",
            f"- Clip-level overlap with this 10 h sample: `{prior_comparison.get('prior_overlap_clip_count_union', 0)}` clips across prior model outputs.",
            "- No prior Vakyansh boundary output exists for overlapping clips, so no paired start/end MAE or F1 comparison is reported.",
            "",
            "## HEURISTIC FLAGS",
            "",
            "- Zero/short/long word spans, overlaps, large gaps, first-word-at-zero, final-word-pinned, and low CTC token scores are **inspection flags only**; none proves a boundary is wrong.",
            "- Leading/trailing silence estimates use a fixed 25 ms RMS window, 10 ms hop, and a percentile-derived threshold. They are operational diagnostics, not phoneme-level ground truth.",
            "- Code-switching is not labeled in the dataset; OOV words/characters are a proxy and may also reflect tokenizer coverage or punctuation.",
            "- No boundary errors are computed. `boundary_errors.csv` intentionally has a header and no rows.",
            "",
            "## UNVERIFIED ASSUMPTIONS",
            "",
            "- The original transcript words are correct and complete; this validation does not re-verify transcription accuracy.",
            "- WAV header duration is treated as actual clip duration; all clips were header-readable in the inventory.",
            "- `session_id` is mapped from `source.source_file`; the dataset has no separate independent session identifier.",
            "- Recording quality and noise conditions are absent from metadata, so subgroup conclusions about acoustic conditions cannot be made.",
            (
                "- This validation ran on the H100 GPU node through the validation harness; the production batch runner `tools/align_ai4bharat_h100.py` was not executed."
                if str(run_meta.get("device", "")).lower() == "cuda"
                else "- The CPU run is operationally representative of this environment only; the production H100 runner was not executed here."
            ),
            "- Synthetic records were excluded by pre-declared policy; this makes the sample representative of the real-speech subset, not of the 86.498 h synthetic portion.",
            "",
            "## RECOMMENDATIONS",
            "",
            "1. Listen to and manually time 30–60 minutes of representative real Hindi speech from this sample, with two independent annotators and adjudication; fill a gold CSV and rerun identity-aware boundary evaluation.",
            "2. Prioritize `manual_review_queue.csv`, including the random controls, before production release.",
            "3. Investigate the highest failure-rate sources/speakers and all OOV records; do not silently convert failures to successes.",
            "4. Re-run the same frozen configuration through the production batch runner and audit its QA artifacts; the validation harness on H100 is not a substitute for runner verification.",
            "5. Reconcile the pilot documentation F1 mismatch (`0.458` in README/remediation notes versus `0.507` in saved `validation/metrics.json`) before quoting historical accuracy numbers.",
            "6. Keep release status CONDITIONAL / NOT READY until human-grounded accuracy is demonstrated.",
            "",
            "## FINAL AUDIT",
            "",
            f"- Manifest clips: `{audit_obj['manifest_clips']:,}`; per-clip rows: `{audit_obj['per_clip_result_rows']:,}`; unique clips: `{audit_obj['per_clip_unique_clips']:,}`.",
            f"- Missing clips: `{len(audit_obj['missing_clip_ids'])}`; extra clips: `{len(audit_obj['extra_clip_ids'])}`; duplicate per-clip IDs: `{len(audit_obj['duplicate_per_clip_ids'])}`.",
            f"- Non-ok clips: `{audit_obj['non_ok_clips']:,}`; failure log rows: `{audit_obj['failure_case_rows']:,}`; unique failure clips: `{audit_obj['failure_case_unique_clips']:,}`.",
            f"- Expected word rows: `{audit_obj['expected_word_rows_from_per_clip']:,}`; actual: `{audit_obj['actual_word_rows']:,}`; duplicate word rows: `{audit_obj['duplicate_word_rows']:,}`.",
            f"- Resume evidence: `{runtime.get('skipped_already_completed', 'not_recorded')}` already-completed clips skipped in final invocation.",
            "",
            "## ARTIFACTS",
            "",
            f"- `{out_dir / 'dataset_inventory.csv'}`",
            f"- `{out_dir / 'inventory_report.md'}`",
            f"- `{out_dir / 'inventory_metadata.json'}`",
            f"- `{out_dir / 'sample_manifest.csv'}`",
            f"- `{out_dir / 'sample_manifest.jsonl'}`",
            f"- `{out_dir / 'sample_summary.json'}`",
            f"- `{out_dir / 'per_clip_results.jsonl'}`",
            f"- `{out_dir / 'per_word_results.csv'}`",
            f"- `{out_dir / 'failure_cases.jsonl'}`",
            f"- `{out_dir / 'metrics.json'}`",
            f"- `{out_dir / 'source_metrics.csv'}`",
            f"- `{out_dir / 'speaker_metrics.csv'}`",
            f"- `{out_dir / 'boundary_errors.csv'}` (header only — no human gold)",
            f"- `{out_dir / 'worst_examples.csv'}`",
            f"- `{out_dir / 'manual_review_queue.csv'}`",
            f"- `{out_dir / 'run_metadata.json'}`",
            f"- `{out_dir / 'validation_report.md'}`",
            "",
        ]
    )
    atomic_write_text(out_dir / "validation_report.md", "\n".join(report_lines))
    print(json.dumps({"audit_passed": audit_obj["passed"], "metrics_path": str(out_dir / "metrics.json")}, indent=2))


if __name__ == "__main__":
    main()
