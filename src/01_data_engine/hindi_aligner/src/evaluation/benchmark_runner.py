from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from src.aligner.base import AlignerModel
from src.evaluation.metrics import ClipEvaluationInput, ReferenceWord, evaluate_alignments
from src.schema import Alignment, Transcript, WordSpan


def _get_process_peak_rss_bytes() -> int:
    """Return actual OS process peak resident set size (RSS) in bytes."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        return 0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage * 1024)


@dataclass(frozen=True)
class ManifestEntry:
    """Single recording entry in the validation manifest."""

    clip_id: str
    audio_path: str
    transcript: str
    speaker_id: str = "unknown"
    session_id: str = "unknown"
    source_id: str = "unknown"
    duration: float = 0.0
    condition: str = "default"
    reference_words: list[dict[str, Any]] | None = None


def load_manifest(manifest_path: Path) -> tuple[list[ManifestEntry], str]:
    """Load JSONL manifest and return ``(entries, sha256_hex)``."""
    raw = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(raw).hexdigest()
    entries: list[ManifestEntry] = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        entries.append(
            ManifestEntry(
                clip_id=str(obj["clip_id"]),
                audio_path=str(obj["audio_path"]),
                transcript=str(obj["transcript"]),
                speaker_id=str(obj.get("speaker_id", "unknown")),
                session_id=str(obj.get("session_id", "unknown")),
                source_id=str(obj.get("source_id", "unknown")),
                duration=float(obj.get("duration", 0.0)),
                condition=str(obj.get("condition", "default")),
                reference_words=obj.get("reference_words"),
            )
        )
    return entries, manifest_hash


def stratified_sample_and_shuffle(
    entries: list[ManifestEntry],
    target_hours: float = 15.0,
    seed: int = 20261127,
) -> list[ManifestEntry]:
    """Select up to ``target_hours`` via stratified sampling over (source, speaker, condition),
    then shuffle clip execution order only with fixed ``seed``."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[ManifestEntry]] = {}
    for e in entries:
        key = (e.source_id, e.speaker_id, e.condition)
        strata.setdefault(key, []).append(e)

    for bucket in strata.values():
        rng.shuffle(bucket)

    target_sec = target_hours * 3600.0
    total_available_sec = sum(e.duration for e in entries)
    if target_hours <= 0 or total_available_sec <= target_sec:
        selected = list(entries)
    else:
        selected = []
        acc_sec = 0.0
        keys = sorted(strata.keys())
        while acc_sec < target_sec and any(strata[k] for k in keys):
            for k in keys:
                if not strata[k]:
                    continue
                item = strata[k].pop()
                selected.append(item)
                acc_sec += max(item.duration, 0.1)
                if acc_sec >= target_sec:
                    break

    rng.shuffle(selected)
    return selected


def run_benchmark(
    aligner: AlignerModel,
    manifest_path: Path,
    output_dir: Path,
    *,
    target_hours: float = 15.0,
    seed: int = 20261127,
    resume: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run incremental, resumable, reproducible benchmark and emit ``validation/`` artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_clip_path = output_dir / "per_clip_results.jsonl"
    failures_path = output_dir / "failure_cases.jsonl"
    per_word_csv = output_dir / "per_word_results.csv"
    boundary_errors_csv = output_dir / "boundary_errors.csv"
    worst_csv = output_dir / "worst_examples.csv"
    metrics_json_path = output_dir / "metrics.json"
    run_meta_path = output_dir / "run_metadata.json"
    report_md_path = output_dir / "validation_report.md"

    entries, manifest_hash = load_manifest(manifest_path)
    selected = stratified_sample_and_shuffle(entries, target_hours=target_hours, seed=seed)

    processed_records: dict[str, dict[str, Any]] = {}
    if resume and per_clip_path.exists():
        for line in per_clip_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            processed_records[str(rec["clip_id"])] = rec

    tracemalloc.start()
    t_wall_start = time.perf_counter()

    mode_clip = "a" if (resume and per_clip_path.exists()) else "w"
    mode_fail = "a" if (resume and failures_path.exists()) else "w"

    with (
        per_clip_path.open(mode_clip, encoding="utf-8") as f_clip,
        failures_path.open(mode_fail, encoding="utf-8") as f_fail,
    ):
        for entry in selected:
            if entry.clip_id in processed_records:
                continue

            t0 = time.perf_counter()
            wav_p = Path(entry.audio_path)
            if not wav_p.is_absolute():
                wav_p = (manifest_path.parent / wav_p).resolve()

            try:
                al = aligner.align(
                    wav_p,
                    Transcript(text=entry.transcript, clip_id=entry.clip_id),
                )
            except Exception as exc:
                al = Alignment(
                    start=0.0,
                    end=0.0,
                    words=[],
                    status="failed",
                    reason=f"unhandled_exception: {exc}",
                )
            elapsed = time.perf_counter() - t0

            rec = {
                "clip_id": entry.clip_id,
                "audio_path": str(wav_p),
                "speaker_id": entry.speaker_id,
                "session_id": entry.session_id,
                "source_id": entry.source_id,
                "condition": entry.condition,
                "duration": entry.duration,
                "status": al.status,
                "method": al.method,
                "reason": al.reason,
                "score": al.score,
                "total_words": al.total_words,
                "supported_words": al.supported_words,
                "oov_words": al.oov_words,
                "oov_chars": al.oov_chars,
                "elapsed_sec": round(elapsed, 4),
                "words": [asdict(w) for w in al.words],
            }
            processed_records[entry.clip_id] = rec
            f_clip.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_clip.flush()

            if al.status != "ok":
                f_fail.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_fail.flush()

    wall_elapsed = max(time.perf_counter() - t_wall_start, 1e-6)
    _, tracemalloc_delta_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_rss_bytes = _get_process_peak_rss_bytes()
    peak_vram_bytes = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )

    # Aggregate evaluation across all selected clips
    eval_inputs: list[ClipEvaluationInput] = []
    word_rows: list[list[Any]] = []
    err_rows: list[list[Any]] = []
    worst_rows: list[tuple[float, list[Any]]] = []

    total_sec = 0.0
    ok_sec = 0.0
    partial_sec = 0.0
    failed_sec = 0.0

    for entry in selected:
        rec = processed_records[entry.clip_id]
        dur = float(rec["duration"])
        total_sec += dur
        if rec["status"] == "ok":
            ok_sec += dur
        elif rec["status"] == "partial":
            partial_sec += dur
        else:
            failed_sec += dur

        words = [
            WordSpan(
                word=w["word"],
                start=float(w["start"]),
                end=float(w["end"]),
                score=w.get("score"),
                original_index=w.get("original_index"),
                status=w.get("status", "ok"),
            )
            for w in rec["words"]
        ]
        al = Alignment(
            start=words[0].start if words else 0.0,
            end=words[-1].end if words else 0.0,
            words=words,
            status=rec["status"],
            method=rec["method"],
            score=rec.get("score"),
            oov_words=rec.get("oov_words", []),
            oov_chars=rec.get("oov_chars", {}),
            reason=rec.get("reason"),
            total_words=rec.get("total_words", len(words)),
            supported_words=rec.get("supported_words", len(words)),
        )

        refs = None
        if entry.reference_words:
            refs = [
                ReferenceWord(
                    word=str(rw["word"]),
                    start=float(rw["start"]),
                    end=float(rw["end"]),
                    original_index=int(rw.get("original_index", idx)),
                )
                for idx, rw in enumerate(entry.reference_words)
            ]

        eval_inputs.append(
            ClipEvaluationInput(
                clip_id=entry.clip_id,
                speaker_id=entry.speaker_id,
                session_id=entry.session_id,
                duration=dur,
                alignment=al,
                reference_words=refs,
                condition=entry.condition,
            )
        )

        for w in words:
            word_rows.append(
                [
                    entry.clip_id,
                    entry.speaker_id,
                    w.original_index,
                    w.word,
                    w.start,
                    w.end,
                    round(w.end - w.start, 4),
                    w.score,
                    w.status,
                ]
            )
        if refs:
            ref_map = {r.original_index: r for r in refs}
            for w in words:
                r = ref_map.get(w.original_index if w.original_index is not None else -1)
                if r and r.word == w.word:
                    se = (w.start - r.start) * 1000.0
                    ee = (w.end - r.end) * 1000.0
                    row = [
                        entry.clip_id,
                        entry.speaker_id,
                        entry.condition,
                        w.original_index,
                        w.word,
                        r.start,
                        r.end,
                        w.start,
                        w.end,
                        round(se, 2),
                        round(ee, 2),
                    ]
                    err_rows.append(row)
                    worst_rows.append((max(abs(se), abs(ee)), row))

    with per_word_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["clip_id", "speaker_id", "original_index", "word", "start", "end", "duration", "score", "status"]
        )
        writer.writerows(word_rows)

    with boundary_errors_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "clip_id", "speaker_id", "condition", "original_index", "word",
                "ref_start", "ref_end", "pred_start", "pred_end", "start_error_ms", "end_error_ms",
            ]
        )
        writer.writerows(err_rows)

    worst_rows.sort(key=lambda x: x[0], reverse=True)
    with worst_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "clip_id", "speaker_id", "condition", "original_index", "word",
                "ref_start", "ref_end", "pred_start", "pred_end", "start_error_ms", "end_error_ms",
            ]
        )
        writer.writerows([r[1] for r in worst_rows[:100]])

    report = evaluate_alignments(eval_inputs)
    total_hours = total_sec / 3600.0
    metrics_payload = {
        "audio_hours": {
            "total": round(total_hours, 4),
            "successful": round(ok_sec / 3600.0, 4),
            "partial": round(partial_sec / 3600.0, 4),
            "failed": round(failed_sec / 3600.0, 4),
        },
        "throughput": {
            "wall_sec": round(wall_elapsed, 3),
            "clips_per_sec": round(len(selected) / wall_elapsed, 3),
            "audio_hours_per_wall_hour": round(total_sec / wall_elapsed, 3),
            "peak_process_rss_mb": round(peak_rss_bytes / (1024 * 1024), 2),
            "tracemalloc_delta_mb": round(tracemalloc_delta_bytes / (1024 * 1024), 2),
            "peak_vram_mb": round(peak_vram_bytes / (1024 * 1024), 2),
        },
        "operational": asdict(report.operational),
        "start_stats": asdict(report.start_stats) if report.start_stats else None,
        "end_stats": asdict(report.end_stats) if report.end_stats else None,
        "first_word_start_stats": (
            asdict(report.first_word_start_stats) if report.first_word_start_stats else None
        ),
        "final_word_end_stats": (
            asdict(report.final_word_end_stats) if report.final_word_end_stats else None
        ),
        "tolerance_f1": {str(int(k)): asdict(v) for k, v in report.tolerance_f1.items()},
        "speaker_macro_start_mae_ms": report.speaker_macro_start_mae_ms,
        "speaker_macro_end_mae_ms": report.speaker_macro_end_mae_ms,
        "bootstrap_cis": [asdict(ci) for ci in report.bootstrap_cis],
    }
    metrics_json_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    run_meta = {
        "seed": seed,
        "target_hours": target_hours,
        "selected_clips": len(selected),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "torch_version": torch.__version__,
        "extra": extra_metadata or {},
    }
    run_meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    summary_lines = [
        "# Validation Report",
        "",
        f"- **Manifest SHA-256**: `{manifest_hash}`",
        f"- **Seed**: `{seed}`",
        f"- **Selected clips**: {len(selected)} ({total_hours:.4f} audio hours)",
        f"- **Success / Partial / Failed**: {report.operational.ok_clips} / {report.operational.partial_clips} / {report.operational.failed_clips}",
        f"- **OOV word rate**: {report.operational.oov_rate:.4%}",
        f"- **Invalid / Zero / Overlap / Non-monotonic**: "
        f"{report.operational.invalid_timestamp_count} / {report.operational.zero_duration_count} / "
        f"{report.operational.overlap_count} / {report.operational.monotonicity_violations}",
        f"- **Throughput**: {metrics_payload['throughput']['clips_per_sec']} clips/s "
        f"({metrics_payload['throughput']['audio_hours_per_wall_hour']}x real-time)",
    ]
    if report.start_stats and report.end_stats:
        summary_lines.extend(
            [
                "",
                "## Boundary Accuracy",
                f"- **Start MAE / P90 / Bias**: {report.start_stats.mae_ms:.1f} ms / "
                f"{report.start_stats.p90_ms:.1f} ms / {report.start_stats.signed_bias_ms:+.1f} ms",
                f"- **End MAE / P90 / Bias**: {report.end_stats.mae_ms:.1f} ms / "
                f"{report.end_stats.p90_ms:.1f} ms / {report.end_stats.signed_bias_ms:+.1f} ms",
            ]
        )
    report_md_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return metrics_payload
