from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.aligner.normalization import normalize_for_alignment  # noqa: E402
from src.aligner.vakyansh import VakyanshAligner  # noqa: E402
from src.evaluation.metrics import _check_structural_validity  # noqa: E402
from src.schema import Transcript, WordSpan  # noqa: E402
from validation_common import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    mean,
    peak_process_rss_bytes,
    percentile,
    process_rss_bytes,
    read_csv_dicts,
    read_jsonl,
    sha256_file,
    utc_now,
    write_csv,
)

DATASET_ID = "team2-2-59/sarvam-midterm-dataset"
MODEL_ID = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"
CONFIG = {
    "aligner_implementation": "src.aligner.vakyansh.VakyanshAligner",
    "production_batch_runner": "tools/align_ai4bharat_h100.py",
    "model_id": MODEL_ID,
    "blank_id_override": None,
    "edge_mode": "none",
    "boundary_mode": "final_vad",
    "frame_map_mode": "stride",
    "backend": "auto",
    "aligner_sample_rate_hz": 16000,
    "audio_preprocessing": "src.preprocessing.load_audio (soundfile decode, stereo mean, torchaudio resample)",
    "reference_policy": "no independent human word timestamps; dataset hi_words never used as reference",
    "chunk_policy": "whole original clips, one recording per align() call",
}


class InstrumentedVakyanshAligner(VakyanshAligner):
    """Validation-only instrumentation; alignment logic is inherited unchanged."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_emission_frames: int | None = None

    def _get_emission(self, audio: torch.Tensor) -> torch.Tensor:
        emission = super()._get_emission(audio)
        self.last_emission_frames = int(emission.shape[1])
        return emission


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def estimate_edge_silence(path: Path, duration: float) -> tuple[float, float]:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if arr.size == 0:
            return duration, 0.0
        hop = int(round(0.01 * sr))
        win = int(round(0.025 * sr))
        if hop <= 0 or win <= 0 or arr.size < win:
            return duration, 0.0
        n = 1 + (arr.size - win) // hop
        rms = np.array(
            [math.sqrt(float(np.mean(arr[i * hop : i * hop + win] ** 2))) for i in range(n)],
            dtype=np.float64,
        )
        noise = float(np.percentile(rms, 10))
        peak = float(np.percentile(rms, 95))
        thr = max(noise * 3.0, 0.015 * peak, 1e-4)
        voiced = np.where(rms > thr)[0]
        if voiced.size == 0:
            return duration, 0.0
        leading = float(voiced[0]) * 0.01
        trailing = max(0.0, duration - (float(voiced[-1]) + 1) * 0.01 - 0.0125)
        return leading, trailing
    except Exception:  # noqa: BLE001
        return float("nan"), float("nan")


def target_token_count(aligner: InstrumentedVakyanshAligner, transcript: str) -> tuple[int, int, int, int, int]:
    processor = aligner._processor
    if processor is None:
        return 0, 0, 0, 0, 0
    vocab = processor.tokenizer.get_vocab()
    unk_id = int(getattr(processor.tokenizer, "unk_token_id", 3) or 3)
    norm = normalize_for_alignment(transcript, vocab=vocab, unk_token_id=unk_id)
    supported = norm.supported_words
    sep_id = vocab.get("|")
    target_len = sum(len(w.token_ids) for w in supported) + max(0, len(supported) - 1)
    return (
        target_len,
        len(norm.words),
        len(supported),
        len(norm.oov_words),
        len(norm.spoken_words),
    )


def build_freeze(
    aligner: InstrumentedVakyanshAligner,
    args: argparse.Namespace,
    manifest_paths: dict[str, Path],
    dataset_revision: str,
    model_revision: str,
) -> dict[str, Any]:
    if aligner.blank_id != 0:
        raise RuntimeError(f"Blank calibration did not produce blank_id=0: {aligner.blank_id}")
    cal = aligner.calibration
    if cal is None:
        raise RuntimeError("Blank calibration result unavailable; refusing to freeze configuration")
    processor = aligner._processor
    model = aligner._model
    assert processor is not None and model is not None
    vocab = processor.tokenizer.get_vocab()
    freeze = {
        **CONFIG,
        "run_id": args.run_id,
        "device": args.device,
        "torch_num_threads": int(torch.get_num_threads()),
        "dataset_repo": DATASET_ID,
        "dataset_revision": dataset_revision,
        "model_revision": model_revision,
        "tokenizer_revision": model_revision,
        "effective_blank_id": int(aligner.blank_id),
        "blank_token": cal.blank_token,
        "blank_calibration": asdict(cal),
        "model_architecture": type(model).__name__,
        "model_config": {
            "vocab_size": int(getattr(model.config, "vocab_size", 0)),
            "conv_stride": list(getattr(model.config, "conv_stride", [])),
            "conv_kernel": list(getattr(model.config, "conv_kernel", [])),
            "feat_extract_norm": str(getattr(model.config, "feat_extract_norm", "")),
        },
        "tokenizer": {
            "pad_token_id": getattr(processor.tokenizer, "pad_token_id", None),
            "bos_token_id": getattr(processor.tokenizer, "bos_token_id", None),
            "unk_token_id": getattr(processor.tokenizer, "unk_token_id", None),
            "word_delimiter_token": getattr(processor.tokenizer, "word_delimiter_token", None),
            "id_0_token": next((k for k, v in vocab.items() if v == 0), None),
        },
        "frame_stride_seconds": float(aligner.frame_stride_sec),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchaudio": __import__("torchaudio").__version__,
            "transformers": __import__("transformers").__version__,
            "soundfile": __import__("soundfile").__version__,
            "numpy": np.__version__,
        },
        "git_commit": _git_commit(),
        "manifest_paths": {k: str(v) for k, v in manifest_paths.items()},
        "manifest_sha256": {k: sha256_file(v) for k, v in manifest_paths.items()},
        "human_gold_status": "not_available",
        "frozen_at_utc": utc_now(),
        "status": "frozen_before_alignment",
    }
    return freeze


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def freeze_hash(freeze: dict[str, Any]) -> str:
    import hashlib

    stable = {k: v for k, v in freeze.items() if k not in {"frozen_at_utc", "status", "manifest_paths", "manifest_sha256"}}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_aligner(args: argparse.Namespace) -> InstrumentedVakyanshAligner:
    aligner = InstrumentedVakyanshAligner(
        model_id=MODEL_ID,
        blank_id=None,
        edge_mode="none",
        boundary_mode=args.boundary_mode,
        frame_map_mode="stride",
        backend="auto",
    )
    aligner.load(args.device)
    return aligner


def process_one(
    aligner: InstrumentedVakyanshAligner,
    row: dict[str, Any],
    audio_local: Path,
    token: str,
    selection_index: int,
    run_id: str,
) -> dict[str, Any]:
    transcript = str(row["transcript"])
    clip_id = str(row["clip_id"])
    duration = float(row["duration"])
    started = time.perf_counter()
    proc = psutil.Process(os.getpid())
    cpu_before = proc.cpu_percent(None)

    emitted_frames: int | None = None
    target_len = original_words = supported_words = oov_words = spoken_words = 0
    try:
        audio_local = download_audio(str(row["audio_path"]), token, audio_local.parent)
        target_len, original_words, supported_words, oov_words, spoken_words = target_token_count(aligner, transcript)
        aligner.last_emission_frames = None
        alignment = aligner.align(audio_local, Transcript(text=transcript, clip_id=clip_id))
        emitted_frames = aligner.last_emission_frames
        reason = alignment.reason
    except Exception as exc:  # noqa: BLE001
        alignment = None
        reason = f"validation_exception: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    elapsed = time.perf_counter() - started
    cpu_after = proc.cpu_percent(None)
    words: list[dict[str, Any]] = []
    if alignment is not None:
        words = [
            {
                "word_index": i,
                "original_index": w.original_index if w.original_index is not None else i,
                "word": w.word,
                "start": float(w.start),
                "end": float(w.end),
                "duration": round(float(w.end) - float(w.start), 6),
                "score": w.score,
                "status": w.status,
            }
            for i, w in enumerate(alignment.words)
        ]

    word_objects = [
        WordSpan(
            word=str(w["word"]),
            start=float(w["start"]),
            end=float(w["end"]),
            score=w.get("score"),
            original_index=w.get("original_index"),
            status=w.get("status", "ok"),
        )
        for w in words
    ]
    structural = _check_structural_validity(word_objects, duration)
    indices = [w["original_index"] for w in words]
    gaps = [words[i]["start"] - words[i - 1]["end"] for i in range(1, len(words))]
    durations = [w["duration"] for w in words]
    leading_sil, trailing_sil = estimate_edge_silence(audio_local, duration)
    if alignment is not None:
        status = alignment.status
        score_total = alignment.score
        failed_words = list(alignment.failed_words or [])
        oov_chars = {str(k): v for k, v in (alignment.oov_chars or {}).items()}
    else:
        status = "failed"
        score_total = None
        failed_words = list(range(original_words))
        oov_chars = {}

    word_scores = [float(w["score"]) for w in words if w.get("score") is not None]
    first = words[0] if words else None
    final = words[-1] if words else None
    record: dict[str, Any] = {
        "run_id": run_id,
        "selection_index": selection_index,
        "clip_id": clip_id,
        "audio_path_hf": str(row["audio_path"]),
        "audio_path_local": str(audio_local),
        "transcript": transcript,
        "speaker_id": str(row.get("speaker_id", "unknown")),
        "session_id": str(row.get("session_id", "unknown")),
        "source_id": str(row.get("source_id", "unknown")),
        "source_corpus": str(row.get("source_corpus", "")),
        "synthetic": as_bool(row.get("synthetic", False)),
        "duration": duration,
        "status": status,
        "method": alignment.method if alignment is not None else "ctc_final_vad",
        "reason": reason,
        "total_original_words": original_words or len(transcript.split()),
        "aligned_words": len(words),
        "supported_words_total": supported_words,
        "oov_words_total": oov_words,
        "spoken_words_total": spoken_words,
        "failed_words": failed_words,
        "oov_chars": oov_chars,
        "word_coverage_full": (len(words) / (original_words or len(transcript.split()))) if (original_words or len(transcript.split())) else 0.0,
        "word_coverage_supported": (len(words) / supported_words) if supported_words else 0.0,
        "ctc": {
            "total_score": score_total,
            "mean_token_score": mean(word_scores),
            "min_token_score": min(word_scores) if word_scores else None,
            "target_tokens": target_len,
            "aligned_tokens": target_len if alignment is not None else 0,
            "blank_id": aligner.blank_id,
            "emission_frames": emitted_frames,
            "frame_stride_seconds": aligner.frame_stride_sec,
        },
        "structural": {
            **structural,
            "invalid_timestamp_rate": (structural["invalid"] / len(words)) if words else 0.0,
            "zero_duration_rate": (structural["zero_dur"] / len(words)) if words else 0.0,
            "out_of_range_rate": (structural["out_of_range"] / len(words)) if words else 0.0,
            "overlap_rate": (structural["overlap"] / max(1, len(words) - 1)),
            "non_monotonic_rate": (structural["non_monotonic"] / max(1, len(words) - 1)),
            "duplicate_original_indices": len(indices) - len(set(indices)),
            "index_mapping_ok": indices == sorted(indices) and all(0 <= i < (original_words or len(transcript.split())) for i in indices),
            "missing_words": max(0, (original_words or len(transcript.split())) - len(words) - len(failed_words)),
        },
        "duration_diagnostics": {
            "short_words_lt_50ms": sum(1 for d in durations if d < 0.05),
            "long_words_gt_2s": sum(1 for d in durations if d > 2.0),
            "zero_words_le_1ms": sum(1 for d in durations if d <= 0.001),
            "repeated_identical_timestamps": sum(
                1
                for i in range(1, len(words))
                if words[i]["start"] == words[i - 1]["start"] and words[i]["end"] == words[i - 1]["end"]
            ),
            "min_word_duration": min(durations) if durations else None,
            "median_word_duration": float(np.median(durations)) if durations else None,
            "max_word_duration": max(durations) if durations else None,
        },
        "edge_diagnostics": {
            "first_word_start": first["start"] if first else None,
            "first_word_end": first["end"] if first else None,
            "final_word_start": final["start"] if final else None,
            "final_word_end": final["end"] if final else None,
            "leading_silence_estimate_s": leading_sil,
            "trailing_silence_estimate_s": trailing_sil,
            "first_word_start_at_zero": bool(first and first["start"] <= 0.02),
            "final_word_end_pinned": bool(final and final["end"] >= duration - 0.05),
        },
        "adjacent_diagnostics": {
            "mean_gap_s": mean(gaps),
            "p90_gap_s": percentile(gaps, 90),
            "max_gap_s": max(gaps) if gaps else None,
            "large_gaps_gt_1s": sum(1 for g in gaps if g > 1.0),
            "overlap_count": sum(1 for g in gaps if g < -1e-4),
        },
        "elapsed_sec": round(elapsed, 6),
        "cpu_percent_during_clip": round(float(cpu_after), 2),
        "rss_mb_at_clip_end": round(process_rss_bytes() / (1024 * 1024), 2),
        "reference_words": None,
        "human_gold_available": False,
        "words": words,
    }
    return record


def download_audio(hf_path: str, token: str, local_dir: Path) -> Path:
    last_error: Exception | None = None
    for attempt in range(8):
        try:
            return Path(
                hf_hub_download(
                    DATASET_ID,
                    hf_path,
                    repo_type="dataset",
                    token=token,
                    local_dir=str(local_dir),
                )
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            text = str(exc)
            throttled = "429" in text or "Too Many Requests" in text.lower()
            if not throttled and attempt >= 2:
                raise
            backoff = min(60.0, 5.0 * (2 ** attempt)) * (0.8 + 0.4 * random.random())
            time.sleep(backoff)
    assert last_error is not None
    raise last_error


def append_word_rows(csv_path: Path, record: dict[str, Any]) -> None:
    is_new = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(
                [
                    "clip_id", "selection_index", "word_index", "original_index", "word",
                    "start", "end", "duration", "score", "status", "alignment_status", "reference_available",
                ]
            )
        for w in record["words"]:
            writer.writerow(
                [
                    record["clip_id"], record["selection_index"], w["word_index"], w["original_index"],
                    w["word"], w["start"], w["end"], w["duration"], w["score"], w["status"],
                    record["status"], False,
                ]
            )
        f.flush()
        os.fsync(f.fileno())


def collect_runtime_metrics(
    records: list[dict[str, Any]], wall_sec: float, started_at: float
) -> dict[str, Any]:
    elapsed_values = [float(r["elapsed_sec"]) for r in records]
    cpu_values = [float(r["cpu_percent_during_clip"]) for r in records if r.get("cpu_percent_during_clip") is not None]
    total_audio_sec = sum(float(r["duration"]) for r in records)
    peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    return {
        "wall_sec": round(wall_sec, 3),
        "clips_processed_this_invocation": len(records),
        "clips_per_sec": round(len(records) / max(wall_sec, 1e-6), 6),
        "audio_seconds_processed": round(total_audio_sec, 3),
        "audio_seconds_per_wall_second": round(total_audio_sec / max(wall_sec, 1e-6), 6),
        "audio_hours_per_wall_hour": round(total_audio_sec / max(wall_sec, 1e-6), 6),
        "mean_clip_sec": mean(elapsed_values),
        "p50_clip_sec": percentile(elapsed_values, 50),
        "p90_clip_sec": percentile(elapsed_values, 90),
        "mean_cpu_percent": mean(cpu_values),
        "peak_process_rss_mb": round(peak_process_rss_bytes() / (1024 * 1024), 2),
        "current_process_rss_mb": round(process_rss_bytes() / (1024 * 1024), 2),
        "peak_vram_mb": round(peak_vram / (1024 * 1024), 2) if peak_vram else 0.0,
        "gpu_utilization": (
            "not_sampled_cuda_available" if torch.cuda.is_available() else "not_applicable_cpu_only"
        ),
    }


def run(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    out_dir: Path,
    freeze: dict[str, Any],
    aligner: InstrumentedVakyanshAligner,
) -> dict[str, Any]:
    token = os.environ["HF_TOKEN"]
    per_clip_path = out_dir / "per_clip_results.jsonl"
    failures_path = out_dir / "failure_cases.jsonl"
    words_path = out_dir / "per_word_results.csv"
    done = {str(r["clip_id"]): r for r in read_jsonl(per_clip_path)}
    csv_done = {str(r["clip_id"]) for r in read_csv_dicts(words_path)}
    failure_done = {str(r["clip_id"]) for r in read_jsonl(failures_path)}

    started_wall = time.perf_counter()
    started_at = utc_now()
    if freeze is not None:
        atomic_write_json(out_dir / "run_metadata.json", {**freeze, "status": "running", "alignment_started_utc": started_at})

    actual_freeze_hash = freeze_hash(freeze)
    expected = out_dir / "config_frozen.json"
    if expected.exists():
        old = json.loads(expected.read_text(encoding="utf-8"))
        if old.get("config_hash") != actual_freeze_hash:
            raise RuntimeError("Frozen configuration changed on resume; refusing to continue")
    else:
        atomic_write_json(expected, {"config_hash": actual_freeze_hash, **freeze})

    newly_processed: list[dict[str, Any]] = []
    skipped = 0
    audio_root = out_dir / "_audio"
    audio_root.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for row in rows:
            clip_id = str(row["clip_id"])
            if clip_id in done:
                skipped += 1
                continue
            clip_started = time.perf_counter()
            try:
                record = process_one(
                    aligner,
                    row,
                    audio_root / clip_id / "audio.wav",
                    token,
                    int(row["selection_index"]),
                    args.run_id,
                )
            except Exception as exc:  # noqa: BLE001
                elapsed = time.perf_counter() - clip_started
                record = {
                    "run_id": args.run_id,
                    "selection_index": int(row.get("selection_index", -1)),
                    "clip_id": clip_id,
                    "audio_path_hf": str(row["audio_path"]),
                    "audio_path_local": "",
                    "transcript": str(row["transcript"]),
                    "speaker_id": str(row.get("speaker_id", "unknown")),
                    "session_id": str(row.get("session_id", "unknown")),
                    "source_id": str(row.get("source_id", "unknown")),
                    "source_corpus": str(row.get("source_corpus", "")),
                    "synthetic": as_bool(row.get("synthetic", False)),
                    "duration": float(row["duration"]),
                    "status": "failed",
                    "method": "ctc_final_vad",
                    "reason": f"outer_validation_exception: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                    "failed_words": list(range(len(str(row["transcript"]).split()))),
                    "aligned_words": 0,
                    "total_original_words": len(str(row["transcript"]).split()),
                    "supported_words_total": 0,
                    "oov_words_total": 0,
                    "ctc": {"total_score": None, "blank_id": aligner.blank_id},
                    "structural": {
                        "invalid": 0,
                        "zero_dur": 0,
                        "neg_dur": 0,
                        "overlap": 0,
                        "out_of_range": 0,
                        "non_monotonic": 0,
                    },
                    "edge_diagnostics": {},
                    "elapsed_sec": round(elapsed, 6),
                    "cpu_percent_during_clip": 0.0,
                    "rss_mb_at_clip_end": round(process_rss_bytes() / (1024 * 1024), 2),
                    "reference_words": None,
                    "human_gold_available": False,
                    "words": [],
                }
            if clip_id not in csv_done:
                append_word_rows(words_path, record)
                if record["words"]:
                    csv_done.add(clip_id)
            if record["status"] != "ok" and clip_id not in failure_done:
                append_jsonl(failures_path, record)
                failure_done.add(clip_id)
            # per_clip_results.jsonl is the resume commit marker and is written last.
            append_jsonl(per_clip_path, record)
            done[clip_id] = record
            newly_processed.append(record)
            if len(newly_processed) % 25 == 0 or len(newly_processed) == len(rows) - skipped:
                print(
                    f"processed={len(newly_processed)} skipped={skipped} "
                    f"ok={sum(1 for r in newly_processed if r['status'] == 'ok')} "
                    f"failed={sum(1 for r in newly_processed if r['status'] != 'ok')}",
                    flush=True,
                )

    wall = time.perf_counter() - started_wall
    runtime = collect_runtime_metrics(newly_processed, wall, started_at)
    runtime.update(
        {
            "selected_clips": len(rows),
            "completed_clips_total": len(done),
            "skipped_already_completed": skipped,
            "completed_at_utc": utc_now(),
            "config_hash": actual_freeze_hash,
        }
    )

    # Preserve cumulative throughput across resume invocations. Per-invocation values
    # remain available, but the reported run-level rate covers all processed clips.
    previous_runtime_path = out_dir / "runtime_metrics.json"
    if previous_runtime_path.exists():
        try:
            previous = json.loads(previous_runtime_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            previous = {}
        if previous.get("config_hash") == actual_freeze_hash:
            cumulative_wall = float(previous.get("cumulative_wall_sec", previous.get("wall_sec", 0.0))) + wall
            cumulative_clips = int(
                previous.get("cumulative_clips_processed", previous.get("clips_processed_this_invocation", 0))
            ) + len(newly_processed)
            cumulative_audio = float(
                previous.get("cumulative_audio_seconds_processed", previous.get("audio_seconds_processed", 0.0))
            ) + float(runtime.get("audio_seconds_processed", 0.0))
            runtime["invocation_wall_sec"] = round(wall, 3)
            runtime["invocation_clips_processed"] = len(newly_processed)
            runtime["cumulative_wall_sec"] = round(cumulative_wall, 3)
            runtime["cumulative_clips_processed"] = cumulative_clips
            runtime["cumulative_audio_seconds_processed"] = round(cumulative_audio, 3)
            runtime["wall_sec"] = round(cumulative_wall, 3)
            runtime["clips_per_sec"] = round(cumulative_clips / max(cumulative_wall, 1e-6), 6)
            runtime["audio_seconds_per_wall_second"] = round(cumulative_audio / max(cumulative_wall, 1e-6), 6)
            runtime["audio_hours_per_wall_hour"] = runtime["audio_seconds_per_wall_second"]
            runtime["completed_clips_total"] = len(done)
    else:
        runtime["invocation_wall_sec"] = round(wall, 3)
        runtime["invocation_clips_processed"] = len(newly_processed)
        runtime["cumulative_wall_sec"] = round(wall, 3)
        runtime["cumulative_clips_processed"] = len(newly_processed)
        runtime["cumulative_audio_seconds_processed"] = float(runtime.get("audio_seconds_processed", 0.0))

    atomic_write_json(previous_runtime_path, runtime)
    return runtime


def make_smoke_rows(inventory_path: Path, sample_path: Path) -> list[dict[str, Any]]:
    inventory = read_csv_dicts(inventory_path)
    sample_ids = {r["clip_id"] for r in read_csv_dicts(sample_path)}
    candidates = [
        r for r in inventory
        if str(r.get("eligible", "")).lower() in {"1", "true", "yes"}
        and r["clip_id"] not in sample_ids
        and 0 < float(r["audio_duration"]) <= 20
    ]
    rng = random.Random(20261128)
    rng.shuffle(candidates)
    rows: list[dict[str, Any]] = []
    for r in candidates[:2]:
        rows.append(
            {
                "selection_index": len(rows),
                "clip_id": r["clip_id"],
                "audio_path": r["audio_path"],
                "transcript": r["transcript"],
                "speaker_id": r["speaker_id"],
                "session_id": r["session_id"],
                "source_id": r["source_id"],
                "source_corpus": r["source_corpus"],
                "synthetic": False,
                "duration": float(r["audio_duration"]),
                "condition": r["source_corpus"],
            }
        )
    rows.append(
        {
            "selection_index": len(rows),
            "clip_id": "SMOKE_MISSING_AUDIO",
            "audio_path": "source_audio/public/__missing__.wav",
            "transcript": "यह परीक्षण के लिए एकLNG अयोग्य शब्द है।",
            "speaker_id": "smoke",
            "session_id": "smoke",
            "source_id": "smoke",
            "source_corpus": "smoke",
            "synthetic": False,
            "duration": 1.0,
            "condition": "smoke",
        }
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sample-manifest", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--boundary-mode",
        default="char",
        choices=["char", "char_vad", "endsep", "endmid", "sep", "mid", "final_vad", "final_posterior"],
        help="Default 'char' (cross-model ablation winner, 2026-11-29).",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be set in the environment")
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.sample_manifest).resolve()
    inventory_path = Path(args.inventory).resolve()
    rows = read_csv_dicts(manifest_path)
    if args.smoke:
        rows = make_smoke_rows(inventory_path, manifest_path)
        atomic_write_text(out_dir / "smoke_manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    if not rows:
        raise RuntimeError(f"No rows in {manifest_path}")

    api = HfApi(token=token)
    dataset_revision = api.dataset_info(DATASET_ID).sha
    model_revision = api.model_info(MODEL_ID).sha
    freeze = {
        **CONFIG,
        "run_id": args.run_id,
        "device": args.device,
        "torch_num_threads": int(torch.get_num_threads()),
        "dataset_repo": DATASET_ID,
        "dataset_revision": dataset_revision,
        "model_revision": model_revision,
        "tokenizer_revision": model_revision,
        "manifest_paths": {"sample_manifest": manifest_path, "inventory": inventory_path},
        "manifest_sha256": {"sample_manifest": sha256_file(manifest_path), "inventory": sha256_file(inventory_path)},
    }
    # Full field calibration/config verification happens after model load; pre-freeze is written
    # by `run()` from the completed freeze object below.

    # Load once solely to complete the freeze, then reuse the same process for alignment.
    aligner = load_aligner(args)
    freeze = build_freeze(aligner, args, freeze["manifest_paths"], dataset_revision, model_revision)
    freeze["smoke"] = bool(args.smoke)
    runtime = run(args, rows, out_dir, freeze, aligner)
    print(json.dumps(runtime, indent=2)[:4000], flush=True)


if __name__ == "__main__":
    main()
