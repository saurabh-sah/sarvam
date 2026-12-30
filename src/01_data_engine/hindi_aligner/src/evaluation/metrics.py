from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from src.schema import Alignment, WordSpan

TOLERANCES_MS = (20.0, 50.0, 100.0, 150.0, 200.0)

# Boundary errors are converted from seconds to milliseconds in floating point;
# an exactly-on-frame boundary can land a few ULPs above the integer tolerance
# (e.g. 20.000000000000018 ms at tau=20 ms). Compare with a sub-microsecond
# epsilon so exact frame boundaries are not miscounted as misses.
TOLERANCE_EPSILON_MS = 1e-6


@dataclass(frozen=True)
class ReferenceWord:
    """Ground-truth reference word boundary."""

    word: str
    start: float
    end: float
    original_index: int


@dataclass(frozen=True)
class ClipEvaluationInput:
    """Paired prediction and optional reference for one clip."""

    clip_id: str
    speaker_id: str
    session_id: str
    duration: float
    alignment: Alignment
    reference_words: list[ReferenceWord] | None = None
    condition: str = "default"


@dataclass
class BoundaryStats:
    """Summary statistics for a set of signed boundary errors in milliseconds."""

    count: int
    mae_ms: float
    median_ae_ms: float
    signed_bias_ms: float
    p90_ms: float
    p95_ms: float


@dataclass
class BoundaryMatchSummary:
    """Identity-aware tolerance precision/recall/F1 at a given threshold."""

    tolerance_ms: float
    matched: int
    total_pred: int
    total_ref: int
    precision: float
    recall: float
    f1: float


@dataclass
class OperationalStats:
    """Operational & structural validity metrics across all clips."""

    total_clips: int
    ok_clips: int
    partial_clips: int
    failed_clips: int
    total_ref_words: int
    total_pred_words: int
    missing_words: int
    extra_words: int
    word_coverage: float
    oov_word_count: int
    oov_rate: float
    failure_rate: float
    invalid_timestamp_count: int
    invalid_timestamp_rate: float
    zero_duration_count: int
    negative_duration_count: int
    overlap_count: int
    out_of_range_count: int
    monotonicity_violations: int


@dataclass
class BootstrapCI:
    """Speaker/session-grouped bootstrap confidence interval."""

    metric: str
    mean: float
    ci_low: float
    ci_high: float
    n_groups: int


@dataclass
class EvaluationReport:
    """Complete evaluation report (corpus-micro, speaker-macro, and operational)."""

    operational: OperationalStats
    start_stats: BoundaryStats | None
    end_stats: BoundaryStats | None
    first_word_start_stats: BoundaryStats | None
    final_word_end_stats: BoundaryStats | None
    tolerance_f1: dict[float, BoundaryMatchSummary] = field(default_factory=dict)
    speaker_macro_start_mae_ms: float | None = None
    speaker_macro_end_mae_ms: float | None = None
    bootstrap_cis: list[BootstrapCI] = field(default_factory=list)
    per_speaker: dict[str, dict[str, float]] = field(default_factory=dict)
    per_condition: dict[str, dict[str, float]] = field(default_factory=dict)


def _compute_boundary_stats(errors_ms: Sequence[float]) -> BoundaryStats | None:
    if not errors_ms:
        return None
    arr = np.asarray(errors_ms, dtype=np.float64)
    abs_arr = np.abs(arr)
    return BoundaryStats(
        count=int(arr.size),
        mae_ms=float(abs_arr.mean()),
        median_ae_ms=float(np.median(abs_arr)),
        signed_bias_ms=float(arr.mean()),
        p90_ms=float(np.percentile(abs_arr, 90)),
        p95_ms=float(np.percentile(abs_arr, 95)),
    )


def _check_structural_validity(
    words: list[WordSpan],
    duration: float,
    eps: float = 1e-3,
) -> dict[str, int]:
    invalid = 0
    zero_dur = 0
    neg_dur = 0
    overlap = 0
    out_of_range = 0
    non_monotonic = 0

    for i, w in enumerate(words):
        bad = False
        if not (math.isfinite(w.start) and math.isfinite(w.end)):
            invalid += 1
            continue
        dur = w.end - w.start
        if dur < -1e-9:
            neg_dur += 1
            bad = True
        elif dur <= 1e-9:
            zero_dur += 1
            bad = True
        if w.start < -eps or w.end > duration + eps:
            out_of_range += 1
            bad = True
        if i > 0:
            prev = words[i - 1]
            if w.start < prev.start - 1e-9:
                non_monotonic += 1
                bad = True
            if w.start < prev.end - 1e-4:
                overlap += 1
                bad = True
        if bad:
            invalid += 1

    return {
        "invalid": invalid,
        "zero_dur": zero_dur,
        "neg_dur": neg_dur,
        "overlap": overlap,
        "out_of_range": out_of_range,
        "non_monotonic": non_monotonic,
    }


def _speaker_bootstrap_ci(
    grouped_values: dict[str, list[float]],
    metric_name: str,
    n_boot: int = 1000,
    seed: int = 20261127,
) -> BootstrapCI | None:
    groups = [np.asarray(v, dtype=np.float64) for v in grouped_values.values() if v]
    if len(groups) < 2:
        # Not enough independent speaker/session groups to estimate a bootstrap CI
        return None

    rng = np.random.default_rng(seed)
    n_g = len(groups)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        sampled = np.concatenate([groups[i] for i in idx])
        boot_means[b] = float(sampled.mean())

    obs = float(np.concatenate(groups).mean())
    return BootstrapCI(
        metric=metric_name,
        mean=obs,
        ci_low=float(np.percentile(boot_means, 2.5)),
        ci_high=float(np.percentile(boot_means, 97.5)),
        n_groups=n_g,
    )


def evaluate_alignments(
    clips: Sequence[ClipEvaluationInput],
    tolerances_ms: Sequence[float] = TOLERANCES_MS,
) -> EvaluationReport:
    """Compute corpus-micro, speaker-macro, and operational metrics with identity-aware matching."""
    ok_clips = sum(1 for c in clips if c.alignment.status == "ok")
    partial_clips = sum(1 for c in clips if c.alignment.status == "partial")
    failed_clips = sum(1 for c in clips if c.alignment.status == "failed")

    total_pred_words = 0
    total_ref_words = 0
    missing_words = 0
    extra_words = 0
    oov_word_count = 0
    total_spoken_words = 0

    struct_totals = {
        "invalid": 0,
        "zero_dur": 0,
        "neg_dur": 0,
        "overlap": 0,
        "out_of_range": 0,
        "non_monotonic": 0,
    }

    start_errors: list[float] = []
    end_errors: list[float] = []
    first_start_errors: list[float] = []
    final_end_errors: list[float] = []

    speaker_start_abs: dict[str, list[float]] = {}
    speaker_end_abs: dict[str, list[float]] = {}
    cond_start_abs: dict[str, list[float]] = {}
    cond_end_abs: dict[str, list[float]] = {}

    # Identity-aware matched pairs: (abs_start_err_ms, abs_end_err_ms)
    matched_abs_errors: list[float] = []
    total_pred_boundaries = 0
    total_ref_boundaries = 0

    for c in clips:
        al = c.alignment
        total_pred_words += len(al.words)
        oov_word_count += len(al.oov_words)
        total_spoken_words += max(al.total_words, len(al.words) + len(al.oov_words))

        st = _check_structural_validity(al.words, c.duration)
        for k, v in st.items():
            struct_totals[k] += v

        if c.reference_words is None:
            continue

        refs = c.reference_words
        total_ref_words += len(refs)
        total_ref_boundaries += 2 * len(refs)
        total_pred_boundaries += 2 * len(al.words)

        # Identity-aware matching by (original_index, word)
        ref_by_idx: dict[int, ReferenceWord] = {r.original_index: r for r in refs}
        pred_by_idx: dict[int, WordSpan] = {}
        for pos, pw in enumerate(al.words):
            idx = pw.original_index if pw.original_index is not None else pos
            pred_by_idx[idx] = pw

        for r_idx, ref_w in ref_by_idx.items():
            pred_w = pred_by_idx.get(r_idx)
            if pred_w is None or pred_w.word != ref_w.word:
                missing_words += 1
                continue

            se_ms = (pred_w.start - ref_w.start) * 1000.0
            ee_ms = (pred_w.end - ref_w.end) * 1000.0
            start_errors.append(se_ms)
            end_errors.append(ee_ms)
            matched_abs_errors.append(abs(se_ms))
            matched_abs_errors.append(abs(ee_ms))

            if r_idx == refs[0].original_index:
                first_start_errors.append(se_ms)
            if r_idx == refs[-1].original_index:
                final_end_errors.append(ee_ms)

            speaker_start_abs.setdefault(c.speaker_id, []).append(abs(se_ms))
            speaker_end_abs.setdefault(c.speaker_id, []).append(abs(ee_ms))
            cond_start_abs.setdefault(c.condition, []).append(abs(se_ms))
            cond_end_abs.setdefault(c.condition, []).append(abs(ee_ms))

        for p_idx, pw in pred_by_idx.items():
            ref_w = ref_by_idx.get(p_idx)
            if ref_w is None or ref_w.word != pw.word:
                extra_words += 1

    # Tolerance F1 across all matched boundaries (with 1e-6 ms float epsilon)
    tolerance_f1: dict[float, BoundaryMatchSummary] = {}
    for tau in tolerances_ms:
        matched = sum(1 for e in matched_abs_errors if e <= tau + 1e-6)
        prec = matched / total_pred_boundaries if total_pred_boundaries > 0 else 0.0
        rec = matched / total_ref_boundaries if total_ref_boundaries > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        tolerance_f1[tau] = BoundaryMatchSummary(
            tolerance_ms=tau,
            matched=matched,
            total_pred=total_pred_boundaries,
            total_ref=total_ref_boundaries,
            precision=prec,
            recall=rec,
            f1=f1,
        )

    n_clips = len(clips)
    coverage = (
        (total_ref_words - missing_words) / total_ref_words
        if total_ref_words > 0
        else (total_pred_words / total_spoken_words if total_spoken_words > 0 else 0.0)
    )
    op = OperationalStats(
        total_clips=n_clips,
        ok_clips=ok_clips,
        partial_clips=partial_clips,
        failed_clips=failed_clips,
        total_ref_words=total_ref_words,
        total_pred_words=total_pred_words,
        missing_words=missing_words,
        extra_words=extra_words,
        word_coverage=coverage,
        oov_word_count=oov_word_count,
        oov_rate=(oov_word_count / total_spoken_words) if total_spoken_words > 0 else 0.0,
        failure_rate=(failed_clips / n_clips) if n_clips > 0 else 0.0,
        invalid_timestamp_count=struct_totals["invalid"],
        invalid_timestamp_rate=(
            struct_totals["invalid"] / total_pred_words if total_pred_words > 0 else 0.0
        ),
        zero_duration_count=struct_totals["zero_dur"],
        negative_duration_count=struct_totals["neg_dur"],
        overlap_count=struct_totals["overlap"],
        out_of_range_count=struct_totals["out_of_range"],
        monotonicity_violations=struct_totals["non_monotonic"],
    )

    per_speaker = {
        spk: {
            "start_mae_ms": float(np.mean(speaker_start_abs[spk])),
            "end_mae_ms": float(np.mean(speaker_end_abs[spk])),
            "n_words": float(len(speaker_start_abs[spk])),
        }
        for spk in sorted(speaker_start_abs)
    }
    per_condition = {
        cond: {
            "start_mae_ms": float(np.mean(cond_start_abs[cond])),
            "end_mae_ms": float(np.mean(cond_end_abs[cond])),
            "n_words": float(len(cond_start_abs[cond])),
        }
        for cond in sorted(cond_start_abs)
    }

    macro_start = (
        float(np.mean([v["start_mae_ms"] for v in per_speaker.values()]))
        if per_speaker
        else None
    )
    macro_end = (
        float(np.mean([v["end_mae_ms"] for v in per_speaker.values()]))
        if per_speaker
        else None
    )

    cis: list[BootstrapCI] = []
    ci_s = _speaker_bootstrap_ci(speaker_start_abs, "start_mae_ms")
    if ci_s is not None:
        cis.append(ci_s)
    ci_e = _speaker_bootstrap_ci(speaker_end_abs, "end_mae_ms")
    if ci_e is not None:
        cis.append(ci_e)

    return EvaluationReport(
        operational=op,
        start_stats=_compute_boundary_stats(start_errors),
        end_stats=_compute_boundary_stats(end_errors),
        first_word_start_stats=_compute_boundary_stats(first_start_errors),
        final_word_end_stats=_compute_boundary_stats(final_end_errors),
        tolerance_f1=tolerance_f1,
        speaker_macro_start_mae_ms=macro_start,
        speaker_macro_end_mae_ms=macro_end,
        bootstrap_cis=cis,
        per_speaker=per_speaker,
        per_condition=per_condition,
    )
