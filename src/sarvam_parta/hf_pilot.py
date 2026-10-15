"""Helpers for extracting a tiny, explicitly non-final IndicVoices pilot."""
from __future__ import annotations

import ast
import io
import math
from typing import Any


def parse_verification_report(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def row_quality_eligible(
    row: dict[str, Any],
    allowed_decisions: set[str],
    exclude_flags: set[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Require an affirmative QA decision and optionally exclude QA flags.

    The dataset's aggregate decision (e.g. "excellent") is not enough by itself.
    The competition pilot can apply a stricter flag policy to compare quality
    cohorts. Flags are excluded only when explicitly selected by the caller,
    apart from the always-fail flags below.
    """
    report = parse_verification_report(row.get("verification_report"))
    decision = str(report.get("decision", "")).strip().lower()
    if not decision:
        return False, "missing_quality_decision", report
    if decision not in allowed_decisions:
        return False, f"quality_decision_{decision}", report
    # Exclude only clearly disqualifying defects. Persistent background noise is
    # not disqualifying by itself because real/telephone noise may be useful.
    hard_fail_flags = ("wrong_language", "unclear_audio", "low_volume", "skipping_words", "off_topic")
    for flag in hard_fail_flags:
        if report.get(flag) is True:
            return False, f"quality_flag_{flag}", report
    for flag in sorted(exclude_flags or set()):
        if report.get(flag) is True:
            return False, f"quality_flag_{flag}", report
    return True, "eligible", report


def candidate_transcript(row: dict[str, Any]) -> str:
    """Prefer unsanitized verbatim text for review; never mark it auto-approved."""
    return str(row.get("unsanitized_verbatim") or row.get("verbatim") or "").strip()


def audio_bytes_to_mono_24k(audio_bytes: bytes, target_rate: int = 24000):
    """Decode a source audio payload with SoundFile and resample to mono 24 kHz.

    Returns (float32 mono samples, original sample rate). This deliberately avoids
    Hugging Face Audio/TorchCodec decoding so that Windows DLL compatibility is
    not required. Requires numpy, scipy and soundfile.
    """
    if not audio_bytes:
        raise ValueError("Audio payload is empty")
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError("Install requirements-pilot.txt (numpy, scipy, soundfile)") from exc

    audio, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    if sample_rate <= 0 or audio.size == 0:
        raise ValueError("Decoded audio has invalid sample rate or no samples")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite samples")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != target_rate:
        from math import gcd
        g = gcd(int(sample_rate), int(target_rate))
        mono = resample_poly(mono, target_rate // g, sample_rate // g).astype(np.float32, copy=False)
    if mono.size == 0:
        raise ValueError("Audio is empty after resampling")
    peak = float(np.max(np.abs(mono)))
    if not math.isfinite(peak) or peak > 1.05:
        raise ValueError("Audio amplitude is outside the expected PCM range")
    # No loudness normalization is applied; keep the acoustic level conservative.
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
    return mono, int(sample_rate)
