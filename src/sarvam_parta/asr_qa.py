"""Text normalization and error metrics for ASR cross-checks.

Metrics are triage signals, not ground-truth judgments. Hindi spelling, loanword
rendering, punctuation, and code-mixing can create legitimate surface differences.
"""
from __future__ import annotations
import unicodedata
from typing import Iterable


def normalize_asr_text(text: str) -> str:
    """NFC-normalize, casefold, remove punctuation, retain letters/marks/digits."""
    text = unicodedata.normalize("NFC", str(text or "")).casefold()
    chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("Z") or ch.isspace():
            chars.append(" ")
        else:
            chars.append(ch)
    return " ".join("".join(chars).split())


def edit_distance(a: Iterable[str], b: Iterable[str]) -> int:
    """Levenshtein distance with O(min(len(a), len(b))) memory."""
    a, b = list(a), list(b)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def compare_transcripts(reference: str, hypothesis: str) -> dict[str, float | int | bool | str]:
    ref = normalize_asr_text(reference)
    hyp = normalize_asr_text(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    word_edits = edit_distance(ref_words, hyp_words)
    char_ref, char_hyp = ref.replace(" ", ""), hyp.replace(" ", "")
    char_edits = edit_distance(char_ref, char_hyp)
    wer = word_edits / max(1, len(ref_words))
    cer = char_edits / max(1, len(char_ref))
    if ref == hyp:
        band = "exact_surface_match"
    elif cer <= 0.03:
        band = "low_divergence"
    elif cer <= 0.12:
        band = "moderate_divergence"
    else:
        band = "high_divergence"
    return {
        "normalized_reference": ref,
        "normalized_hypothesis": hyp,
        "word_edits": word_edits,
        "reference_words": len(ref_words),
        "character_edits": char_edits,
        "reference_characters_no_spaces": len(char_ref),
        "wer": round(wer, 6),
        "cer": round(cer, 6),
        "exact_match": ref == hyp,
        "asr_qc_band": band,
    }
