from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Transcript:
    """Source transcript for forced alignment."""

    text: str
    language: str = "hi"
    clip_id: str | None = None


@dataclass
class WordSpan:
    """Aligned word span in seconds."""

    word: str
    start: float
    end: float
    score: float | None = None
    original_index: int | None = None
    status: Literal["ok", "oov", "failed"] = "ok"


@dataclass
class Alignment:
    """Result of forced alignment with explicit status and diagnostic metadata."""

    start: float
    end: float
    words: list[WordSpan]
    status: Literal["ok", "partial", "failed"] = "ok"
    method: str = "ctc_vakyansh"
    score: float | None = None
    failed_words: list[int] = field(default_factory=list)
    oov_words: list[int] = field(default_factory=list)
    oov_chars: dict[int, list[str]] = field(default_factory=dict)
    reason: str | None = None
    normalized_text: str | None = None
    total_words: int = 0
    supported_words: int = 0
