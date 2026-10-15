from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

EXPECTED_SAMPLE_RATE = 24_000
EXPECTED_CHANNELS = 1
EXPECTED_SAMPLE_WIDTH_BYTES = 2
MAX_DURATION_SECONDS = 60.0
TIMING_TOLERANCE_SECONDS = 0.05


class RecordValidationError(ValueError):
    pass


def _nonempty_string(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise RecordValidationError(f"{field} must be a non-empty string")


def _finite_number(value: Any, field: str, *, minimum: float | None = None,
                   strictly_greater_than: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RecordValidationError(f"{field} must be a finite number")
    result = float(value)
    if minimum is not None and result < minimum:
        raise RecordValidationError(f"{field} must be >= {minimum}")
    if strictly_greater_than is not None and result <= strictly_greater_than:
        raise RecordValidationError(f"{field} must be > {strictly_greater_than}")
    return result


def validate_record_shape(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise RecordValidationError("record must be a JSON object")

    for key in ("id", "audio", "translation_method"):
        _nonempty_string(record.get(key), key)

    duration = _finite_number(record.get("duration"), "duration", strictly_greater_than=0)
    if duration > MAX_DURATION_SECONDS:
        raise RecordValidationError(f"duration {duration:.3f}s exceeds {MAX_DURATION_SECONDS:.0f}s")

    source = record.get("source")
    if not isinstance(source, dict):
        raise RecordValidationError("source must be an object")
    for key in ("corpus", "source_file"):
        _nonempty_string(source.get(key), f"source.{key}")
    start = _finite_number(source.get("start"), "source.start", minimum=0)
    end = _finite_number(source.get("end"), "source.end", strictly_greater_than=0)
    if end <= start:
        raise RecordValidationError("source.end must be greater than source.start")
    if abs((end - start) - duration) > 0.10:
        raise RecordValidationError(
            "source interval length must approximately match record duration "
            f"(interval={end - start:.3f}s, duration={duration:.3f}s)"
        )
    if not isinstance(source.get("synthetic"), bool):
        raise RecordValidationError("source.synthetic must be a boolean")
    if source["synthetic"]:
        _nonempty_string(source.get("model"), "source.model (required for synthetic audio)")
        _nonempty_string(source.get("voice"), "source.voice (required for synthetic audio)")

    sentences = record.get("sentences")
    if not isinstance(sentences, list) or not sentences:
        raise RecordValidationError("sentences must be a non-empty array")
    last_sentence_start = -1.0
    last_sentence_end = -1.0
    for i, sentence in enumerate(sentences):
        if not isinstance(sentence, dict):
            raise RecordValidationError(f"sentences[{i}] must be an object")
        _nonempty_string(sentence.get("hi_text"), f"sentences[{i}].hi_text")
        _nonempty_string(sentence.get("en_text"), f"sentences[{i}].en_text")
        s = _finite_number(sentence.get("hi_start"), f"sentences[{i}].hi_start", minimum=0)
        e = _finite_number(sentence.get("hi_end"), f"sentences[{i}].hi_end", strictly_greater_than=0)
        if e <= s:
            raise RecordValidationError(f"sentences[{i}].hi_end must exceed hi_start")
        if e > duration + TIMING_TOLERANCE_SECONDS:
            raise RecordValidationError(f"sentences[{i}] timing exceeds record duration")
        if s < last_sentence_start or e < last_sentence_end:
            raise RecordValidationError("sentence start/end times must be ordered")
        last_sentence_start = s
        last_sentence_end = e
        if "en_alt" in sentence:
            if not isinstance(sentence["en_alt"], list) or any(not isinstance(x, str) for x in sentence["en_alt"]):
                raise RecordValidationError(f"sentences[{i}].en_alt must be an array of strings")

    if "speaker_id" in record and record["speaker_id"] is not None:
        _nonempty_string(record["speaker_id"], "speaker_id")

    if "hi_words" not in record:
        raise RecordValidationError("hi_words is required: Part A requires Hindi word-level alignment")
    words = record["hi_words"]
    if not isinstance(words, list) or not words:
        raise RecordValidationError("hi_words must be a non-empty array")
    previous_start = -1.0
    previous_end = -1.0
    for i, word in enumerate(words):
        if not isinstance(word, dict):
            raise RecordValidationError(f"hi_words[{i}] must be an object")
        _nonempty_string(word.get("w"), f"hi_words[{i}].w")
        s = _finite_number(word.get("start"), f"hi_words[{i}].start", minimum=0)
        e = _finite_number(word.get("end"), f"hi_words[{i}].end", strictly_greater_than=0)
        if e <= s:
            raise RecordValidationError(f"hi_words[{i}].end must exceed start")
        if e > duration + TIMING_TOLERANCE_SECONDS:
            raise RecordValidationError(f"hi_words[{i}] timing exceeds record duration")
        if s < previous_start or e < previous_end:
            raise RecordValidationError("word start/end times must be ordered")
        previous_start = s
        previous_end = e

    return record


def resolve_audio_path(audio_value: str, root: Path) -> Path:
    # The path in the manifest must be relative to root, and must not escape it.
    candidate = (root / audio_value).resolve()
    resolved_root = root.resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise RecordValidationError(f"audio path escapes dataset root: {audio_value}") from exc
    return candidate


def validate_wav(path: Path, declared_duration: float) -> list[str]:
    warnings: list[str] = []
    if not path.is_file():
        raise RecordValidationError(f"audio file does not exist: {path}")
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frame_count = wav.getnframes()
            compression = wav.getcomptype()
            # Force a full read so a WAV with a valid-looking header but truncated data is caught.
            frame_bytes = wav.readframes(frame_count)
    except (wave.Error, EOFError) as exc:
        raise RecordValidationError(f"not a readable uncompressed PCM WAV: {path} ({exc})") from exc

    actual_duration = frame_count / sample_rate if sample_rate else 0.0
    if compression != "NONE":
        raise RecordValidationError(f"WAV must use uncompressed PCM; got {compression}")
    expected_bytes = frame_count * channels * sample_width
    if len(frame_bytes) != expected_bytes:
        raise RecordValidationError(
            f"WAV appears truncated: expected {expected_bytes} audio bytes, read {len(frame_bytes)}"
        )
    if channels != EXPECTED_CHANNELS:
        raise RecordValidationError(f"WAV must be mono; found {channels} channel(s)")
    if sample_width != EXPECTED_SAMPLE_WIDTH_BYTES:
        raise RecordValidationError(f"WAV must be 16-bit PCM; found {sample_width * 8}-bit")
    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise RecordValidationError(f"WAV sample rate must be 24000 Hz; found {sample_rate} Hz")
    if actual_duration <= 0 or actual_duration > MAX_DURATION_SECONDS:
        raise RecordValidationError(f"actual WAV duration must be >0 and <=60s; found {actual_duration:.3f}s")
    if abs(actual_duration - declared_duration) > TIMING_TOLERANCE_SECONDS:
        raise RecordValidationError(
            f"manifest duration ({declared_duration:.3f}s) differs from WAV duration "
            f"({actual_duration:.3f}s) by more than {TIMING_TOLERANCE_SECONDS:.2f}s"
        )
    return warnings


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    rows: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RecordValidationError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
            rows.append((line_no, record))
    return rows


def validate_manifest(manifest_path: Path, root: Path, allow_empty: bool = False) -> tuple[int, list[str]]:
    rows = read_jsonl(manifest_path)
    errors: list[str] = []
    seen_ids: set[str] = set()
    if not rows and not allow_empty:
        return 0, ["manifest contains no records (use --allow-empty only for initial setup)"]

    for line_no, record in rows:
        try:
            validate_record_shape(record)
            record_id = record["id"]
            if record_id in seen_ids:
                raise RecordValidationError(f"duplicate id: {record_id}")
            seen_ids.add(record_id)
            audio_path = resolve_audio_path(record["audio"], root)
            validate_wav(audio_path, float(record["duration"]))
        except (RecordValidationError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"line {line_no}: {exc}")
    return len(rows), errors
