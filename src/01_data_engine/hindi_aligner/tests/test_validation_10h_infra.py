from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "validation_10h"))

from scripts.validation_10h.build_inventory import parse_wav_header  # noqa: E402
from scripts.validation_10h.finalize_validation import audit, make_review_rows  # noqa: E402
from scripts.validation_10h.run_validation import as_bool  # noqa: E402
from scripts.validation_10h.select_sample import select_rows  # noqa: E402
from src.evaluation.metrics import _check_structural_validity  # noqa: E402
from src.schema import WordSpan  # noqa: E402
from validation_common import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    process_rss_bytes,
    read_jsonl,
)


def _inventory(rows: int = 30, seconds: float = 1800.0) -> list[dict[str, str]]:
    return [
        {
            "clip_id": f"clip-{i:04d}",
            "audio_path": f"source_audio/public/x/{i:04d}.wav",
            "transcript": "नमस्ते दुनिया",
            "speaker_id": f"spk-{i % 3}",
            "session_id": f"ses-{i // 5}",
            "source_id": "fixture",
            "audio_duration": str(seconds),
            "eligible": "true",
            "exclusion_reason": "",
        }
        for i in range(rows)
    ]


def test_sample_selection_is_reproducible_and_whole_clip() -> None:
    inv = _inventory()
    a, seconds_a, excluded_a = select_rows(inv, 20261127)
    b, seconds_b, excluded_b = select_rows(inv, 20261127)
    assert [r["clip_id"] for r in a] == [r["clip_id"] for r in b]
    assert seconds_a == seconds_b >= 36000.0
    assert seconds_a == sum(float(r["audio_duration"]) for r in a)
    assert len({r["clip_id"] for r in a}) == len(a)
    assert excluded_a == excluded_b == []


def test_sample_selection_respects_pre_declared_exclusions() -> None:
    inv = _inventory()
    inv[0]["eligible"] = "false"
    inv[0]["exclusion_reason"] = "synthetic_record"
    selected, seconds, excluded = select_rows(inv, 20261127)
    assert inv[0] not in selected
    assert excluded == [inv[0]]
    assert seconds >= 36000.0


def test_wav_header_parse_and_truncation_check() -> None:
    data_size = 48000  # 1 s at 24 kHz mono 16-bit
    header = b"RIFF" + (36 + data_size).to_bytes(4, "little") + b"WAVE"
    header += b"fmt " + (16).to_bytes(4, "little")
    header += (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
    header += (24000).to_bytes(4, "little") + (48000).to_bytes(4, "little")
    header += (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
    header += b"data" + data_size.to_bytes(4, "little")
    parsed = parse_wav_header(header)
    assert parsed["audio_duration"] == 1.0
    assert parsed["channels"] == 1
    assert parsed["sample_rate"] == 24000
    assert parsed["expected_file_bytes"] == 44 + data_size


def test_atomic_writes_and_jsonl_append(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "meta.json"
    atomic_write_json(target, {"ok": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert not list(target.parent.glob("*.tmp.*"))

    log = tmp_path / "log.jsonl"
    append_jsonl(log, {"clip_id": "a"})
    append_jsonl(log, {"clip_id": "b"})
    assert [r["clip_id"] for r in read_jsonl(log)] == ["a", "b"]


def test_csv_boolean_round_trip_does_not_mark_false_as_true() -> None:
    assert as_bool("False") is False
    assert as_bool("false") is False
    assert as_bool("0") is False
    assert as_bool("True") is True
    assert as_bool(True) is True
    assert as_bool(False) is False


def test_process_memory_is_actual_positive_value() -> None:
    assert process_rss_bytes() > 0


def test_structural_validity_detects_zero_overlap_and_out_of_range() -> None:
    words = [
        WordSpan("a", 0.0, 0.4, original_index=0),
        WordSpan("b", 0.3, 0.3, original_index=1),
        WordSpan("c", 2.1, 2.2, original_index=2),
    ]
    st = _check_structural_validity(words, duration=2.0)
    assert st["zero_dur"] == 1
    assert st["overlap"] == 1
    assert st["out_of_range"] == 1
    assert st["invalid"] >= 1


def test_final_audit_detects_duplicates_and_missing_records() -> None:
    manifest = [{"clip_id": "a"}, {"clip_id": "b"}]
    records = [
        {
            "clip_id": "a", "status": "ok", "aligned_words": 1,
            "words": [{"word_index": 0}],
        },
        {
            "clip_id": "b", "status": "failed", "aligned_words": 0, "words": [],
        },
    ]
    failures = [{"clip_id": "b"}]
    word_rows = [{"clip_id": "a", "word_index": "0"}]
    ok = audit(manifest, records, failures, word_rows)
    assert ok["passed"] is True
    assert ok["missing_clip_ids"] == []

    bad = audit(manifest, records + [dict(records[0])], failures, word_rows)
    assert bad["passed"] is False
    assert bad["duplicate_per_clip_ids"] == ["a"]


def test_review_queue_has_controls_and_no_duplicate_priority() -> None:
    rec = {
        "clip_id": "a", "audio_path_hf": "x.wav", "audio_path_local": "x.wav",
        "transcript": "नमस्ते दुनिया", "selection_index": 0, "speaker_id": "s",
        "source_id": "src", "status": "ok", "reason": None, "failed_words": [], "duration": 10.0,
        "ctc": {"total_score": -1.0},
        "structural": {"invalid": 0},
        "edge_diagnostics": {"first_word_start_at_zero": False, "final_word_end_pinned": False},
        "words": [
            {"word_index": 0, "original_index": 0, "word": "नमस्ते", "start": 0.2, "end": 0.5, "duration": 0.3, "score": -0.1},
            {"word_index": 1, "original_index": 1, "word": "दुनिया", "start": 0.6, "end": 0.9, "duration": 0.3, "score": -0.1},
        ],
    }
    rows = make_review_rows([rec], 20261127)
    controls = [r for r in rows if r["issue_category"] == "control_random_valid"]
    assert controls
    assert len({r["priority"] for r in rows}) == len(rows)
    for row in controls:
        assert row["severity"] == 0
        assert row["review_status"] == ""


def test_failure_log_keeps_full_reason_text(tmp_path: Path) -> None:
    log = tmp_path / "failures.jsonl"
    append_jsonl(log, {"clip_id": "x", "reason": "forced_align_error: detail\ntraceback line"})
    row = read_jsonl(log)[0]
    assert "traceback line" in row["reason"]
