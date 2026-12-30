"""Tests for the cross-model evaluation infrastructure."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
XMODEL = REPO / "scripts" / "xmodel_hindi"
sys.path.insert(0, str(XMODEL))

from evaluate_common import match_idx, norm_word  # noqa: E402


def test_norm_word_strips_punctuation_and_nukta() -> None:
    assert norm_word("नमस्ते, ") == "नमस्ते"
    assert norm_word("क़िताब।") == "किताब"
    assert norm_word("  ABC  ") == "abc"


def test_match_idx_maps_ref_indices_to_hyp_words() -> None:
    ref = [
        {"w": "नमस्ते", "start": 0.0, "end": 1.0},
        {"w": "दुनिया", "start": 1.0, "end": 2.0},
        {"w": "किताब", "start": 2.0, "end": 3.0},
    ]
    hyp = [
        {"word": "अरे", "start": 0.0, "end": 0.5},
        {"word": "नमस्ते", "start": 0.1, "end": 1.1},
        {"word": "दुनिया", "start": 1.2, "end": 2.2},
        {"word": "किताब", "start": 2.2, "end": 3.2},
    ]
    mapping = match_idx(ref, hyp)
    assert set(mapping) == {0, 1, 2}
    assert mapping[0]["word"] == "नमस्ते"
    assert mapping[2]["word"] == "किताब"


def test_dedup_variant_removes_duplicate_rows(tmp_path: Path) -> None:
    clip_path = tmp_path / "clips.jsonl"
    word_path = tmp_path / "words.csv"
    out_clip = tmp_path / "clips.dedup.jsonl"
    out_word = tmp_path / "words.dedup.csv"

    with clip_path.open("w", encoding="utf-8") as f:
        for cid in ("a", "a", "b"):
            f.write(json.dumps({"clip_id": cid, "status": "ok"}) + "\n")
    with word_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "word_index", "word", "start", "end"])
        for row in [("a", 0, "x", 0.0, 1.0), ("a", 0, "x", 0.0, 1.0), ("b", 0, "y", 1.0, 2.0)]:
            w.writerow(row)

    subprocess.run(
        [
            sys.executable,
            str(XMODEL / "dedup_variant.py"),
            "--in-clip", str(clip_path),
            "--in-word", str(word_path),
            "--out-clip", str(out_clip),
            "--out-word", str(out_word),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    clips = [json.loads(line) for line in out_clip.read_text(encoding="utf-8").splitlines() if line]
    words = list(csv.DictReader(out_word.open(encoding="utf-8", newline="")))
    assert len(clips) == 2
    assert len(words) == 2
