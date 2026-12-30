"""Track A: build a locked, speaker-disjoint human-annotation package.

Creates a 30-60 minute benchmark template from real (non-synthetic) Hindi
volunteer audio. Word boundaries are left EMPTY: the existing ``hi_words``
timings are machine-generated and must never be treated as human gold.

Outputs (default: validation/track_a):
  - split_assignments.csv     locked speaker-disjoint dev/test split
  - annotation_template.csv   one row per word, blank gold columns
  - README.md                 annotation protocol and evaluation commands
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

SARVAAM = Path(
    os.environ.get(
        "SARVAAM_DIR", r"C:\Users\Deepa\OneDrive\Documents\Sarvaam"
    )
)
SOURCE_MANIFEST = SARVAAM / "manual_manifest_realigned.jsonl"
AUDIO_DIR = SARVAAM / "sample_audio"
OUT_DIR = Path(
    os.environ.get(
        "TRACK_A_OUT_DIR",
        r"C:\Users\Deepa\OneDrive\Documents\Machine Learning\Langchain\validation\track_a",
    )
)
TARGET_SEC = 45 * 60
DEV_TARGET_SEC = 30 * 60
SEED = "track_a_hindi_20261127"


def stable_key(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode("utf-8")).hexdigest()


def main() -> None:
    records = []
    with SOURCE_MANIFEST.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            src = rec.get("source") or {}
            if src.get("synthetic"):
                continue
            wav = AUDIO_DIR / f"{rec['id']}.wav"
            if not wav.is_file():
                continue
            text = " ".join(
                s.get("hi_text", "") for s in rec.get("sentences", [])
            ).strip()
            if not text:
                continue
            records.append(
                {
                    "id": rec["id"],
                    "speaker_id": rec.get("speaker_id", "unknown"),
                    "duration": float(rec.get("duration") or 0.0),
                    "audio_path": str(wav.resolve()),
                    "words": text.split(),
                }
            )

    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_speaker[rec["speaker_id"]].append(rec)
    speaker_order = sorted(by_speaker, key=stable_key)
    for spk in speaker_order:
        by_speaker[spk].sort(key=lambda r: stable_key(r["id"]))

    # One clip per speaker first, then a second pass if needed: maximizes
    # speaker diversity within the 30-60 minute annotation budget.
    selected: list[dict] = []
    for pass_no in (0, 1):
        for spk in speaker_order:
            clips = by_speaker[spk]
            if pass_no < len(clips):
                selected.append(clips[pass_no])
            if sum(r["duration"] for r in selected) >= TARGET_SEC:
                break
        if sum(r["duration"] for r in selected) >= TARGET_SEC:
            break

    total_sec = sum(r["duration"] for r in selected)
    dev_sec = 0.0
    dev_speakers: set[str] = set()
    for spk in speaker_order:
        spk_sec = sum(r["duration"] for r in selected if r["speaker_id"] == spk)
        if spk_sec and dev_sec < DEV_TARGET_SEC:
            dev_speakers.add(spk)
            dev_sec += spk_sec

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_path = OUT_DIR / "split_assignments.csv"
    with split_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "speaker_id", "split", "duration_s", "audio_path"])
        for rec in sorted(selected, key=lambda r: r["id"]):
            w.writerow(
                [
                    rec["id"],
                    rec["speaker_id"],
                    "dev" if rec["speaker_id"] in dev_speakers else "test",
                    f"{rec['duration']:.3f}",
                    rec["audio_path"],
                ]
            )

    template_path = OUT_DIR / "annotation_template.csv"
    n_rows = 0
    with template_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_id",
                "speaker_id",
                "split",
                "audio_path",
                "word_index",
                "word",
                "reference_start",
                "reference_end",
                "annotator_id",
                "reference_start_annotator2",
                "reference_end_annotator2",
                "notes",
            ]
        )
        for rec in sorted(selected, key=lambda r: r["id"]):
            split = "dev" if rec["speaker_id"] in dev_speakers else "test"
            for idx, word in enumerate(rec["words"]):
                w.writerow(
                    [
                        rec["id"],
                        rec["speaker_id"],
                        split,
                        rec["audio_path"],
                        idx,
                        word,
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
                n_rows += 1

    dev_sec_actual = sum(
        r["duration"] for r in selected if r["speaker_id"] in dev_speakers
    )
    report = {
        "seed": SEED,
        "source_manifest": str(SOURCE_MANIFEST),
        "real_audio": True,
        "synthetic_audio": False,
        "clips": len(selected),
        "speakers": len({r["speaker_id"] for r in selected}),
        "dev_speakers": len(dev_speakers),
        "test_speakers": len({r["speaker_id"] for r in selected}) - len(dev_speakers),
        "total_minutes": round(total_sec / 60.0, 2),
        "dev_minutes": round(dev_sec_actual / 60.0, 2),
        "test_minutes": round((total_sec - dev_sec_actual) / 60.0, 2),
        "word_rows": n_rows,
        "human_gold_present": False,
    }
    (OUT_DIR / "package_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
