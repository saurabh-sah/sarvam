"""Track B: operational stress test on real Hindi volunteer audio.

The local corpus (Sarvam manual volunteer collection) contains 312 real,
non-synthetic WAVs (~3 h, 99 speakers). Its ``hi_words`` timings are
machine-generated and are used here only as pseudo-references for structural
diagnostics — they are NOT human gold and must not be used for accuracy claims.

Usage:
    python -m scripts.run_real_audio_stress
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.aligner.vakyansh import VakyanshAligner
from src.evaluation.benchmark_runner import run_benchmark

SARVAAM = Path(
    os.environ.get(
        "SARVAAM_DIR", r"C:\Users\Deepa\OneDrive\Documents\Sarvaam"
    )
)
SOURCE_MANIFEST = SARVAAM / "manual_manifest_realigned.jsonl"
AUDIO_DIR = SARVAAM / "sample_audio"
OUT_DIR = Path(
    os.environ.get(
        "STRESS_OUT_DIR",
        r"C:\Users\Deepa\OneDrive\Documents\Machine Learning\Langchain\validation\real_audio_stress",
    )
)
BOUNDARY_MODE = os.environ.get("STRESS_BOUNDARY_MODE", "final_vad")


def build_manifest() -> tuple[Path, float, int]:
    entries = []
    total_sec = 0.0
    missing = 0
    with SOURCE_MANIFEST.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            wav = AUDIO_DIR / f"{rec['id']}.wav"
            if not wav.is_file():
                missing += 1
                continue
            text = " ".join(
                s.get("hi_text", "") for s in rec.get("sentences", [])
            ).strip()
            if not text:
                continue
            dur = float(rec.get("duration") or 0.0)
            total_sec += dur
            entries.append(
                json.dumps(
                    {
                        "clip_id": rec["id"],
                        "audio_path": str(wav.resolve()),
                        "transcript": text,
                        "speaker_id": rec.get("speaker_id", "unknown"),
                        "session_id": rec["id"],
                        "source_id": "sarvam_manual_real",
                        "condition": "real_volunteer",
                        "duration": dur,
                        "reference_words": rec.get("hi_words", []),
                    },
                    ensure_ascii=False,
                )
            )
    manifest = OUT_DIR / "manifest.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return manifest, total_sec, missing


def main() -> None:
    manifest, total_sec, missing = build_manifest()
    aligner = VakyanshAligner(boundary_mode=BOUNDARY_MODE)  # type: ignore[arg-type]
    aligner.load("cpu")
    print(
        f"Real-audio stress: clips={len(manifest.read_text(encoding='utf-8').splitlines())} "
        f"hours={total_sec / 3600.0:.3f} missing_wavs={missing} "
        f"blank={aligner.blank_id} mode={BOUNDARY_MODE} stride={aligner.frame_stride_sec}"
    )
    metrics = run_benchmark(
        aligner,
        manifest,
        OUT_DIR,
        target_hours=20.0,
        seed=20261127,
        resume=False,
        extra_metadata={
            "track": "B_operational_stress",
            "corpus": "sarvam_manual_volunteer_collection_v1",
            "real_audio": True,
            "synthetic_audio": False,
            "human_gold_word_boundaries": False,
            "reference_words_note": "hi_words are machine-generated pseudo-references; NOT human gold",
            "requested_hours": 10.0,
            "available_hours": round(total_sec / 3600.0, 4),
            "boundary_mode": BOUNDARY_MODE,
            "blank_id": aligner.blank_id,
            "frame_stride_sec": aligner.frame_stride_sec,
        },
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
