from __future__ import annotations

import json
from pathlib import Path

from src.aligner.vakyansh import VakyanshAligner
from src.evaluation.benchmark_runner import run_benchmark
from src.evaluation.metrics import ClipEvaluationInput, ReferenceWord, evaluate_alignments
from src.schema import Transcript

GT_DIR = Path(r"C:\Users\Deepa\AppData\Local\Temp\opencode\aligner_investigation\gt")
VAL_DIR = Path("validation")


def main() -> None:
    clips_meta = []
    for p in sorted(GT_DIR.glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        clips_meta.append(m)

    # Load model once and reuse weights across configs
    base = VakyanshAligner()
    base.load("cpu")

    configs = [
        ("ORIGINAL (blank=1, both, char, ratio)", 1, "both", "char", "ratio"),
        ("BLANK_FIX (blank=0, none, char, stride)", 0, "none", "char", "stride"),
        ("ENDSEP (blank=0, none, endsep, stride)", 0, "none", "endsep", "stride"),
        ("ENDMID (blank=0, none, endmid, stride)", 0, "none", "endmid", "stride"),
        ("TRAILING_ANCHOR (blank=0, trailing, endsep, stride)", 0, "trailing", "endsep", "stride"),
        ("FINAL_POSTERIOR (blank=0, none, final_posterior, stride)", 0, "none", "final_posterior", "stride"),
        ("FINAL_VAD (blank=0, none, final_vad, stride)", 0, "none", "final_vad", "stride"),
    ]

    print(
        f"{'Variant':48s} | {'FirstMAE':>8s} | {'FinalMAE':>8s} | {'StartMAE':>8s} | "
        f"{'EndMAE':>8s} | {'S_Bias':>7s} | {'E_Bias':>7s} | {'F1@50':>6s} | {'F1@100':>6s} | {'F1@200':>6s}"
    )
    print("-" * 135)

    for label, blank, edge, bmode, fmap in configs:
        al = VakyanshAligner(
            blank_id=blank,
            edge_mode=edge,  # type: ignore[arg-type]
            boundary_mode=bmode,  # type: ignore[arg-type]
            frame_map_mode=fmap,  # type: ignore[arg-type]
        )
        al._processor = base._processor
        al._model = base._model
        al._device = base._device
        al._frame_stride_sec = base._frame_stride_sec

        eval_inputs: list[ClipEvaluationInput] = []
        for m in clips_meta:
            wav_path = GT_DIR.parent / m["path"]
            text = " ".join(m["words"])
            res = al.align(wav_path, Transcript(text=text, clip_id=m["name"]))
            refs = [
                ReferenceWord(
                    word=rw["word"],
                    start=float(rw["start"]),
                    end=float(rw["end"]),
                    original_index=idx,
                )
                for idx, rw in enumerate(m["true"])
            ]
            eval_inputs.append(
                ClipEvaluationInput(
                    clip_id=m["name"],
                    speaker_id="mms_tts_hi",
                    session_id=m["name"],
                    duration=float(m["duration"]),
                    alignment=res,
                    reference_words=refs,
                    condition=f"rate_{m['rate']}",
                )
            )

        rep = evaluate_alignments(eval_inputs)
        fs = rep.first_word_start_stats
        fe = rep.final_word_end_stats
        ss = rep.start_stats
        es = rep.end_stats
        print(
            f"{label:48s} | "
            f"{fs.mae_ms if fs else 0:7.1f}  | "
            f"{fe.mae_ms if fe else 0:7.1f}  | "
            f"{ss.mae_ms if ss else 0:7.1f}  | "
            f"{es.mae_ms if es else 0:7.1f}  | "
            f"{ss.signed_bias_ms if ss else 0:+6.1f} | "
            f"{es.signed_bias_ms if es else 0:+6.1f} | "
            f"{rep.tolerance_f1[50.0].f1:6.3f} | "
            f"{rep.tolerance_f1[100.0].f1:6.3f} | "
            f"{rep.tolerance_f1[200.0].f1:6.3f}"
        )

    # Also run benchmark_runner on the 7-clip manifest to emit validation/ artifacts
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = VAL_DIR / "pilot_manifest.jsonl"
    manifest_lines = []
    for m in clips_meta:
        manifest_lines.append(
            json.dumps(
                {
                    "clip_id": m["name"],
                    "audio_path": str((GT_DIR.parent / m["path"]).resolve()),
                    "transcript": " ".join(m["words"]),
                    "speaker_id": "mms_tts_hi",
                    "session_id": m["name"],
                    "source_id": "controlled_tts_pilot",
                    "duration": float(m["duration"]),
                    "condition": f"rate_{m['rate']}",
                    "reference_words": m["true"],
                },
                ensure_ascii=False,
            )
        )
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    metrics = run_benchmark(base, manifest_path, VAL_DIR, target_hours=15.0, seed=20261127, resume=False)
    print("\nBenchmark runner completed. Audio hours:", metrics["audio_hours"])
    print("Throughput:", metrics["throughput"])


if __name__ == "__main__":
    main()
