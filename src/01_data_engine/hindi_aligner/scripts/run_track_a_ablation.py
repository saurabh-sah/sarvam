"""Track A dev ablation and locked-test validation against human gold.

Requires `validation/track_a/annotation_template.csv` to be filled with human
word boundaries. Machine-generated `hi_words` are never accepted as gold.

    python -m scripts.run_track_a_ablation
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.aligner.vakyansh import VakyanshAligner, BoundaryMode, EdgeMode
from src.evaluation.metrics import ClipEvaluationInput, ReferenceWord, evaluate_alignments
from src.schema import Transcript

TRACK_A_DIR = Path(
    r"C:\Users\Deepa\OneDrive\Documents\Machine Learning\Langchain\validation\track_a"
)
ANNOTATIONS = TRACK_A_DIR / "annotation_template.csv"


CONFIGS: list[tuple[str, EdgeMode, BoundaryMode]] = [
    ("char", "none", "char"),
    ("endsep", "none", "endsep"),
    ("trailing", "trailing", "endsep"),
    ("final_vad", "none", "final_vad"),
]


def load_gold() -> dict[str, dict]:
    if not ANNOTATIONS.is_file():
        raise SystemExit(f"Missing {ANNOTATIONS}; run build_track_a_annotation_package.py first")
    by_clip: dict[str, dict] = defaultdict(lambda: {"refs": [], "rows": []})
    with ANNOTATIONS.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_clip[row["clip_id"]]["rows"].append(row)
            if not row["reference_start"] or not row["reference_end"]:
                continue
            by_clip[row["clip_id"]]["refs"].append(
                ReferenceWord(
                    word=row["word"],
                    start=float(row["reference_start"]),
                    end=float(row["reference_end"]),
                    original_index=int(row["word_index"]),
                )
            )
    empty = [cid for cid, d in by_clip.items() if not d["refs"]]
    if empty:
        raise SystemExit(
            f"{len(empty)} clips have no human boundaries (e.g. {empty[:3]}). "
            "Fill annotation_template.csv before running the ablation."
        )
    for d in by_clip.values():
        d["refs"].sort(key=lambda r: r.original_index)
    return by_clip


def main() -> None:
    gold = load_gold()
    base = VakyanshAligner(blank_id=0)
    base.load("cpu")

    results: dict[str, dict] = {}
    for label, edge, boundary in CONFIGS:
        al = VakyanshAligner(blank_id=0, edge_mode=edge, boundary_mode=boundary)
        al._processor = base._processor
        al._model = base._model
        al._device = base._device
        al._frame_stride_sec = base._frame_stride_sec

        per_split: dict[str, list[ClipEvaluationInput]] = {"dev": [], "test": []}
        for clip_id, data in gold.items():
            row = data["rows"][0]
            text = " ".join(r["word"] for r in sorted(data["rows"], key=lambda r: int(r["word_index"])))
            alignment = al.align(Path(row["audio_path"]), Transcript(text=text, clip_id=clip_id))
            per_split[row["split"]].append(
                ClipEvaluationInput(
                    clip_id=clip_id,
                    speaker_id=row["speaker_id"],
                    session_id=clip_id,
                    duration=float(next(r for r in data["rows"] if r["reference_end"])["reference_end"]) + 1.0,
                    alignment=alignment,
                    reference_words=data["refs"],
                    condition=row["split"],
                )
            )

        summary = {}
        for split, clips in per_split.items():
            if not clips:
                continue
            rep = evaluate_alignments(clips)
            first = rep.first_word_start_stats
            final = rep.final_word_end_stats
            summary[split] = {
                "n_clips": len(clips),
                "start_mae_ms": rep.start_stats.mae_ms,
                "end_mae_ms": rep.end_stats.mae_ms,
                "end_p90_ms": rep.end_stats.p90_ms,
                "first_word_mae_ms": first.mae_ms if first else None,
                "final_word_mae_ms": final.mae_ms if final else None,
                "final_word_bias_ms": final.signed_bias_ms if final else None,
                "f1_20ms": rep.tolerance_f1[20.0].f1,
                "f1_50ms": rep.tolerance_f1[50.0].f1,
                "f1_200ms": rep.tolerance_f1[200.0].f1,
                "bootstrap_cis": [c.__dict__ for c in rep.bootstrap_cis],
            }
        results[label] = summary
        dev = summary.get("dev", {})
        print(
            f"{label:12s} dev: first={dev.get('first_word_mae_ms', 0):6.1f} "
            f"final={dev.get('final_word_mae_ms', 0):6.1f} "
            f"endMAE={dev.get('end_mae_ms', 0):6.1f} "
            f"endP90={dev.get('end_p90_ms', 0):6.1f}"
        )

    best = min(results, key=lambda k: results[k].get("dev", {}).get("final_word_mae_ms", float("inf")))
    report = {"human_gold": True, "best_on_dev_by_final_word_mae": best, "results": results}
    out = TRACK_A_DIR / "ablation_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBest on dev: {best}; locked-test metrics are in {out}")


if __name__ == "__main__":
    main()
