"""Run one VakyanshAligner configuration over the sample and write per-word rows.

Used to reproduce the ORIGINAL baseline (blank=1, edge=both, char, ratio) on the
same clips as the revised default (final_vad, stride, blank=0).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.aligner.vakyansh import VakyanshAligner  # noqa: E402
from src.schema import Transcript  # noqa: E402

WORD_HEADER = ["clip_id", "source_id", "selection_index", "word_index", "original_index",
               "word", "start", "end", "duration", "score", "status"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def dedup_jsonl(path: Path, key: str = "clip_id") -> None:
    """Rewrite a JSONL file keeping the first row per key (crash/concurrency safe)."""
    if not path.exists() or path.stat().st_size == 0:
        return
    seen: set[str] = set()
    rows = []
    for r in read_jsonl(path):
        k = str(r.get(key))
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dedup_word_csv(path: Path) -> None:
    """Rewrite a per-word CSV keeping the first row per (clip_id, word_index)."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        seen: set[tuple[str, str]] = set()
        rows = []
        for r in reader:
            k = (str(r.get("clip_id")), str(r.get("word_index")))
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", required=True)
    ap.add_argument("--out-word", required=True)
    ap.add_argument("--out-clip", required=True)
    ap.add_argument("--blank-id", type=int, required=True)
    ap.add_argument("--edge-mode", required=True)
    ap.add_argument("--boundary-mode", required=True)
    ap.add_argument("--frame-map-mode", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    per_clip = read_jsonl(Path(args.per_clip))
    if args.limit:
        per_clip = per_clip[: args.limit]

    out_word = Path(args.out_word)
    out_clip = Path(args.out_clip)
    # Remove any rows left by a previously interrupted/concurrent run.
    dedup_jsonl(out_clip)
    dedup_word_csv(out_word)
    done = {str(r.get("clip_id")) for r in read_jsonl(out_clip)}
    todo = [r for r in per_clip if str(r.get("clip_id")) not in done]
    print(f"variant total={len(per_clip)} done={len(done)} todo={len(todo)} "
          f"cfg=blank{args.blank_id}/{args.edge_mode}/{args.boundary_mode}/{args.frame_map_mode}", flush=True)

    out_word.parent.mkdir(parents=True, exist_ok=True)
    word_exists = out_word.exists() and out_word.stat().st_size > 0
    wf = out_word.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(wf, fieldnames=WORD_HEADER)
    if not word_exists:
        writer.writeheader()

    t0 = time.time()
    aligner = VakyanshAligner(
        blank_id=args.blank_id,
        edge_mode=args.edge_mode,  # type: ignore[arg-type]
        boundary_mode=args.boundary_mode,  # type: ignore[arg-type]
        frame_map_mode=args.frame_map_mode,  # type: ignore[arg-type]
    )
    aligner.load(args.device)
    print(f"variant model_loaded blank={aligner.blank_id} load_sec={time.time()-t0:.1f}", flush=True)

    processed = 0
    for rec in todo:
        clip_id = str(rec.get("clip_id"))
        audio = rec.get("audio_path_local")
        t1 = time.time()
        if not audio or not Path(audio).exists():
            row = {"clip_id": clip_id, "source_id": rec.get("source_id"), "selection_index": rec.get("selection_index"),
                   "status": "failed", "reason": "missing_audio", "n_words": 0, "elapsed_sec": 0.0}
            with out_clip.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            continue
        try:
            al = aligner.align(Path(audio), Transcript(text=str(rec.get("transcript") or ""), clip_id=clip_id))
            for i, w in enumerate(al.words):
                writer.writerow({
                    "clip_id": clip_id, "source_id": rec.get("source_id"),
                    "selection_index": rec.get("selection_index"), "word_index": i,
                    "original_index": w.original_index, "word": w.word,
                    "start": round(float(w.start), 4), "end": round(float(w.end), 4),
                    "duration": round(float(w.end) - float(w.start), 4),
                    "score": w.score, "status": w.status,
                })
            row = {"clip_id": clip_id, "source_id": rec.get("source_id"),
                   "selection_index": rec.get("selection_index"), "status": al.status,
                   "reason": al.reason, "n_words": len(al.words),
                   "duration": float(rec.get("duration") or 0.0),
                   "elapsed_sec": round(time.time() - t1, 4)}
        except Exception as exc:  # noqa: BLE001
            row = {"clip_id": clip_id, "source_id": rec.get("source_id"), "selection_index": rec.get("selection_index"),
                   "status": "failed", "reason": f"{type(exc).__name__}: {exc}", "n_words": 0,
                   "elapsed_sec": round(time.time() - t1, 4)}
        with out_clip.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        wf.flush()
        processed += 1
        if processed % 25 == 0:
            print(f"variant processed={processed}/{len(todo)} elapsed={time.time()-t0:.1f}s", flush=True)

    wf.close()
    print(f"variant_done processed={processed} total_elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
