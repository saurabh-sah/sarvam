"""Independent cross-model word-timestamp reference using faster-whisper.

This is a PSEUDO-REFERENCE, not human gold. It exists only to measure
cross-model boundary agreement on a substantial real-speech sample.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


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


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-clip", required=True, help="per_clip_results.jsonl (audio_path_local + transcript)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-prob", type=float, default=0.0, help="drop words below this ASR probability (recorded, metrics can filter later)")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    per_clip = read_jsonl(Path(args.per_clip))
    if args.limit:
        per_clip = per_clip[: args.limit]
    out_path = Path(args.out)
    done = {str(r.get("clip_id")) for r in read_jsonl(out_path)}
    todo = [r for r in per_clip if str(r.get("clip_id")) not in done]
    print(f"whisper_ref: total={len(per_clip)} done={len(done)} todo={len(todo)}", flush=True)

    t0 = time.time()
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    print(f"model_loaded={args.model} load_sec={time.time()-t0:.1f}", flush=True)

    processed = 0
    for rec in todo:
        clip_id = str(rec.get("clip_id"))
        audio = rec.get("audio_path_local")
        if not audio or not Path(audio).exists():
            append_jsonl(out_path, {"clip_id": clip_id, "source_id": rec.get("source_id"),
                                    "status": "failed", "reason": "missing_audio", "words": []})
            continue
        try:
            segments, info = model.transcribe(
                audio,
                language="hi",
                task="transcribe",
                word_timestamps=True,
                vad_filter=False,
                beam_size=5,
                condition_on_previous_text=False,
            )
            words = []
            text_parts = []
            for seg in segments:
                text_parts.append(seg.text)
                for w in (seg.words or []):
                    if w.start is None or w.end is None:
                        continue
                    if float(w.probability) < args.min_prob:
                        continue
                    words.append({
                        "w": str(w.word).strip(),
                        "start": round(float(w.start), 4),
                        "end": round(float(w.end), 4),
                        "prob": round(float(w.probability), 4),
                    })
            append_jsonl(out_path, {
                "clip_id": clip_id,
                "source_id": rec.get("source_id"),
                "status": "ok",
                "duration": info.duration,
                "language": info.language,
                "language_probability": round(float(info.language_probability), 4),
                "text": "".join(text_parts).strip(),
                "words": words,
            })
        except Exception as exc:  # noqa: BLE001
            append_jsonl(out_path, {"clip_id": clip_id, "source_id": rec.get("source_id"),
                                    "status": "failed", "reason": f"{type(exc).__name__}: {exc}", "words": []})
        processed += 1
        if processed % 25 == 0:
            el = time.time() - t0
            print(f"whisper processed={processed}/{len(todo)} elapsed={el:.1f}s", flush=True)

    print(f"whisper_done processed={processed} total_elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
