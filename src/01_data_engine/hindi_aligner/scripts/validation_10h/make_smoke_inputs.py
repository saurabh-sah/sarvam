from __future__ import annotations

import json
from pathlib import Path

from validation_common import write_csv

MANIFEST = Path(r"C:\Users\Deepa\AppData\Local\Temp\opencode\hf_dataset_meta\manifest.jsonl")
OUT = Path(r"C:\Users\Deepa\AppData\Local\Temp\opencode\sarvam_hp\validation_10h_smoke_inputs")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
with MANIFEST.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        rec = json.loads(line)
        src = rec.get("source", {}) or {}
        if src.get("synthetic"):
            continue
        if not (0 < float(rec.get("duration", 0)) <= 20):
            continue
        transcript = " ".join(str(s.get("hi_text", "")) for s in rec.get("sentences", []))
        if not transcript.strip():
            continue
        rows.append(
            {
                "clip_id": str(rec["id"]),
                "audio_path": str(rec["audio"]),
                "transcript": transcript,
                "speaker_id": str(rec.get("speaker_id", "unknown")),
                "session_id": str(src.get("source_file", "unknown")),
                "source_id": str(src.get("corpus", "unknown")),
                "source_corpus": str(src.get("corpus", "unknown")),
                "audio_duration": str(rec["duration"]),
                "eligible": "true",
                "exclusion_reason": "",
            }
        )
        if len(rows) == 3:
            break

assert len(rows) == 3
write_csv(OUT / "inventory.csv", list(rows[0].keys()), rows)
write_csv(OUT / "sample_manifest.csv", list(rows[0].keys()), [])
print(json.dumps([r["clip_id"] for r in rows], indent=2))
