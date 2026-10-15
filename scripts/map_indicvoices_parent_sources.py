#!/usr/bin/env python3
"""Map selected IndicVoices HF chunk assets to their probable parent recording names.

This does not download or reconstruct any audio. It creates a compact lookup list
for searching the separately distributed full-length audio + JSON archives.
"""
from __future__ import annotations
import argparse, csv, json, re, sys
from collections import defaultdict
from pathlib import Path

def read_jsonl(path: Path):
    rows=[]
    with path.open("r",encoding="utf-8-sig") as f:
        for n,line in enumerate(f,1):
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f"Invalid JSONL at {path}:{n}: {e}")
    return rows

def parent_details(raw_path: str):
    p=Path(str(raw_path or ""))
    stem=p.stem
    m=re.match(r"^(?P<parent>.+)_chunk_(?P<idx>\d+)$",stem,re.IGNORECASE)
    if m:
        return m.group("parent"), int(m.group("idx")), p.suffix or ".flac"
    return stem, None, p.suffix or ".flac"

def build_targets(src: Path, out: Path):
    records=read_jsonl(src)
    groups=defaultdict(list)
    for r in records:
        source=r.get("source") or {}
        original_path=source.get("original_hf_audio_path") or r.get("original_hf_audio_path") or ""
        if not original_path:
            continue
        parent,idx,suffix=parent_details(original_path)
        groups[(parent,suffix)].append({
            "id":r.get("id",""),
            "path":str(original_path),
            "idx":idx,
            "sha":source.get("source_sha256") or source.get("sha256") or "",
        })
    if not groups:
        raise ValueError(f"No original_hf_audio_path found in {src}; inspect source fields before continuing.")
    out.parent.mkdir(parents=True,exist_ok=True)
    fields=["parent_stem","expected_parent_audio_filename","expected_parent_json_filename",
            "chunk_count","chunk_indices","candidate_ids","hf_chunk_paths","source_sha256_values",
            "mapping_status","notes"]
    with out.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for (parent,suffix),items in sorted(groups.items()):
            indices=sorted({x["idx"] for x in items if x["idx"] is not None})
            w.writerow({
                "parent_stem":parent,
                "expected_parent_audio_filename":parent+suffix,
                "expected_parent_json_filename":parent+".json",
                "chunk_count":len(items),
                "chunk_indices":";".join(map(str,indices)),
                "candidate_ids":";".join(str(x["id"]) for x in items),
                "hf_chunk_paths":";".join(x["path"] for x in items),
                "source_sha256_values":";".join(x["sha"] for x in items if x["sha"]),
                "mapping_status":"EXPECTED_BASENAME_ONLY",
                "notes":"Verify basename against original IndicVoices archive; chunk suffix removal is a hypothesis until matched."
            })
    return len(records),len(groups)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidates",default="manifests/pilot_candidates.jsonl")
    ap.add_argument("--output",default="manifests/indicvoices_parent_targets.csv")
    args=ap.parse_args()
    src=Path(args.candidates); out=Path(args.output)
    if not src.exists():
        print(f"Candidate manifest not found: {src}. Re-run build_hf_pilot.py or give the correct path.",file=sys.stderr)
        return 2
    try: n_records,n_groups=build_targets(src,out)
    except Exception as e:
        print(f"Parent mapping failed: {type(e).__name__}: {e}",file=sys.stderr)
        return 1
    print(f"Candidate records: {n_records}")
    print(f"Distinct expected parent recordings: {n_groups}")
    print(f"Parent target list saved to: {out}")
    print("No audio was concatenated and no source-hour claims were made.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
