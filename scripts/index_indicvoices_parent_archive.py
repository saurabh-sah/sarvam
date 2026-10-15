#!/usr/bin/env python3
"""Match parent target basenames against an already-extracted IndicVoices full-audio archive.

The script only indexes local files. It does not download archives.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root",required=True,help="Root of extracted v1_Hindi_train.tgz or combined archive folders")
    ap.add_argument("--targets",default="manifests/indicvoices_parent_targets.csv")
    ap.add_argument("--output",default="manifests/indicvoices_parent_matches.csv")
    args=ap.parse_args()
    targets=Path(args.targets); root=Path(args.source_root)
    if not targets.exists(): print(f"Targets CSV not found: {targets}",file=sys.stderr); return 2
    if not root.exists(): print(f"Source root not found: {root}",file=sys.stderr); return 2
    with targets.open("r",encoding="utf-8-sig",newline="") as f:
        wanted=list(csv.DictReader(f))
    wanted_map={r["parent_stem"]:r for r in wanted}
    found_json={}; found_audio={}
    for p in root.rglob("*"):
        if not p.is_file(): continue
        suf=p.suffix.lower()
        if suf==".json" and p.stem in wanted_map: found_json.setdefault(p.stem,p)
        if suf in {".flac",".wav"} and p.stem in wanted_map: found_audio.setdefault(p.stem,p)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    fields=["parent_stem","candidate_ids","expected_parent_audio_filename","expected_parent_json_filename",
            "audio_match","audio_path","json_match","json_path","version_path_component","status"]
    n_complete=0
    with out.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for t in wanted:
            stem=t["parent_stem"]; a=found_audio.get(stem); j=found_json.get(stem)
            complete=bool(a and j)
            n_complete+=int(complete)
            version=""
            for part in ((a or j).parts if (a or j) else []):
                if part.lower() in {"v1","v2","v3","v4","v5"}: version=part
            w.writerow({
                "parent_stem":stem,"candidate_ids":t.get("candidate_ids",""),
                "expected_parent_audio_filename":t.get("expected_parent_audio_filename",""),
                "expected_parent_json_filename":t.get("expected_parent_json_filename",""),
                "audio_match":"YES" if a else "NO","audio_path":str(a) if a else "",
                "json_match":"YES" if j else "NO","json_path":str(j) if j else "",
                "version_path_component":version,
                "status":"MATCHED_AUDIO_AND_JSON" if complete else "PARTIAL_MATCH" if (a or j) else "NOT_FOUND"
            })
    print(f"Expected parent recordings: {len(wanted)}")
    print(f"Matched audio+JSON pairs: {n_complete}")
    print(f"Index saved to: {out}")
    print("NOT_FOUND means only that the provided source-root did not contain the basename; it does not prove the files are absent from v2-v5.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
