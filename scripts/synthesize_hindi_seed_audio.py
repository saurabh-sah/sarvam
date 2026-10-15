#!/usr/bin/env python3
"""Synthesize controlled Hindi Part A candidates with Sarvam Bulbul v3.

API outputs are archived and hashed; do not expect a future API call to recreate identical bytes.
This creates an intermediate candidate manifest, NOT the official Part A JSONL.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time, traceback
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sarvam_parta.synthetic_tts import (canonical_json, decode_sarvam_response, load_jsonl,
    normalize_wav_bytes, request_fingerprint, request_payload, seed_validation_errors,
    sha256_bytes, utterance_text)

def write_jsonl_atomic(path:Path, rows:list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    tmp.replace(path)

def load_config(path:Path):
    cfg=json.loads(path.read_text(encoding="utf-8"))
    required=("endpoint","model","language_code","speaker","speech_sample_rate","output_audio_codec","pace","temperature","timeout_seconds","max_retries")
    missing=[k for k in required if k not in cfg]
    if missing: raise ValueError(f"TTS config missing keys: {missing}")
    if cfg["model"] != "bulbul:v3": raise ValueError("Competition pilot config deliberately pins model=bulbul:v3; change only after recording a decision")
    if cfg["language_code"] != "hi-IN": raise ValueError("Hindi source synthesis must use language_code=hi-IN")
    if int(cfg["speech_sample_rate"]) != 24000: raise ValueError("Part A audio must be written at 24000 Hz")
    if not (0.5 <= float(cfg["pace"]) <= 2.0): raise ValueError("Bulbul v3 pace must be in [0.5, 2.0]")
    if not (0.01 <= float(cfg["temperature"]) <= 1.0): raise ValueError("Bulbul v3 temperature must be in [0.01, 1.0]")
    return cfg

def safe_rel(path:Path): return path.resolve().relative_to(ROOT.resolve()).as_posix()

def make_review_csv(path:Path, seeds:dict[str,dict], results:list[dict]):
    # Preserve human-entered reviews when the pipeline is resumed or translation metadata changes.
    prior={}
    if path.is_file():
        with path.open("r",encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                if row.get("id"):
                    prior[row["id"]]=row
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=["id","audio_path","duration_seconds","domain","challenge_tags","tts_input_text","hi_text_candidate","hi_text_reviewed","audio_review_status","transcript_fidelity_status","boundary_status","translation_review_status","reviewer_notes","request_fingerprint","audio_sha256"]
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for rec in sorted(results,key=lambda x:x["id"]):
            seed=seeds.get(rec["id"],{}); old=prior.get(rec["id"],{})
            row={"id":rec["id"],"audio_path":rec["audio_path"],"duration_seconds":rec["duration_seconds"],"domain":seed.get("domain",""),"challenge_tags":";".join(seed.get("challenge_tags",[])),"tts_input_text":rec["tts_input_text"],"hi_text_candidate":" ".join(str(s.get("hi_text","")).strip() for s in seed.get("sentences",[]) if str(s.get("hi_text","")).strip()),"request_fingerprint":rec["request_fingerprint"],"audio_sha256":rec["audio_sha256"]}
            for field in ["hi_text_reviewed","audio_review_status","transcript_fidelity_status","boundary_status","translation_review_status","reviewer_notes"]:
                value=old.get(field)
                if value not in (None,""):
                    row[field]=value
                elif field.endswith("_status"):
                    row[field]="PENDING"
                else:
                    row[field]=""
            if row["translation_review_status"]=="PENDING":
                row["translation_review_status"]=seed.get("translation_review_status","pending_bilingual_review")
            w.writerow(row)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",type=Path,default=ROOT/"data/synthetic/hindi_seed_bank_v1_1.jsonl")
 p.add_argument("--config",type=Path,default=ROOT/"configs/synthetic_tts.json")
 p.add_argument("--output-dir",type=Path,default=ROOT/"data/synthetic/audio")
 p.add_argument("--manifest",type=Path,default=ROOT/"data/synthetic/generated_audio.jsonl")
 p.add_argument("--review-csv",type=Path,default=ROOT/"manifests/synthetic_audio_review.csv")
 p.add_argument("--max-records",type=int,default=3,help="Safety default: synthesize at most 3 new records per invocation")
 p.add_argument("--dry-run",action="store_true",help="Validate and print request plan without making API calls")
 p.add_argument("--force",action="store_true",help="Regenerate even if the exact request fingerprint is already cached")
 a=p.parse_args()
 try:
  seeds=load_jsonl(a.input); cfg=load_config(a.config)
 except Exception as exc: print(f"Configuration/input error: {exc}"); return 2
 errors=[]; seen=set()
 for row in seeds:
  rid=row.get("id")
  if rid in seen: errors.append(f"duplicate id {rid}")
  seen.add(rid)
  errors.extend([f"{rid}: {x}" for x in seed_validation_errors(row)])
 if errors:
  print("Seed bank has validation errors:\n"+"\n".join(errors)); return 2
 old=[]
 if a.manifest.exists():
  try: old=load_jsonl(a.manifest)
  except Exception as exc: print(f"Existing manifest is invalid: {exc}"); return 2
 old_cache={(r.get("id"),r.get("request_fingerprint")):r for r in old}
 api_key=os.environ.get("SARVAM_API_KEY","").strip()
 if not a.dry_run and not api_key:
  print("SARVAM_API_KEY is not set. In PowerShell use $env:SARVAM_API_KEY = '...'; never put the key in a file or command argument.")
  return 2
 a.output_dir.mkdir(parents=True,exist_ok=True)
 new=[]; synthesized=0; planned=[]; errors=[]
 # max-records limits new calls, not cached rows
 for row in seeds:
  rid=row["id"]; text=utterance_text(row); payload=request_payload(text,cfg)
  if len(text)>2500: errors.append({"id":rid,"error":"text exceeds 2500-character Bulbul v3 REST limit"}); continue
  fingerprint=request_fingerprint(rid,payload)
  existing=old_cache.get((rid,fingerprint))
  if existing and not a.force and (ROOT/existing.get("audio_path","")).is_file():
   # Audio can be reused if only the English translation/review metadata changed.
   refreshed=dict(existing)
   refreshed.update({"sentences":row["sentences"],"domain":row["domain"],"challenge_tags":row["challenge_tags"],"translation_review_status":row.get("translation_review_status","pending_bilingual_review"),"seed_record_sha256":sha256_bytes(canonical_json(row).encode("utf-8"))})
   new.append(refreshed); continue
  if a.dry_run:
   if len(planned) >= a.max_records: break
   planned.append({"id":rid,"request_fingerprint":fingerprint,"characters":len(text),"text_preview":text[:95]})
   continue
  if synthesized>=a.max_records: continue
  planned.append({"id":rid,"request_fingerprint":fingerprint,"characters":len(text),"text_preview":text[:95]})
  last_error=None; raw=None; request_id=None
  for attempt in range(int(cfg["max_retries"])+1):
   try:
    response=requests.post(cfg["endpoint"],headers={"api-subscription-key":api_key,"Content-Type":"application/json"},json=payload,timeout=int(cfg["timeout_seconds"]))
    if response.status_code == 429 or response.status_code >= 500:
     if attempt < int(cfg["max_retries"]):
      time.sleep(min(2**attempt,15)); continue
    response.raise_for_status()
    body=response.json(); raw,request_id=decode_sarvam_response(body); last_error=None; break
   except Exception as exc:
    last_error=f"{type(exc).__name__}: {exc}"
    if attempt < int(cfg["max_retries"]): time.sleep(min(2**attempt,15))
  if raw is None:
   errors.append({"id":rid,"request_fingerprint":fingerprint,"error":last_error or "empty audio response"}); continue
  try: wav_bytes,meta=normalize_wav_bytes(raw,int(cfg["speech_sample_rate"]))
  except Exception as exc:
   errors.append({"id":rid,"request_fingerprint":fingerprint,"error":f"audio validation failed: {exc}"}); continue
  if meta["duration_seconds"]>60:
   errors.append({"id":rid,"request_fingerprint":fingerprint,"error":f"synthesized clip exceeds 60s: {meta['duration_seconds']:.3f}"}); continue
  variant_suffix=f"_{time.time_ns()}" if a.force else ""
  outname=f"{rid}_{fingerprint[:10]}{variant_suffix}.wav"; outpath=a.output_dir/outname
  tmp=outpath.with_suffix(".wav.tmp")
  tmp.write_bytes(wav_bytes); tmp.replace(outpath)
  record={"id":rid,"candidate_status":"audio_generated_needs_review","audio_path":safe_rel(outpath),"duration_seconds":round(meta["duration_seconds"],6),"tts_input_text":text,"sentences":row["sentences"],"domain":row["domain"],"challenge_tags":row["challenge_tags"],"source":{"corpus":row["text_source"],"source_file":safe_rel(outpath),"start":0.0,"end":round(meta["duration_seconds"],6),"synthetic":True,"model":cfg["model"],"voice":cfg["speaker"]},"tts_settings":{"model":cfg["model"],"language_code":cfg["language_code"],"speaker":cfg["speaker"],"speech_sample_rate":int(cfg["speech_sample_rate"]),"output_audio_codec":cfg["output_audio_codec"],"pace":float(cfg["pace"]),"temperature":float(cfg["temperature"])},"request_fingerprint":fingerprint,"seed_record_sha256":sha256_bytes(canonical_json(row).encode("utf-8")),"tts_config_sha256":sha256_bytes(canonical_json(cfg).encode("utf-8")),"api_request_id":request_id,"audio_sha256":sha256_bytes(wav_bytes),"sample_rate_hz":meta["sample_rate_hz"],"channels":meta["channels"],"sample_width_bytes":meta["sample_width_bytes"],"source_sample_rate_hz":meta["source_sample_rate_hz"],"audio_review_status":"PENDING","transcript_fidelity_status":"PENDING","boundary_status":"PENDING","translation_review_status":row.get("translation_review_status","pending_bilingual_review")}
  new.append(record); synthesized+=1
 # Preserve previous fingerprints and append new requests; a force run can create another fingerprint-identical record but keep old history by request id+audio hash.
 combined={(r.get("id"),r.get("request_fingerprint"),r.get("audio_sha256")):r for r in old}
 for r in new: combined[(r.get("id"),r.get("request_fingerprint"),r.get("audio_sha256"))]=r
 ordered=sorted(combined.values(),key=lambda r:(r.get("id",""),r.get("request_fingerprint",""),r.get("audio_sha256","")))
 if not a.dry_run: write_jsonl_atomic(a.manifest,ordered); make_review_csv(a.review_csv,{r["id"]:r for r in seeds},ordered)
 print(json.dumps({"seed_records":len(seeds),"cached_or_generated_records":len(ordered),"new_audio_generated":synthesized,"planned_requests":len(planned),"dry_run":a.dry_run,"plan_preview":planned[:10],"errors":errors,"manifest":str(a.manifest),"review_csv":str(a.review_csv),"note":"All generated records remain candidates until audio, transcript fidelity, sentence translations and word-level timestamps have been reviewed/validated."},ensure_ascii=False,indent=2))
 if errors:
  a.report if hasattr(a,'report') else None
  error_path=ROOT/"reports/synthetic_tts_errors.json"
  error_path.parent.mkdir(parents=True,exist_ok=True); error_path.write_text(json.dumps(errors,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
  print(f"Failures recorded at {error_path}")
 return 0 if not errors else 1
if __name__=="__main__": raise SystemExit(main())
