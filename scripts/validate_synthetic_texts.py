#!/usr/bin/env python3
"""Validate the controlled seed bank before spending TTS/API credits."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sarvam_parta.synthetic_tts import load_jsonl, seed_validation_errors, utterance_text, sha256_bytes

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--input",type=Path,default=ROOT/"data/synthetic/hindi_seed_bank_v1_1.jsonl")
 p.add_argument("--report",type=Path,default=ROOT/"reports/synthetic_text_validation.json")
 a=p.parse_args()
 try: rows=load_jsonl(a.input)
 except Exception as exc: print(f"Could not read seed bank: {exc}"); return 2
 errors=[]; ids=set(); durations=[]; tags={}; domains={}
 for line,row in enumerate(rows,1):
  rid=row.get("id")
  if rid in ids: errors.append(f"line {line}: duplicate id {rid}")
  ids.add(rid)
  for e in seed_validation_errors(row): errors.append(f"line {line} ({rid}): {e}")
  try: durations.append(len(utterance_text(row)))
  except Exception: pass
  for tag in row.get("challenge_tags",[]): tags[tag]=tags.get(tag,0)+1
  domain=row.get("domain","unknown"); domains[domain]=domains.get(domain,0)+1
 report={"input":str(a.input.relative_to(ROOT) if a.input.is_relative_to(ROOT) else a.input),"input_sha256":sha256_bytes(a.input.read_bytes()),"rows":len(rows),"unique_ids":len(ids),"errors":errors,"domain_counts":dict(sorted(domains.items())),"challenge_tag_counts":dict(sorted(tags.items())),"status":"PASS" if not errors else "FAIL","note":"This validates seed structure, not bilingual translation quality or TTS pronunciation."}
 a.report.parent.mkdir(parents=True,exist_ok=True); a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 print(json.dumps(report,ensure_ascii=False,indent=2))
 return 0 if not errors else 1
if __name__=="__main__": raise SystemExit(main())
