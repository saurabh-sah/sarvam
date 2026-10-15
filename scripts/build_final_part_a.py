#!/usr/bin/env python3
"""Assemble the final Part A manifest from approved real and synthetic branches."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sarvam_parta.validator import validate_manifest,read_jsonl
from sarvam_parta.hours import audit_hours

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--root',type=Path,default=ROOT)
 ap.add_argument('--synthetic-ready',type=Path,default=ROOT/'manifests/part_a_synthetic_ready.jsonl')
 ap.add_argument('--real-ready',type=Path,default=ROOT/'manifests/part_a_real_ready.jsonl')
 ap.add_argument('--output',type=Path,default=ROOT/'manifests/part_a.jsonl')
 ap.add_argument('--report',type=Path,default=ROOT/'reports/final_part_a_release_audit.json')
 ap.add_argument('--max-hours',type=float,default=200.0)
 a=ap.parse_args();root=a.root.resolve();inputs=[a.synthetic_ready,a.real_ready];blockers=[];rows=[];seen=set()
 for p in inputs:
  if not p.is_file():blockers.append(f'required approved branch manifest is missing: {p}');continue
  for line_no,r in read_jsonl(p):
   rid=r.get('id','')
   if rid in seen:blockers.append(f'duplicate id across branches: {rid}')
   seen.add(rid);rows.append(r)
 a.report.parent.mkdir(parents=True,exist_ok=True)
 if blockers:
  report={'synthetic_ready_manifest':str(a.synthetic_ready),'real_ready_manifest':str(a.real_ready),'records':len(rows),'blockers':blockers,'final_manifest_written':False}
  a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2),file=sys.stderr);return 2
 tmp=a.output.with_suffix(a.output.suffix+'.tmp');tmp.parent.mkdir(parents=True,exist_ok=True)
 tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8')
 count,errors=validate_manifest(tmp,root,allow_empty=False)
 hour_report=audit_hours(tmp)
 if errors:blockers.extend(errors)
 if hour_report['combined_hours_estimate']>a.max_hours:blockers.append(f"combined source hours {hour_report['combined_hours_estimate']:.4f} exceed cap {a.max_hours:.1f}")
 report={'records':count,'manifest_validation_errors':errors,'hour_audit':hour_report,'max_hours':a.max_hours,'blockers':blockers,'final_manifest_written':not blockers,'output':str(a.output) if not blockers else None}
 a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 if blockers:
  tmp.unlink(missing_ok=True);print(json.dumps(report,ensure_ascii=False,indent=2),file=sys.stderr);return 3
 tmp.replace(a.output);print(json.dumps(report,ensure_ascii=False,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
