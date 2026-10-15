#!/usr/bin/env python3
"""Export one editable review row per Hindi alignment candidate without clobbering edits."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read_jsonl(p):
 if not p.is_file():
  raise FileNotFoundError(p)
 return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--input',type=Path,default=ROOT/'data/synthetic/hindi_word_alignments.jsonl')
 ap.add_argument('--output',type=Path,default=ROOT/'manifests/hindi_alignment_review.csv')
 ap.add_argument('--force',action='store_true')
 a=ap.parse_args()
 existing={}
 if a.output.exists() and not a.force:
  with a.output.open('r',encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f): existing[r.get('id','')]=r
 if not a.input.is_file():
  print('Alignment candidates do not exist yet; no alignment file was written. This is expected if align_hindi_words.py skipped every record because review statuses are PENDING.', file=sys.stderr)
  print(f'Expected alignment input: {a.input}', file=sys.stderr)
  print('For a diagnostic smoke test only, run: python scripts/align_hindi_words.py --max-records 3 --allow-pending', file=sys.stderr)
  print('Then rerun this exporter. Do not use diagnostic alignments in final Part A. For final alignment, review audio/transcript/boundaries, fill hi_text_reviewed, and rerun the aligner without --allow-pending.', file=sys.stderr)
  return 2
 rows=[]
 for x in read_jsonl(a.input):
  old=existing.get(x['id'],{})
  hi_words=x.get('hi_words',[])
  low=[w for w in x.get('word_alignment_details',x.get('hi_words',[])) if float(w.get('alignment_confidence',1))<0.05]
  item={'id':x['id'],'audio_path':x['audio_path'],'transcript':x.get('transcript',''),'transcript_sha256':x.get('transcript_sha256',''),'word_count':len(hi_words),'alignment_flags':';'.join(x.get('alignment_issues',[])),'low_confidence_words':';'.join(w['w'] for w in low),'timing_review_status':old.get('timing_review_status','PENDING'),'reviewer_notes':old.get('reviewer_notes',''),'aligner_model':x.get('aligner_model','')}
  rows.append(item)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 fields=['id','audio_path','transcript','transcript_sha256','word_count','alignment_flags','low_confidence_words','timing_review_status','reviewer_notes','aligner_model']
 with a.output.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
 print(json.dumps({'alignment_records':len(rows),'output':str(a.output),'manual_fields':['timing_review_status','reviewer_notes'],'warning':'Alignment values are candidates; check flagged words and a sample across beginning/middle/end.'},ensure_ascii=False,indent=2))
if __name__=='__main__': raise SystemExit(main())
