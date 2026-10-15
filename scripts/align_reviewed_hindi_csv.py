#!/usr/bin/env python3
"""Generate candidate Hindi word-level timings for reviewed real-data CSV rows."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from align_hindi_words import align_one, norm_text, split_sentences, sha256_file

def read_jsonl(p):
 if not p.is_file():return []
 return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def sha_text(x):return hashlib.sha256(norm_text(x).encode('utf-8')).hexdigest()
def write_jsonl(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8');tmp.replace(p)
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--input-csv',type=Path,default=ROOT/'manifests/pilot_transcript_review.csv')
 ap.add_argument('--output',type=Path,default=ROOT/'data/real/hindi_word_alignments.jsonl')
 ap.add_argument('--root',type=Path,default=ROOT)
 ap.add_argument('--audio-column',default='wav_path')
 ap.add_argument('--transcript-column',default='corrected_hi_text')
 ap.add_argument('--status-column',default='transcript_review_status')
 ap.add_argument('--model-id',default='ai4bharat/indicwav2vec-hindi')
 ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
 ap.add_argument('--max-records',type=int,default=3)
 ap.add_argument('--allow-pending',action='store_true',help='diagnostic only; do not use for final records')
 ap.add_argument('--force',action='store_true')
 a=ap.parse_args()
 if not a.input_csv.is_file():print(f'Input CSV missing: {a.input_csv}',file=sys.stderr);return 2
 with a.input_csv.open('r',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 approved={'PASS','APPROVED','PASS_HUMAN'};todo=[];old=read_jsonl(a.output)
 old_by={(r.get('id'),r.get('audio_sha256'),r.get('transcript_sha256'),r.get('aligner_model')):r for r in old}
 for r in rows:
  rid=norm_text(r.get('id',''));transcript=norm_text(r.get(a.transcript_column,''));av=norm_text(r.get(a.audio_column,''))
  if not rid or not transcript or not av:continue
  if not a.allow_pending and r.get(a.status_column,'').upper() not in approved:
   print(f'SKIP {rid}: {a.status_column} must be PASS; use --allow-pending only for diagnostics');continue
  audio=(a.root/av).resolve() if not Path(av).is_absolute() else Path(av)
  if not audio.is_file():print(f'SKIP {rid}: audio missing: {audio}');continue
  ash=sha256_file(audio);th=sha_text(transcript);cachekey=(rid,ash,th,a.model_id)
  if cachekey in old_by and not a.force:continue
  todo.append((rid,transcript,audio,ash,th,cachekey,r.get(a.status_column,'PENDING')))
  if len(todo)>=a.max_records:break
 if not todo:print('No rows need alignment; check transcript review statuses, audio paths, cache and --max-records.');return 0
 try:
  import torch
  from transformers import AutoModelForCTC,AutoProcessor
 except ImportError as e:raise SystemExit('Install requirements-alignment.txt with a compatible PyTorch build. '+str(e))
 device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
 if device=='cuda' and not torch.cuda.is_available():raise SystemExit('CUDA requested but unavailable; use --device cpu.')
 print(f'Loading {a.model_id} on {device} to align {len(todo)} real-data candidate(s).')
 processor=AutoProcessor.from_pretrained(a.model_id);model=AutoModelForCTC.from_pretrained(a.model_id).to(device);model.eval()
 results=list(old)
 for rid,transcript,audio,ash,th,cachekey,status in todo:
  try:
   sents=split_sentences(transcript);aligned=align_one(audio,sents,processor,model,device)
   item={'id':rid,'audio_path':audio.relative_to(a.root.resolve()).as_posix() if audio.is_relative_to(a.root.resolve()) else str(audio),'audio_sha256':ash,'transcript':transcript,'transcript_sha256':th,'aligner_model':a.model_id,'aligner_method':'CTC Viterbi forced alignment on Hindi CTC posterior','alignment_status':'CANDIDATE_PENDING_MANUAL_AUDIT','transcript_review_status':status,'audio_review_status':'FROM_REAL_DATA_REVIEW','word_alignment_details':aligned['hi_words'],'hi_words':[{'w':w['w'],'start':w['start'],'end':w['end']} for w in aligned['hi_words']],'sentence_texts':aligned['sentence_texts'],'sentence_word_counts':aligned['sentence_word_counts'],'duration_seconds':aligned['duration_seconds'],'model_frame_count':aligned['model_frame_count'],'frame_seconds':aligned['frame_seconds'],'alignment_issues':aligned['alignment_issues']}
   results=[x for x in results if (x.get('id'),x.get('audio_sha256'),x.get('transcript_sha256'),x.get('aligner_model'))!=cachekey];results.append(item);write_jsonl(a.output,sorted(results,key=lambda x:x.get('id','')))
   print(f'ALIGNED {rid}: {len(item["hi_words"])} words; {len(item["alignment_issues"])} flags; manual audit required')
  except Exception as e:print(f'ALIGNMENT FAILED {rid}: {type(e).__name__}: {e}',file=sys.stderr)
 return 0
if __name__=='__main__':raise SystemExit(main())
