#!/usr/bin/env python3
"""Build a separate Part A JSONL only from fully reviewed synthetic candidates.

This script intentionally fails closed. It never appends to manifests/part_a.jsonl.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, unicodedata, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sarvam_parta.validator import validate_manifest

PUNCT='।॥.!?！？,，;；:："\'“”‘’()[]{}<>—–-'
PASS={'PASS','APPROVED','PASS_HUMAN'}
def read_jsonl(p:Path):
 if not p.is_file(): return []
 out=[]
 for n,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
  if line.strip():
   try: out.append(json.loads(line))
   except json.JSONDecodeError as e: raise ValueError(f'{p}:{n}: invalid JSONL: {e}')
 return out
def read_csv_map(p:Path,key:str):
 if not p.is_file(): return {}
 with p.open('r',encoding='utf-8-sig',newline='') as f: return {r.get(key,''):r for r in csv.DictReader(f)}
def norm(s): return ' '.join(unicodedata.normalize('NFC',str(s or '')).split())
def words(s):
 out=[]
 for x in norm(s).split():
  x=x.strip(PUNCT)
  if x:out.append(x)
 return out
def sha256_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--root',type=Path,default=ROOT,help='project/data root; mainly useful for isolated tests')
 ap.add_argument('--generated-manifest',type=Path,default=ROOT/'data/synthetic/generated_audio.jsonl')
 ap.add_argument('--audio-review',type=Path,default=ROOT/'manifests/synthetic_audio_review.csv')
 ap.add_argument('--translation-review',type=Path,default=ROOT/'manifests/synthetic_translation_review.csv')
 ap.add_argument('--asr-jsonl',type=Path,default=ROOT/'data/synthetic/asr_outputs.jsonl')
 ap.add_argument('--asr-review-csv',type=Path,default=ROOT/'reports/synthetic_asr_comparison.csv')
 ap.add_argument('--alignment-jsonl',type=Path,default=ROOT/'data/synthetic/hindi_word_alignments.jsonl')
 ap.add_argument('--alignment-review',type=Path,default=ROOT/'manifests/hindi_alignment_review.csv')
 ap.add_argument('--output',type=Path,default=ROOT/'manifests/part_a_synthetic_ready.jsonl')
 ap.add_argument('--report',type=Path,default=ROOT/'reports/part_a_synthetic_readiness.json')
 a=ap.parse_args()
 data_root=a.root.resolve()
 generated=read_jsonl(a.generated_manifest); asr=read_jsonl(a.asr_jsonl); aligns=read_jsonl(a.alignment_jsonl)
 audio_review=read_csv_map(a.audio_review,'id'); trans_rows={}
 if a.translation_review.is_file():
  with a.translation_review.open('r',encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f): trans_rows.setdefault(r.get('record_id',''),{})[int(r.get('sentence_index') or 0)]=r
 asr_review=read_csv_map(a.asr_review_csv,'id'); align_review=read_csv_map(a.alignment_review,'id')
 asr_by_id={r.get('id'):r for r in asr}; align_by_id={r.get('id'):r for r in aligns}
 final=[]; blockers=[]; warnings=[]
 for rec in generated:
  rid=rec.get('id','<unknown>'); reasons=[]
  rev=audio_review.get(rid,{})
  for field in ['audio_review_status','transcript_fidelity_status','boundary_status']:
   if str(rev.get(field,'PENDING')).upper() not in PASS: reasons.append(f'{field} is not PASS/APPROVED')
  reviewed_full=norm(rev.get('hi_text_reviewed',''))
  if not reviewed_full: reasons.append('hi_text_reviewed is empty')
  path=(data_root/rec.get('audio_path','')).resolve()
  if not path.is_file(): reasons.append('audio file missing')
  else:
   actual_sha=sha256_file(path)
   if rec.get('audio_sha256') and actual_sha!=rec.get('audio_sha256'): reasons.append('audio SHA-256 differs from generation manifest')
  asr_rec=asr_by_id.get(rid)
  if not asr_rec: reasons.append('no successful ASR result for record')
  elif path.is_file() and asr_rec.get('audio_sha256')!=sha256_file(path): reasons.append('ASR result is for a different audio hash')
  reviewed_hash=hashlib.sha256(reviewed_full.encode('utf-8')).hexdigest() if reviewed_full else ''
  if asr_rec and asr_rec.get('reference_text_sha256') != reviewed_hash: reasons.append('ASR reference transcript hash differs from the human-reviewed transcript; rerun ASR audit after transcript edits')
  asrv=asr_review.get(rid,{})
  if str(asrv.get('human_decision','PENDING')).upper() not in PASS: reasons.append('ASR comparison has not been human-resolved')
  if reviewed_hash and asrv.get('reference_text_sha256') != reviewed_hash: reasons.append('ASR review decision is for a different/unverified reference transcript version')
  align=align_by_id.get(rid)
  if not align: reasons.append('word alignment missing')
  elif path.is_file() and align.get('audio_sha256')!=sha256_file(path): reasons.append('alignment is for a different audio hash')
  if align and reviewed_full and align.get('transcript_sha256')!=hashlib.sha256(reviewed_full.encode('utf-8')).hexdigest(): reasons.append('alignment transcript hash differs from reviewed transcript; realign after transcript edits')
  arv=align_review.get(rid,{})
  if str(arv.get('timing_review_status','PENDING')).upper() not in PASS: reasons.append('word-timing review is not PASS/APPROVED')
  seg_rows=trans_rows.get(rid,{})
  if not rec.get('sentences'): reasons.append('generated record has no sentence candidates')
  sentence_count=len(rec.get('sentences',[]))
  if len(seg_rows)!=sentence_count: reasons.append(f'translation review has {len(seg_rows)} sentence rows; expected {sentence_count}')
  reviewed_sentences=[]
  for i in range(1,sentence_count+1):
   tr=seg_rows.get(i,{})
   htext=norm(tr.get('hi_text_reviewed') or tr.get('hi_text_candidate') or rec['sentences'][i-1].get('hi_text',''))
   etext=norm(tr.get('en_text_reviewed',''))
   if str(tr.get('translation_review_status','PENDING')).upper() not in PASS: reasons.append(f'sentence {i}: translation review not PASS/APPROVED')
   if not htext: reasons.append(f'sentence {i}: Hindi text empty')
   if not etext: reasons.append(f'sentence {i}: reviewed English translation empty')
   elif etext[-1] not in '.!?。！？': reasons.append(f'sentence {i}: English translation lacks sentence-final punctuation')
   reviewed_sentences.append({'hi_text':htext,'en_text':etext,'en_alt':[]})
  if reviewed_full and reviewed_sentences:
   merged=' '.join(s['hi_text'] for s in reviewed_sentences)
   if norm(re.sub(r'[।॥.!?！？,，;；:："\'“”‘’()\[\]{}<>—–-]',' ',merged)) != norm(re.sub(r'[।॥.!?！？,，;；:："\'“”‘’()\[\]{}<>—–-]',' ',reviewed_full)):
    reasons.append('reviewed sentence-level Hindi text does not match reviewed utterance transcript')
  if align and not reasons:
   count_list=align.get('sentence_word_counts',[])
   hi_words=align.get('hi_words',[])
   if len(count_list)!=sentence_count: reasons.append('alignment sentence segmentation count differs from translation review')
   elif sum(count_list)!=len(hi_words): reasons.append('alignment word count does not equal sentence word counts')
   else:
    offset=0
    for i,s in enumerate(reviewed_sentences):
     n=count_list[i]; chunk=hi_words[offset:offset+n]; expected=words(s['hi_text']); actual=[w['w'] for w in chunk]
     if expected!=actual: reasons.append(f'sentence {i+1}: reviewed Hindi tokens differ from aligned word tokens')
     if not chunk: reasons.append(f'sentence {i+1}: no aligned words')
     else:
      s['hi_start']=round(float(chunk[0]['start']),4); s['hi_end']=round(float(chunk[-1]['end']),4)
     offset+=n
  if reasons:
   blockers.append({'id':rid,'reasons':reasons}); continue
  dur=float(rec.get('duration_seconds',0))
  source=rec.get('source',{})
  final_rec={'id':rid,'audio':rec['audio_path'],'duration':dur,'speaker_id':f"synthetic:{source.get('model','bulbul:v3')}:{source.get('voice','shubh')}",
   'source':{'corpus':source.get('corpus','controlled_seed_bank_v1_1'),'source_file':source.get('source_file',rec['audio_path']),'start':0.0,'end':dur,'synthetic':True,'model':source.get('model','bulbul:v3'),'voice':source.get('voice','shubh'),'source_file_duration':dur},
   'sentences':reviewed_sentences,'hi_words':[{'w':w['w'],'start':w['start'],'end':w['end']} for w in align['hi_words']],
   'translation_method':'human-reviewed controlled bilingual seed targets; exact translations archived in sentence review sheet'}
  final.append(final_rec)
 a.report.parent.mkdir(parents=True,exist_ok=True)
 report={'generated_candidate_records':len(generated),'records_ready':len(final),'records_blocked':len(blockers),'blockers':blockers,'warnings':warnings,'output_manifest_written':False if blockers else True,'note':'This output is separate from manifests/part_a.jsonl. Do not merge until the full Part A release audit and source-hour/license checks pass.'}
 a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 if blockers:
  print(json.dumps(report,ensure_ascii=False,indent=2)); print(f"Blocked: {len(blockers)} record(s). No ready manifest written. Fix review gates and rerun; report at {a.report}.",file=sys.stderr); return 2
 tmp=a.output.with_suffix(a.output.suffix+'.tmp'); tmp.parent.mkdir(parents=True,exist_ok=True)
 tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in final),encoding='utf-8'); tmp.replace(a.output)
 count,errors=validate_manifest(a.output,data_root,allow_empty=False)
 report.update({'official_format_validation_records':count,'official_format_validation_errors':errors})
 a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
 if errors: return 3
 return 0
if __name__=='__main__': raise SystemExit(main())
