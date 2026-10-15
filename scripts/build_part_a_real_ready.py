#!/usr/bin/env python3
"""Build a separate Part A manifest from fully reviewed real-recording candidates.

This fails closed unless transcript, source rights/provenance, ASR cross-check,
translation, and word-level timing review are approved. It never edits part_a.jsonl.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,re,sys,unicodedata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sarvam_parta.validator import validate_manifest
PASS={'PASS','APPROVED','PASS_HUMAN','CLEARED','YES'}
PUNCT='।॥.!?！？,，;；:："\'“”‘’()[]{}<>—–-'
def norm(s):return ' '.join(unicodedata.normalize('NFC',str(s or '')).split())
def words(s):
 out=[]
 for x in norm(s).split():
  x=x.strip(PUNCT)
  if x:out.append(x)
 return out
def sha_text(s):return hashlib.sha256(norm(s).encode('utf-8')).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()
def read_jsonl(p):
 if not p.is_file():return []
 out=[]
 for n,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
  if line.strip():
   try:out.append(json.loads(line))
   except json.JSONDecodeError as e:raise ValueError(f'{p}:{n}: invalid JSONL: {e}')
 return out
def read_map(p,key):
 if not p.is_file():return {}
 with p.open('r',encoding='utf-8-sig',newline='') as f:return {r.get(key,''):r for r in csv.DictReader(f)}
def read_translation_map(p):
 result={}
 if not p.is_file():return result
 with p.open('r',encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   try:i=int(r.get('sentence_index') or 0)
   except ValueError:continue
   result.setdefault(r.get('record_id',''),{})[i]=r
 return result
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--root',type=Path,default=ROOT)
 ap.add_argument('--candidate-manifest',type=Path,default=ROOT/'manifests/pilot_candidates.jsonl')
 ap.add_argument('--transcript-review',type=Path,default=ROOT/'manifests/pilot_transcript_review.csv')
 ap.add_argument('--translation-review',type=Path,default=ROOT/'manifests/real_translation_review.csv')
 ap.add_argument('--source-registry',type=Path,default=ROOT/'manifests/pilot_source_files.csv')
 ap.add_argument('--asr-jsonl',type=Path,default=ROOT/'data/real/asr_outputs.jsonl')
 ap.add_argument('--asr-review',type=Path,default=ROOT/'reports/real_asr_comparison.csv')
 ap.add_argument('--alignment-jsonl',type=Path,default=ROOT/'data/real/hindi_word_alignments.jsonl')
 ap.add_argument('--alignment-review',type=Path,default=ROOT/'manifests/real_alignment_review.csv')
 ap.add_argument('--output',type=Path,default=ROOT/'manifests/part_a_real_ready.jsonl')
 ap.add_argument('--report',type=Path,default=ROOT/'reports/part_a_real_readiness.json')
 a=ap.parse_args();root=a.root.resolve()
 candidates=read_jsonl(a.candidate_manifest);transcript_review=read_map(a.transcript_review,'id');source_registry=read_map(a.source_registry,'source_id');asr=read_jsonl(a.asr_jsonl);asr_by={r.get('id'):r for r in asr};asr_review=read_map(a.asr_review,'id');alignments=read_jsonl(a.alignment_jsonl);align_by={r.get('id'):r for r in alignments};align_review=read_map(a.alignment_review,'id');translations=read_translation_map(a.translation_review)
 ready=[];blockers=[];seen=set()
 for c in candidates:
  rid=norm(c.get('id','<unknown>'));why=[]
  if rid in seen:why.append('duplicate candidate id')
  seen.add(rid)
  tr=transcript_review.get(rid,{})
  transcript=norm(tr.get('corrected_hi_text',''))
  if not transcript:why.append('corrected_hi_text is empty')
  if tr.get('transcript_review_status','PENDING').upper() not in PASS:why.append('transcript_review_status is not PASS/APPROVED')
  if tr.get('boundary_complete','').upper() not in {'YES','PASS','APPROVED'}:why.append('boundary_complete must be YES/PASS')
  if tr.get('transcript_faithful','').upper() not in {'YES','PASS','APPROVED'}:why.append('transcript_faithful must be YES/PASS')
  if tr.get('self_contained_meaning','').upper() not in {'YES','PASS','APPROVED'}:why.append('self_contained_meaning must be YES/PASS')
  if tr.get('intelligibility','').upper() not in {'CLEAN','MILD_NOISE','MODERATE_NOISE'}:why.append('intelligibility must be CLEAN, MILD_NOISE or MODERATE_NOISE')
  src=c.get('source',{})
  sr=source_registry.get(rid,{})
  if sr.get('redistribution_review','').upper() not in PASS:why.append('source redistribution/licence review is not approved')
  if sr.get('consent_review','').upper() not in PASS:why.append('source consent review is not approved')
  if sr.get('source_interval_review','').upper() not in PASS:why.append('source-file/parent-interval accounting has not been reviewed')
  if not sr:why.append('source registry row missing')
  srcpath=norm(src.get('source_file',''))
  if not srcpath:why.append('source.source_file is empty')
  if sr and norm(sr.get('local_source_file','')) and norm(sr.get('local_source_file',''))!=srcpath:why.append('source registry local_source_file differs from candidate source_file')
  try:
   source_start=float(src.get('start',0));source_end=float(src.get('end',0))
  except (TypeError,ValueError):
   source_start,source_end=-1,-1;why.append('source start/end are not numeric')
  if sr:
   try:
    if abs(float(sr.get('source_start_seconds','nan'))-source_start)>0.05 or abs(float(sr.get('source_end_seconds','nan'))-source_end)>0.05:why.append('source registry interval differs from candidate source interval')
   except (TypeError,ValueError):why.append('source registry interval is missing or nonnumeric')
  if srcpath:
   p=(root/srcpath).resolve()
   try:p.relative_to(root)
   except ValueError:why.append('source file path escapes project root');p=None
   if p is not None:
    if not p.is_file():why.append('source file missing')
    else:
     expected=src.get('source_sha256') or sr.get('source_file_sha256','')
     if expected and sha_file(p)!=expected:why.append('source file SHA-256 mismatch')
  wavrel=norm(c.get('audio',''))
  wavpath=(root/wavrel).resolve() if wavrel else root/'__missing_audio__'
  if not wavrel or not wavpath.is_file():why.append('normalized candidate WAV is missing')
  else:
   audio_sha=sha_file(wavpath)
   if sr.get('source_sha256') and sr.get('source_sha256')!=src.get('source_sha256'):why.append('candidate and source-registry hashes disagree')
  reviewed_hash=sha_text(transcript) if transcript else ''
  asrrec=asr_by.get(rid)
  if not asrrec or not norm(asrrec.get('transcript_asr','')):why.append('successful ASR transcript is missing')
  elif asrrec.get('audio_sha256')!= (audio_sha if wavpath.is_file() else None):why.append('ASR result is for different audio bytes')
  if asrrec and asrrec.get('reference_text_sha256')!=reviewed_hash:why.append('ASR was compared against a different transcript version; rerun after transcript edits')
  asrr=asr_review.get(rid,{})
  if asrr.get('human_decision','PENDING').upper() not in PASS:why.append('ASR differences are not human-resolved')
  if reviewed_hash and asrr.get('reference_text_sha256')!=reviewed_hash:why.append('ASR review is stale for the current transcript')
  align=align_by.get(rid)
  if not align:why.append('Hindi word-level alignment is missing')
  if align and (align.get('audio_sha256')!=(audio_sha if wavpath.is_file() else None) or align.get('transcript_sha256')!=reviewed_hash):why.append('alignment does not match current audio/transcript hash')
  ar=align_review.get(rid,{})
  if ar.get('timing_review_status','PENDING').upper() not in PASS:why.append('Hindi word-timing review is not approved')
  # Translation rows must cover exactly the transcript sentence segmentation represented in the review queue.
  trrows=translations.get(rid,{})
  sentence_indices=sorted(trrows)
  if not sentence_indices or sentence_indices!=list(range(1,len(sentence_indices)+1)):why.append('translation review rows are missing or sentence indices are not contiguous')
  reviewed_sents=[]
  for i in sentence_indices:
   row=trrows[i];hi=norm(row.get('hi_text_reviewed') or row.get('hi_text_candidate',''));en=norm(row.get('en_text_reviewed',''))
   if row.get('translation_review_status','PENDING').upper() not in PASS:why.append(f'sentence {i}: translation_review_status is not PASS')
   if not en:why.append(f'sentence {i}: en_text_reviewed is empty')
   elif en[-1] not in '.!?。！？':why.append(f'sentence {i}: English sentence lacks final punctuation')
   if not hi:why.append(f'sentence {i}: Hindi sentence text is empty')
   reviewed_sents.append({'hi_text':hi,'en_text':en,'en_alt':[]})
  if transcript and reviewed_sents:
   punctless=lambda x:norm(re.sub(r'[।॥.!?！？,，;；:："\'“”‘’()\[\]{}<>—–-]',' ',x))
   if punctless(' '.join(s['hi_text'] for s in reviewed_sents))!=punctless(transcript):why.append('sentence-level Hindi review rows do not match the corrected full transcript')
  if align and reviewed_hash:
   counts=align.get('sentence_word_counts',[]); aw=align.get('hi_words',[])
   if len(counts)!=len(reviewed_sents):why.append('alignment sentence count differs from translation review count')
   elif sum(counts)!=len(aw):why.append('alignment word count does not match sentence counts')
   else:
    off=0
    for i,s in enumerate(reviewed_sents):
     chunk=aw[off:off+counts[i]];off+=counts[i]
     if [x['w'] for x in chunk]!=words(s['hi_text']):why.append(f'sentence {i+1}: aligned words differ from reviewed Hindi sentence')
     if not chunk:why.append(f'sentence {i+1}: no aligned words')
     else:s['hi_start']=round(float(chunk[0]['start']),4);s['hi_end']=round(float(chunk[-1]['end']),4)
  if why:
   blockers.append({'id':rid,'reasons':why});continue
  dur=float(c['duration']);source={'corpus':src.get('corpus','IndicVoices'),'source_file':srcpath,'start':float(src.get('start',0)),'end':float(src.get('end',dur)),'synthetic':False,'source_sha256':src.get('source_sha256',''),'original_hf_audio_path':src.get('original_hf_audio_path','')}
  ready.append({'id':rid,'audio':wavrel,'duration':dur,'speaker_id':c.get('speaker_id'),'source':source,'sentences':reviewed_sents,'hi_words':[{'w':w['w'],'start':w['start'],'end':w['end']} for w in align['hi_words']],'translation_method':f"Human-reviewed translation draft from {trrows[1].get('translation_model','a documented translation process')}; exact candidates and review decisions archived in real_translation_review.csv"})
 a.report.parent.mkdir(parents=True,exist_ok=True)
 report={'candidate_records':len(candidates),'records_ready':len(ready),'records_blocked':len(blockers),'blockers':blockers,'output_manifest_written':False if blockers else True,'note':'Real-source records remain blocked until rights/consent, transcript, ASR, translation and word timing gates all pass.'}
 a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 if blockers:print(json.dumps(report,ensure_ascii=False,indent=2));print(f'Blocked: {len(blockers)} candidate(s); no ready manifest written.',file=sys.stderr);return 2
 tmp=a.output.with_suffix(a.output.suffix+'.tmp');tmp.parent.mkdir(parents=True,exist_ok=True);tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in ready),encoding='utf-8');tmp.replace(a.output)
 count,errors=validate_manifest(a.output,root,allow_empty=False)
 report.update({'official_format_validation_records':count,'official_format_validation_errors':errors});a.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2));return 3 if errors else 0
if __name__=='__main__':raise SystemExit(main())
