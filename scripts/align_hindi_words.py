#!/usr/bin/env python3
"""Generate candidate Hindi word-level timings with a local Hindi CTC acoustic model.

Requires HF access to ai4bharat/indicwav2vec-hindi, plus torch/transformers/scipy/soundfile.
Timings are candidates requiring audit; a CTC aligner can fit a wrong transcript too.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys, unicodedata
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sarvam_parta.synthetic_tts import load_jsonl
from sarvam_parta.ctc_alignment import viterbi_ctc_forced_align

PUNCT='।॥.!?！？,，;；:："\'“”‘’()[]{}<>—–-'

def sha256_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()

def norm_text(s:str)->str:
 return ' '.join(unicodedata.normalize('NFC',s or '').split())

def tokens_in_sentence(s:str)->list[str]:
 out=[]
 for piece in norm_text(s).split():
  piece=piece.strip(PUNCT)
  if piece: out.append(piece)
 return out

def split_sentences(text:str)->list[str]:
 # Keep punctuation with each sentence. TTS seed texts use Devanagari danda or Western punctuation.
 parts=[x.strip() for x in re.split(r'(?<=[।॥.!?！？])\s+',norm_text(text)) if x.strip()]
 return parts or ([norm_text(text)] if norm_text(text) else [])

def wav_16k(path:Path):
 import soundfile as sf
 from scipy.signal import resample_poly
 data,sr=sf.read(str(path),dtype='float32',always_2d=True)
 if data.size==0 or sr<=0: raise ValueError(f'empty/invalid audio: {path}')
 mono=data.mean(axis=1)
 if sr!=16000:
  from math import gcd
  g=gcd(int(sr),16000); mono=resample_poly(mono,16000//g,int(sr)//g).astype(np.float32)
 if not np.isfinite(mono).all(): raise ValueError('non-finite samples in WAV')
 return mono,16000

def build_text_ids(words,tokenizer):
 ids=[]; spans=[]
 unk=getattr(tokenizer,'unk_token_id',None)
 for word in words:
  encoded=tokenizer(word,add_special_tokens=False).input_ids
  if not encoded: raise ValueError(f'word tokenized to no labels: {word!r}')
  if unk is not None and unk in encoded: raise ValueError(f'word contains out-of-vocabulary characters for aligner: {word!r}')
  start=len(ids); ids.extend(int(x) for x in encoded); spans.append((start,len(ids)))
 return ids,spans

def align_one(path:Path, sentence_texts:list[str], processor, model, device:str):
 import torch
 audio,sr=wav_16k(path)
 duration=len(audio)/sr
 tokenizer=processor.tokenizer
 words=[]; sentence_word_counts=[]
 for sent in sentence_texts:
  ws=tokens_in_sentence(sent)
  if not ws: raise ValueError(f'sentence has no alignable words: {sent!r}')
  words.extend(ws); sentence_word_counts.append(len(ws))
 ids,word_token_spans=build_text_ids(words,tokenizer)
 inputs=processor(audio,sampling_rate=sr,return_tensors='pt')
 input_values=inputs.input_values.to(device)
 with torch.inference_mode(): logits=model(input_values).logits[0]
 log_probs=torch.log_softmax(logits.float(),dim=-1).cpu().numpy()
 blank=getattr(tokenizer,'pad_token_id',None)
 if blank is None: raise ValueError('aligner tokenizer has no pad_token_id; cannot identify CTC blank')
 token_spans=viterbi_ctc_forced_align(log_probs,ids,int(blank))
 frame_seconds=duration/log_probs.shape[0]
 hi_words=[]; issues=[]
 for word,(lo,hi) in zip(words,word_token_spans):
  spans=token_spans[lo:hi]
  start_frame=min(s['start_frame'] for s in spans); end_frame=max(s['end_frame_exclusive'] for s in spans)
  confidence=float(np.mean([s['mean_token_posterior'] for s in spans]))
  start=max(0.0,min(duration,start_frame*frame_seconds))
  end=max(0.0,min(duration,end_frame*frame_seconds))
  if end<=start: issues.append(f'nonpositive span for {word}')
  if confidence<0.05: issues.append(f'low CTC posterior for {word}: {confidence:.4f}')
  hi_words.append({'w':word,'start':round(start,4),'end':round(end,4),'alignment_confidence':round(confidence,5)})
 if len(hi_words)!=len(words): raise ValueError('internal word count mismatch')
 for a,b in zip(hi_words,hi_words[1:]):
  if b['start'] < a['start'] or b['end'] < a['end']: issues.append('timestamps are not monotonic')
 return {'hi_words':hi_words,'sentence_texts':sentence_texts,'sentence_word_counts':sentence_word_counts,'duration_seconds':round(duration,6),'model_frame_count':int(log_probs.shape[0]),'frame_seconds':frame_seconds,'alignment_issues':issues}


def cached_alignment_is_reusable(cached:dict|None, allow_pending:bool, approved:set[str])->bool:
 if cached is None: return False
 if allow_pending: return True
 if cached.get('diagnostic_only',False): return False
 statuses=[
  str(cached.get('audio_review_status','PENDING')).upper(),
  str(cached.get('transcript_review_status','PENDING')).upper()
 ]
 return all(status in approved for status in statuses)

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--generated-manifest',type=Path,default=ROOT/'data/synthetic/generated_audio.jsonl')
 ap.add_argument('--review-csv',type=Path,default=ROOT/'manifests/synthetic_audio_review.csv')
 ap.add_argument('--output',type=Path,default=ROOT/'data/synthetic/hindi_word_alignments.jsonl')
 ap.add_argument('--model-id',default='ai4bharat/indicwav2vec-hindi')
 ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
 ap.add_argument('--max-records',type=int,default=3)
 ap.add_argument('--allow-pending',action='store_true',help='alignment dry-run only; permits the TTS input text when human transcript review is pending')
 ap.add_argument('--force',action='store_true')
 a=ap.parse_args()
 try:
  import torch
  from transformers import AutoModelForCTC, AutoProcessor
 except ImportError as e:
  raise SystemExit('Install requirements-alignment.txt, then rerun. Original import error: '+str(e))
 if not a.generated_manifest.is_file(): raise SystemExit(f'Generated audio manifest not found: {a.generated_manifest}')
 records=load_jsonl(a.generated_manifest)
 reviews={}
 if a.review_csv.is_file():
  with a.review_csv.open('r',encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f): reviews[r.get('id','')]=r
 approved={'PASS','APPROVED','PASS_HUMAN'}
 device='cuda' if a.device=='auto' and torch.cuda.is_available() else ('cpu' if a.device=='auto' else a.device)
 if device=='cuda' and not torch.cuda.is_available(): raise SystemExit('--device cuda requested but torch.cuda.is_available() is False. Use CPU or fix the CUDA-enabled PyTorch environment.')
 old=load_jsonl(a.output) if a.output.exists() else []
 old_by={(x.get('id'),x.get('audio_sha256'),x.get('transcript_sha256'),x.get('aligner_model')):x for x in old}
 todo=[]
 for r in records:
  rev=reviews.get(r['id'],{})
  path=(ROOT/r['audio_path']).resolve()
  if not path.is_file(): print(f"SKIP {r['id']}: missing audio {path}"); continue
  reviewed=norm_text(rev.get('hi_text_reviewed',''))
  transcript=reviewed or norm_text(r.get('tts_input_text',''))
  statuses=[rev.get('audio_review_status','PENDING').upper(),rev.get('transcript_fidelity_status','PENDING').upper(),rev.get('boundary_status','PENDING').upper()]
  if not a.allow_pending and (not reviewed or any(s not in approved for s in statuses)):
   print(f"SKIP {r['id']}: requires PASS audio/transcript/boundary review or --allow-pending for diagnostic alignment (reviewed_text={'present' if reviewed else 'MISSING'}, audio={statuses[0]}, transcript={statuses[1]}, boundary={statuses[2]})")
   continue
  sents=split_sentences(transcript)
  # Prefer the known seed sentence segmentation when the reviewed utterance has matching content.
  seed_sents=[s.get('hi_text','') for s in r.get('sentences',[]) if s.get('hi_text')]
  if not reviewed and seed_sents and len(seed_sents)==len(sents): sents=seed_sents
  transcript_sha=hashlib.sha256(transcript.encode('utf-8')).hexdigest(); audio_sha=sha256_file(path)
  key=(r['id'],audio_sha,transcript_sha,a.model_id)
  cached=old_by.get(key)
  # A diagnostic alignment must not mask a later reviewed run with the same
  # transcript/audio hash. Recompute after the human review gates pass.
  if cached_alignment_is_reusable(cached, a.allow_pending, approved) and not a.force:
   continue
  todo.append((r,rev,path,transcript,sents,transcript_sha,audio_sha,key))
  if len(todo)>=a.max_records: break
 if not todo:
  print('No records need alignment; no alignment file was created or updated.')
  print('For a diagnostic smoke test only, run: python scripts/align_hindi_words.py --max-records 3 --allow-pending')
  print('For final alignment, review the audio, set hi_text_reviewed, set the three review statuses to PASS only after verification, then rerun without --allow-pending.')
  return 0
 print(f'Loading Hindi CTC aligner {a.model_id} on {device}; aligning {len(todo)} records. First run downloads model weights if permitted.')
 processor=AutoProcessor.from_pretrained(a.model_id)
 model=AutoModelForCTC.from_pretrained(a.model_id).to(device); model.eval()
 results=list(old)
 for r,rev,path,transcript,sents,transcript_sha,audio_sha,key in todo:
  try:
   aligned=align_one(path,sents,processor,model,device)
   rec={'id':r['id'],'audio_path':r['audio_path'],'audio_sha256':audio_sha,'transcript':transcript,'transcript_sha256':transcript_sha,'aligner_model':a.model_id,'aligner_method':'CTC Viterbi forced alignment on Hindi CTC posterior','alignment_status':'DIAGNOSTIC_ONLY' if a.allow_pending else 'CANDIDATE_PENDING_MANUAL_AUDIT','diagnostic_only':bool(a.allow_pending),'transcript_review_status':rev.get('transcript_fidelity_status','PENDING'),'audio_review_status':rev.get('audio_review_status','PENDING'),**aligned}
   # Preserve confidence diagnostics separately; final Part A hi_words must contain only w/start/end.
   rec['word_alignment_details']=aligned['hi_words']
   rec['hi_words']=[{'w':w['w'],'start':w['start'],'end':w['end']} for w in aligned['hi_words']]
   results=[x for x in results if (x.get('id'),x.get('audio_sha256'),x.get('transcript_sha256'),x.get('aligner_model'))!=key]
   results.append(rec)
   tmp=a.output.with_suffix(a.output.suffix+'.tmp'); tmp.parent.mkdir(parents=True,exist_ok=True)
   tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in sorted(results,key=lambda x:x.get('id',''))),encoding='utf-8'); tmp.replace(a.output)
   print(f"ALIGNED {r['id']}: {len(rec['hi_words'])} words; {len(rec['alignment_issues'])} QA flags; manual timing audit still required")
  except Exception as e:
   print(f"ALIGNMENT FAILED {r['id']}: {type(e).__name__}: {e}")
 return 0
if __name__=='__main__': main()
