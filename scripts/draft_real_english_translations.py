#!/usr/bin/env python3
"""Draft sentence-level English translations for reviewed real Hindi utterances.

Calls Sarvam Chat Completions only when executed without --dry-run. Drafts remain
PENDING for bilingual review; model output is not a final translation label.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, sys, time, unicodedata
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
ENDPOINT='https://api.sarvam.ai/v1/chat/completions'
MODEL='sarvam-105b'
PROMPT_VERSION='part-a-hi-en-context-v1'
APPROVED={'PASS','APPROVED','PASS_HUMAN'}
PUNCT='।॥.!?！？'
SYSTEM_PROMPT=(
    'You translate Hindi speech transcripts into accurate, natural English for a speech-to-speech translation dataset. '
    'Use the whole utterance as context and return one English translation per provided Hindi sentence in the same order. '
    'Preserve who did what to whom, negation, conditions, names, places, organisations, product names, dates, times, IDs, every digit in phone/account/reference numbers, and monetary units such as lakh and crore. '
    'For self-corrections, express the final corrected meaning; never leave the abandoned value/location as the final asserted fact. '
    'English words mixed into Hindi must remain semantically correct. Do not invent details. Use natural spoken English with sentence-final punctuation. '
    'Return only a JSON object with this shape: {"translations":[{"sentence_index":1,"en_text":"..."}]}.'
)

def text_norm(s:str)->str:
    return ' '.join(unicodedata.normalize('NFC',str(s or '')).split())
def sha_text(s:str)->str:
    return hashlib.sha256(text_norm(s).encode('utf-8')).hexdigest()
def split_sentences(text:str)->list[str]:
    text=text_norm(text)
    if not text: return []
    parts=[p.strip() for p in re.split(r'(?<=[।॥.!?！？])\s+',text) if p.strip()]
    if not parts: parts=[text]
    if parts[-1][-1] not in PUNCT: parts[-1]+='।'
    return parts
def read_jsonl(path:Path):
    if not path.is_file(): return []
    out=[]
    for n,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        if line.strip():
            try: out.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f'{path}:{n}: invalid JSONL: {e}')
    return out
def write_jsonl(path:Path,rows:list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8'); tmp.replace(path)
def read_csv(path:Path):
    if not path.is_file(): return []
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def atomic_csv(path:Path,rows:list[dict],fields:list[str]):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(path)
def parse_response(body:dict, expected_count:int)->list[str]:
    try: content=body['choices'][0]['message']['content']
    except (KeyError,IndexError,TypeError) as e: raise ValueError(f'Chat completion missing message content; response keys={list(body)}') from e
    try: parsed=json.loads(content)
    except json.JSONDecodeError as e: raise ValueError(f'Model response was not valid JSON: {content[:500]!r}') from e
    translations=parsed.get('translations')
    if not isinstance(translations,list) or len(translations)!=expected_count: raise ValueError(f'Expected exactly {expected_count} translations; got {len(translations) if isinstance(translations,list) else type(translations).__name__}')
    result=[]
    for i,item in enumerate(translations,1):
        if not isinstance(item,dict) or int(item.get('sentence_index',-1))!=i: raise ValueError(f'Translation indices must be 1..N in order; item {i}: {item!r}')
        en=text_norm(item.get('en_text',''))
        if not en: raise ValueError(f'Empty English translation for sentence {i}')
        if en[-1] not in '.!?。！？': en+='.'
        result.append(en)
    return result

def call_chat(api_key:str, full_text:str, sentences:list[str], timeout:int, retries:int)->tuple[list[str],dict]:
    payload={'model':MODEL,'temperature':0.1,'max_tokens':1200,'response_format':{'type':'json_object'},'messages':[
        {'role':'system','content':SYSTEM_PROMPT},
        {'role':'user','content':json.dumps({'full_hindi_utterance':full_text,'sentence_list':sentences,'instruction':'Return exactly one translation per sentence, in order. Use full utterance context, especially for corrections.'},ensure_ascii=False)}
    ]}
    last=''
    for attempt in range(retries+1):
        try:
            resp=requests.post(ENDPOINT,headers={'api-subscription-key':api_key,'Content-Type':'application/json'},json=payload,timeout=timeout)
            if (resp.status_code==429 or resp.status_code>=500) and attempt<retries:
                time.sleep(min(2**attempt,12));continue
            resp.raise_for_status();body=resp.json();return parse_response(body,len(sentences)),body
        except Exception as e:
            last=f'{type(e).__name__}: {e}'
            if attempt<retries:time.sleep(min(2**attempt,12))
    raise RuntimeError(last or 'translation API request failed')

def risk_flags(tags:str, text:str)->list[str]:
    tags_lower=tags.lower(); out=[]
    if any(x in tags_lower for x in ['self_correction','address_correction']):out.append('CHECK_SELF_CORRECTION')
    if any(x in tags_lower for x in ['amount','digits','account_number','phone_number','date','time','entity','lakh','otp']):out.append('CHECK_ENTITIES_NUMBERS_DATE')
    if any(x in text for x in ['नहीं','मत','बिना','अगर','तभी','जब तक']):out.append('CHECK_NEGATION_OR_CONDITION')
    return out

def main()->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-csv',type=Path,default=ROOT/'manifests/pilot_transcript_review.csv')
    ap.add_argument('--output-csv',type=Path,default=ROOT/'manifests/real_translation_review.csv')
    ap.add_argument('--cache-jsonl',type=Path,default=ROOT/'data/translation/english_draft_cache.jsonl')
    ap.add_argument('--text-column',default='corrected_hi_text')
    ap.add_argument('--status-column',default='transcript_review_status')
    ap.add_argument('--max-records',type=int,default=3,help='maximum NEW translation API calls; cache hits do not count')
    ap.add_argument('--timeout',type=int,default=90)
    ap.add_argument('--retries',type=int,default=3)
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--force',action='store_true',help='re-request translations for unchanged input; use sparingly')
    a=ap.parse_args()
    if not a.input_csv.is_file(): print(f'Input transcript review CSV not found: {a.input_csv}',file=sys.stderr);return 2
    inputs=read_csv(a.input_csv)
    existing_cache=read_jsonl(a.cache_jsonl);cache={(x.get('record_id'),x.get('source_text_sha256'),x.get('prompt_version')):x for x in existing_cache if isinstance(x.get('translations'),list)}
    old_review=read_csv(a.output_csv);old_by_key={(r.get('record_id'),r.get('sentence_index'),r.get('source_text_sha256')):r for r in old_review}
    key=os.environ.get('SARVAM_API_KEY','').strip(); new_calls=0; draft_rows=[]; cache_rows=list(existing_cache); processed_ids=set(); planned=[]
    accepted=[];blocked=0
    for row in inputs:
        rid=text_norm(row.get('id',''))
        if not rid: continue
        if row.get(a.status_column,'').upper() not in APPROVED:
            blocked+=1;continue
        full=text_norm(row.get(a.text_column,''))
        if not full: blocked+=1; continue
        sents=split_sentences(full)
        if not sents: blocked+=1;continue
        th=sha_text(full); cache_key=(rid,th,PROMPT_VERSION); prior=cache.get(cache_key)
        if prior and not a.force:
            en_sents=prior['translations'];body_meta={'request_id':prior.get('request_id'),'model':prior.get('model',MODEL),'cached':True}
        else:
            if new_calls>=a.max_records:
                planned.append({'id':rid,'status':'NOT_RUN_MAX_RECORDS','sentence_count':len(sents)});continue
            planned.append({'id':rid,'status':'PLANNED','sentence_count':len(sents),'source_text_sha256':th})
            if a.dry_run:
                new_calls+=1;continue
            if not key: print('ERROR: SARVAM_API_KEY is not set. Do not put keys in source code or chat.',file=sys.stderr);return 2
            try:
                en_sents,body=call_chat(key,full,sents,a.timeout,a.retries)
                entry={'record_id':rid,'source_text_sha256':th,'prompt_version':PROMPT_VERSION,'model':MODEL,'request_id':body.get('id') or body.get('request_id'),'full_hindi_utterance':full,'hi_sentences':sents,'translations':en_sents,'raw_model_content':body.get('choices',[{}])[0].get('message',{}).get('content','')}
                cache_rows=[x for x in cache_rows if (x.get('record_id'),x.get('source_text_sha256'),x.get('prompt_version'))!=cache_key];cache_rows.append(entry);write_jsonl(a.cache_jsonl,cache_rows);new_calls+=1;body_meta={'request_id':entry['request_id'],'model':MODEL,'cached':False}
            except Exception as e:
                print(f'TRANSLATION FAILED {rid}: {type(e).__name__}: {e}',file=sys.stderr);continue
        processed_ids.add(rid);accepted.append(rid)
        tags=row.get('challenge_tags') or row.get('task_name') or ''
        if not isinstance(tags,str):tags=';'.join(tags) if isinstance(tags,list) else str(tags)
        for i,(hi,en) in enumerate(zip(sents,en_sents),1):
            old=old_by_key.get((rid,str(i),th),{})
            draft_rows.append({'record_id':rid,'sentence_index':i,'domain':row.get('task_name','real_recording'),'challenge_tags':tags,'hi_text_candidate':hi,'hi_text_reviewed':old.get('hi_text_reviewed') or hi,'en_text_candidate':en,'en_text_reviewed':old.get('en_text_reviewed',''),'translation_review_status':old.get('translation_review_status') or 'PENDING','risk_flags':';'.join(risk_flags(tags,hi)),'reviewer_notes':old.get('reviewer_notes') or 'Machine-generated translation draft; verify against full utterance and exact entities.','source_text_sha256':th,'translation_model':body_meta.get('model',MODEL),'translation_request_id':body_meta.get('request_id') or ''})
    # Preserve old rows for IDs not successfully regenerated; do not carry reviewer decisions to changed transcript hashes.
    current_keys={(r['record_id'],str(r['sentence_index']),r['source_text_sha256']) for r in draft_rows}
    for old in old_review:
        if old.get('record_id') not in processed_ids:
            draft_rows.append(old)
    fields=['record_id','sentence_index','domain','challenge_tags','hi_text_candidate','hi_text_reviewed','en_text_candidate','en_text_reviewed','translation_review_status','risk_flags','reviewer_notes','source_text_sha256','translation_model','translation_request_id']
    # Avoid duplicates when the same record/sentence was processed from a repeated input row.
    dedup={ (r.get('record_id'),str(r.get('sentence_index')),r.get('source_text_sha256')):r for r in draft_rows }
    rows=list(dedup.values())
    if not a.dry_run: atomic_csv(a.output_csv,rows,fields)
    print(json.dumps({'input_rows':len(inputs),'approved_transcripts_drafted_or_cached':len(accepted),'blocked_or_unreviewed_input_rows':blocked,'new_api_calls_or_dry_run_plans':new_calls,'dry_run':a.dry_run,'planned':planned,'output_csv':str(a.output_csv),'cache_jsonl':str(a.cache_jsonl),'note':'Translations are candidates only; the human en_text_reviewed and translation_review_status fields control admission to Part A.'},ensure_ascii=False,indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
