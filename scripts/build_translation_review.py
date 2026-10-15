#!/usr/bin/env python3
"""Create an editable sentence-by-sentence English translation review queue."""
from __future__ import annotations
import argparse, csv, json, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sarvam_parta.synthetic_tts import load_jsonl

# Human-audited risk notes. These flag review targets; they are not automatic corrections.
KNOWN_NOTES={
 "synhi-0004":"SELF_CORRECTION: Hindi first gives a number ending in नौ, then corrects it to जीरो. Check whether English targets convey the final corrected meaning without making the abandoned digit sound final.",
 "synhi-0010":"RELATIVE_TIME: Hindi uses कल plus future अपलोड हो जाएगी. English candidate was revised from yesterday to tomorrow evening; verify with a bilingual reviewer.",
 "synhi-0012":"SELF_CORRECTION: first Hindi sentence says 20 December, then corrects to 21 December. Target policy must preserve corrected meaning; check output does not leave the abandoned date as final.",
 "synhi-0019":"SELF_CORRECTION: first Hindi sentence says Lucknow, then corrects to Kanpur. Target policy must preserve corrected meaning; check output does not leave the abandoned city as final.",
}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=ROOT/'data/synthetic/hindi_seed_bank_v1_1.jsonl')
    ap.add_argument('--output',type=Path,default=ROOT/'manifests/synthetic_translation_review.csv')
    ap.add_argument('--force',action='store_true',help='replace existing review sheet; use only before reviewers have edited it')
    a=ap.parse_args()
    if a.output.exists() and not a.force:
        raise SystemExit(f"Refusing to overwrite existing review sheet: {a.output}. Use --force only if no manual edits need preserving.")
    records=load_jsonl(a.input)
    fields=['record_id','sentence_index','domain','challenge_tags','hi_text_candidate','hi_text_reviewed','en_text_candidate','en_text_reviewed','translation_review_status','risk_flags','reviewer_notes','seed_bank_path']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in records:
            tags=r.get('challenge_tags',[])
            for i,s in enumerate(r['sentences'],1):
                flags=[]
                if any(x in tags for x in ['self_correction','address_correction']) or 'self_correction' in s.get('hi_text','').lower(): flags.append('SELF_CORRECTION_OR_CROSS_SENTENCE_CONTEXT')
                if 'amount' in tags or any(k in s.get('hi_text','') for k in ['रुपये','लाख','करोड़','हजार','हज़ार']): flags.append('CHECK_NUMBER_OR_AMOUNT')
                if any(k in s.get('hi_text','') for k in ['नहीं','मत','बिना','अगर','तभी','जब तक']): flags.append('CHECK_NEGATION_OR_CONDITION')
                if r['id']=='synhi-0010' and i==2: flags.append('CHECK_RELATIVE_TIME_KAL')
                note=KNOWN_NOTES.get(r['id'],'')
                writer.writerow({'record_id':r['id'],'sentence_index':i,'domain':r['domain'],'challenge_tags':';'.join(tags),'hi_text_candidate':s['hi_text'],'hi_text_reviewed':'','en_text_candidate':s['en_text'],'en_text_reviewed':'','translation_review_status':'PENDING','risk_flags':';'.join(sorted(set(flags))),'reviewer_notes':note,'seed_bank_path':a.input.relative_to(ROOT).as_posix() if a.input.is_relative_to(ROOT) else str(a.input)})
    print(json.dumps({'input_records':len(records),'sentence_rows':sum(len(r['sentences']) for r in records),'output':str(a.output),'status':'PENDING_REVIEW','known_review_notes':KNOWN_NOTES},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
