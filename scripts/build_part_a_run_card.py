#!/usr/bin/env python3
"""Create a reproducibility run card without recording credentials or private API keys."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS = [
    'data/synthetic/hindi_seed_bank_v1_1.jsonl', 'configs/synthetic_tts.json',
    'data/synthetic/generated_audio.jsonl', 'manifests/synthetic_audio_review.csv',
    'manifests/synthetic_translation_review.csv', 'data/synthetic/asr_outputs.jsonl',
    'reports/synthetic_asr_comparison.csv', 'data/synthetic/hindi_word_alignments.jsonl',
    'manifests/hindi_alignment_review.csv', 'manifests/part_a_synthetic_ready.jsonl',
    'manifests/pilot_candidates.jsonl', 'manifests/pilot_transcript_review.csv', 'manifests/pilot_source_files.csv',
    'reports/indicvoices_pilot_build_report.json', 'data/real/asr_outputs.jsonl', 'reports/real_asr_comparison.csv',
    'data/translation/english_draft_cache.jsonl', 'manifests/real_translation_review.csv',
    'data/real/hindi_word_alignments.jsonl', 'manifests/real_alignment_review.csv',
    'manifests/part_a_real_ready.jsonl', 'manifests/part_a.jsonl',
]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def read_jsonl(path: Path):
    out=[]
    if not path.is_file(): return out
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip(): out.append(json.loads(line))
    return out

def git_commit():
    try:
        return subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,timeout=3,check=True).stdout.strip()
    except Exception:
        return None

def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'reports/part_a_run_card.json')
    ap.add_argument('--artifact',action='append',default=None,help='relative or absolute artifact to hash; repeatable')
    a=ap.parse_args()
    artifacts=[]
    for raw in (a.artifact if a.artifact else DEFAULT_ARTIFACTS):
        p=Path(raw); p=p if p.is_absolute() else ROOT/p
        row={'path':str(p.relative_to(ROOT).as_posix()) if p.is_relative_to(ROOT) else str(p),'exists':p.is_file()}
        if p.is_file(): row.update({'size_bytes':p.stat().st_size,'sha256':sha256(p)})
        artifacts.append(row)
    versions={}
    for dist in ['datasets','huggingface_hub','numpy','scipy','soundfile','requests','transformers','torch','sarvamai']:
        try: versions[dist]=importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError: versions[dist]=None
    generated=read_jsonl(ROOT/'data/synthetic/generated_audio.jsonl')
    asr=read_jsonl(ROOT/'data/synthetic/asr_outputs.jsonl')
    align=read_jsonl(ROOT/'data/synthetic/hindi_word_alignments.jsonl')
    ready=read_jsonl(ROOT/'manifests/part_a_synthetic_ready.jsonl')
    real_asr=read_jsonl(ROOT/'data/real/asr_outputs.jsonl')
    real_align=read_jsonl(ROOT/'data/real/hindi_word_alignments.jsonl')
    real_ready=read_jsonl(ROOT/'manifests/part_a_real_ready.jsonl')
    final=read_jsonl(ROOT/'manifests/part_a.jsonl')
    card={
        'schema_version':'1.0',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'project_git_commit':git_commit(),
        'command':sys.argv,
        'python_version':sys.version,
        'platform':platform.platform(),
        'package_versions':versions,
        'counts':{'generated_candidate_records':len(generated),'successful_asr_records':sum(bool(x.get('transcript_asr')) for x in asr),'alignment_records':len(align),'synthetic_ready_records':len(ready),'real_asr_records':sum(bool(x.get('transcript_asr')) for x in real_asr),'real_alignment_records':len(real_align),'real_ready_records':len(real_ready),'combined_final_records':len(final)},
        'artifacts':artifacts,
        'secrets_policy':'No API key or environment variable values are recorded in this run card.',
        'reproducibility_note':'Archive exact TTS/ASR outputs and configurations. API calls may be nondeterministic; reruns should reuse cached outputs keyed by request/audio fingerprints.'
    }
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(a.output.suffix+'.tmp')
    tmp.write_text(json.dumps(card,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); tmp.replace(a.output)
    print(json.dumps({'output':str(a.output),'artifacts_found':sum(x['exists'] for x in artifacts),'artifacts_missing':sum(not x['exists'] for x in artifacts),'counts':card['counts'],'git_commit_available':bool(card['project_git_commit'])},ensure_ascii=False,indent=2))
    return 0
if __name__=='__main__': raise SystemExit(main())
