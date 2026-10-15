#!/usr/bin/env python3
"""Run a cached Sarvam Saaras verbatim ASR cross-check on generated Hindi WAVs.

This is a Part A data-QA step. It does not declare the ASR transcript to be gold and
it does not create final Part A records. Requires SARVAM_API_KEY in the environment.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, sys, time, unicodedata
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sarvam_parta.asr_qa import compare_transcripts

ENDPOINT = "https://api.sarvam.ai/speech-to-text"
MODEL = "saaras:v4"
MODE = "verbatim"
LANGUAGE = "hi-IN"


def text_sha256(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFC", str(text or "")).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists(): return []
    out=[]
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if line.strip():
            try: out.append(json.loads(line))
            except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: invalid JSONL: {e}")
    return out


def resample_to_16k_wav(path: Path) -> bytes:
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as e:
        raise RuntimeError("Install requirements-synthetic.txt first (soundfile, scipy, numpy).") from e
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.size == 0 or sr <= 0: raise ValueError(f"empty or invalid audio: {path}")
    duration = len(data) / float(sr)
    if duration > 30.0:
        raise ValueError(f"Saaras REST audit supports up to 30 seconds per request; {path} is {duration:.2f}s. Use Batch API or create a valid <=30s subclip.")
    mono = data.mean(axis=1)
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype("float32")
    bio=io.BytesIO()
    sf.write(bio, np.clip(mono, -1, 1), 16000, format="WAV", subtype="PCM_16")
    return bio.getvalue()


def load_rows(review_csv: Path, manifest_jsonl: Path) -> list[dict]:
    rows=[]
    if review_csv.exists():
        with review_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                audio_path = row.get("audio_path") or row.get("wav_path") or row.get("audio") or ""
                if row.get("id") and audio_path and Path(audio_path).suffix.lower()==".wav":
                    reference = (row.get("hi_text_reviewed") or row.get("corrected_hi_text") or
                                 row.get("hi_text_candidate") or row.get("transcript_candidate_verbatim") or
                                 row.get("transcript_candidate_normalized") or row.get("tts_input_text") or "")
                    source = ("hi_text_reviewed" if row.get("hi_text_reviewed") else
                              "corrected_hi_text" if row.get("corrected_hi_text") else
                              "hi_text_candidate" if row.get("hi_text_candidate") else
                              "transcript_candidate_verbatim" if row.get("transcript_candidate_verbatim") else
                              "transcript_candidate_normalized" if row.get("transcript_candidate_normalized") else
                              "tts_input_text")
                    rows.append({"id":row["id"],"audio_path":audio_path,"reference_text":reference,"text_source":source})
    if not rows and manifest_jsonl.exists():
        for r in read_jsonl(manifest_jsonl):
            rows.append({"id":r["id"],"audio_path":r["audio_path"],"reference_text":r.get("tts_input_text", ""),"text_source":"tts_input_text"})
    if not rows:
        raise FileNotFoundError(f"No generated WAV rows found in {review_csv} or {manifest_jsonl}")
    return rows


def call_asr(api_key: str, audio_path: Path, timeout: int, retries: int) -> dict:
    wav_bytes = resample_to_16k_wav(audio_path)
    fields={"model":MODEL,"mode":MODE,"language_code":LANGUAGE}
    last_error=""
    for attempt in range(retries+1):
        try:
            response=requests.post(
                ENDPOINT,
                headers={"api-subscription-key":api_key},
                data=fields,
                files={"file":(audio_path.stem+"_16k.wav",wav_bytes,"audio/wav")},
                timeout=timeout,
            )
            if (response.status_code == 429 or response.status_code >= 500) and attempt < retries:
                time.sleep(min(2 ** attempt, 12)); continue
            response.raise_for_status()
            body=response.json()
            if not isinstance(body.get("transcript"), str):
                raise ValueError(f"ASR response missing transcript; keys={sorted(body.keys())}")
            return body
        except Exception as e:
            last_error=f"{type(e).__name__}: {e}"
            if attempt < retries: time.sleep(min(2 ** attempt, 12))
    raise RuntimeError(last_error or "ASR request failed")


def build_asr_cache(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Index completed ASR responses by the request_fingerprint actually persisted."""
    return {
        (str(row.get("id", "")), str(row.get("request_fingerprint", ""))): row
        for row in rows
        if row.get("transcript_asr") is not None and row.get("request_fingerprint")
    }


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="project root for relative audio paths")
    ap.add_argument("--review-csv", type=Path, default=ROOT/"manifests/synthetic_audio_review.csv")
    ap.add_argument("--generated-manifest", type=Path, default=ROOT/"data/synthetic/generated_audio.jsonl")
    ap.add_argument("--output-jsonl", type=Path, default=ROOT/"data/synthetic/asr_outputs.jsonl")
    ap.add_argument("--output-csv", type=Path, default=ROOT/"reports/synthetic_asr_comparison.csv")
    ap.add_argument("--max-records", type=int, default=3, help="maximum NEW ASR calls; cached items do not count")
    ap.add_argument("--model", default=MODEL, choices=[MODEL])
    ap.add_argument("--mode", default=MODE, choices=["verbatim"], help="verbatim is used to preserve spoken fillers/numbers for this audit")
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run ASR even when same audio/config was already cached")
    a=ap.parse_args()
    rows=load_rows(a.review_csv, a.generated_manifest)
    old=read_jsonl(a.output_jsonl)
    cache=build_asr_cache(old)
    planned=[]; results=list(old); by_key={(r.get("id"),r.get("asr_fingerprint")):r for r in old}
    key=os.environ.get("SARVAM_API_KEY","").strip()
    new_calls=0
    for row in rows:
        audio=(a.root.resolve()/row["audio_path"]).resolve() if not Path(row["audio_path"]).is_absolute() else Path(row["audio_path"])
        if not audio.is_file():
            planned.append({"id":row["id"],"status":"MISSING_AUDIO","audio_path":str(audio)}); continue
        audio_hash=sha256(audio)
        fp=hashlib.sha256(json.dumps({"audio_sha256":audio_hash,"model":a.model,"mode":a.mode,"language_code":LANGUAGE,"resample_hz":16000},sort_keys=True).encode()).hexdigest()
        prior=cache.get((row["id"],fp))
        if prior and not a.force:
            # The ASR output is reusable for identical audio/settings, but WER/CER and
            # transcript provenance depend on the current reviewed reference text.
            refreshed=dict(prior)
            refreshed["reference_text"] = row["reference_text"]
            refreshed["reference_text_sha256"] = text_sha256(row["reference_text"])
            refreshed["reference_text_source"] = row["text_source"]
            refreshed["metrics"] = compare_transcripts(row["reference_text"], refreshed.get("transcript_asr", ""))
            results=[x for x in results if (x.get("id"),x.get("request_fingerprint"))!=(row["id"],fp)]
            results.append(refreshed)
            continue
        if new_calls >= a.max_records:
            planned.append({"id":row["id"],"status":"NOT_RUN_MAX_RECORDS","request_fingerprint":fp}); continue
        planned.append({"id":row["id"],"status":"PLANNED","request_fingerprint":fp,"audio_sha256":audio_hash,"reference_source":row["text_source"]})
        if a.dry_run:
            new_calls += 1; continue
        if not key:
            print("ERROR: SARVAM_API_KEY is not set. Set it in the current PowerShell session; do not put it in source code.",file=sys.stderr); return 2
        try:
            body=call_asr(key,audio,a.timeout,a.retries)
            hypothesis=body["transcript"]
            metrics=compare_transcripts(row["reference_text"],hypothesis)
            rec={"id":row["id"],"audio_path":row["audio_path"],"audio_sha256":audio_hash,"request_fingerprint":fp,"model":a.model,"mode":a.mode,"language_code_requested":LANGUAGE,"language_code_detected":body.get("language_code"),"request_id":body.get("request_id"),"reference_text":row["reference_text"],"reference_text_sha256":text_sha256(row["reference_text"]),"reference_text_source":row["text_source"],"transcript_asr":hypothesis,"metrics":metrics,"asr_role":"independent_cross_check_not_ground_truth"}
            results=[x for x in results if (x.get("id"),x.get("request_fingerprint"))!=(row["id"],fp)]
            results.append(rec); new_calls += 1
            atomic_jsonl(a.output_jsonl,results)
            print(f"ASR {row['id']}: WER={metrics['wer']:.3f}, CER={metrics['cer']:.3f}, {metrics['asr_qc_band']}")
        except Exception as e:
            print(f"ASR FAILED {row['id']}: {e}",file=sys.stderr)
            planned[-1]["status"]="FAILED"; planned[-1]["error"]=f"{type(e).__name__}: {e}"
    # Persist refreshed metrics/reference hashes even when all ASR audio was cached.
    atomic_jsonl(a.output_jsonl, results)
    # Export completed results into a human-friendly comparison sheet.
    # Preserve reviewer decisions if the audit is resumed. Never wipe a human decision
    # merely because another record was added to the ASR cache.
    existing_review={}
    if a.output_csv.is_file():
        with a.output_csv.open("r",encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                existing_review[(row.get("id"),row.get("audio_sha256"),row.get("reference_text_sha256"))]=row
    export=[]
    for r in sorted(results,key=lambda x:(x.get("id", ""),x.get("request_fingerprint", ""))):
        m=r.get("metrics",{}); oldrow=existing_review.get((r.get("id"),r.get("audio_sha256"),r.get("reference_text_sha256")),{})
        export.append({"id":r.get("id"),"audio_path":r.get("audio_path"),"audio_sha256":r.get("audio_sha256"),"reference_text":r.get("reference_text"),"reference_text_sha256":r.get("reference_text_sha256"),"reference_text_source":r.get("reference_text_source"),"asr_transcript_verbatim":r.get("transcript_asr"),"language_code_detected":r.get("language_code_detected"),"wer":m.get("wer"),"cer":m.get("cer"),"exact_match":m.get("exact_match"),"asr_qc_band":m.get("asr_qc_band"),"request_id":r.get("request_id"),"human_decision":oldrow.get("human_decision") or "PENDING","notes":oldrow.get("notes") or "ASR differences require audio review; agreement is not proof of correctness."})
    a.output_csv.parent.mkdir(parents=True,exist_ok=True)
    fields=list(export[0].keys()) if export else ["id","audio_path","reference_text","asr_transcript_verbatim","wer","cer","asr_qc_band","human_decision","notes"]
    with a.output_csv.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(export)
    print(json.dumps({"records_seen":len(rows),"new_requests_or_plans":new_calls,"dry_run":a.dry_run,"cached_successes":len(cache),"results_jsonl":str(a.output_jsonl),"comparison_csv":str(a.output_csv),"pending_plan_items":planned,"note":"Saaras v4 verbatim is an ASR cross-check only. Its timestamps are not word-level, and no record is auto-approved."},ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__": raise SystemExit(main())
