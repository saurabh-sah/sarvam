#!/usr/bin/env python3
"""Create a triage audit for the 23-record pilot without requiring TorchCodec."""
from __future__ import annotations
import argparse, csv, os, re, sys, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

def audio_stats(path: Path):
    data,sr=sf.read(str(path),dtype="float32",always_2d=True)
    if data.size==0 or sr<=0: raise ValueError("empty or invalid audio")
    mono=np.mean(data,axis=1,dtype=np.float32)
    def rms(x): return float(np.sqrt(np.mean(np.square(x))+1e-12)) if len(x) else 0.0
    f=int(sr*.3); first=rms(mono[:f]); last=rms(mono[-f:])
    step=max(1,int(sr*.03)); vals=[]
    for i in range(0,len(mono)-step+1,step): vals.append(rms(mono[i:i+step]))
    db=20*np.log10(np.maximum(np.asarray(vals),1e-7)) if vals else np.array([])
    return {
        "actual_duration_seconds":round(len(mono)/sr,3),"sample_rate_hz":int(sr),"channels":int(data.shape[1]),
        "rms_first_300ms_dbfs":round(20*np.log10(max(first,1e-7)),2),
        "rms_last_300ms_dbfs":round(20*np.log10(max(last,1e-7)),2),
        "frame_rms_p10_dbfs":round(float(np.percentile(db,10)),2) if len(db) else "",
        "frame_rms_median_dbfs":round(float(np.percentile(db,50)),2) if len(db) else "",
        "frame_rms_p90_dbfs":round(float(np.percentile(db,90)),2) if len(db) else "",
        "frames_below_-45dbfs_pct":round(float(np.mean(db < -45)*100),2) if len(db) else "",
    }

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--review-csv",default="manifests/pilot_transcript_review.csv")
    ap.add_argument("--audio-dir",default="data/interim/indicvoices_pilot_audio")
    ap.add_argument("--output",default="reports/pilot_audio_qa_audit.csv")
    args=ap.parse_args()
    csv_path=Path(args.review_csv); audio_dir=Path(args.audio_dir)
    if not csv_path.exists(): print(f"Review CSV not found: {csv_path}",file=sys.stderr); return 2
    df=pd.read_csv(csv_path)
    outrows=[]
    for _,r in df.iterrows():
        wav=audio_dir/Path(str(r.get("wav_path",""))).name
        # If wav_path is only a basename or relative path under audio_dir, use that.
        if not wav.exists() and Path(str(r.get("wav_path",""))).exists(): wav=Path(str(r["wav_path"]))
        flags=[]
        if str(r.get("noise_persistent","")).lower()=="true": flags.append("dataset_persistent_noise_flag")
        txt=str(r.get("transcript_candidate_verbatim","") or "").strip()
        if not re.search(r"[।.!?؟]$",txt): flags.append("missing_sentence_final_punctuation")
        if "<unintelligible>" in txt.lower(): flags.append("transcript_uncertainty")
        stats=audio_stats(wav) if wav.exists() else {}
        outrows.append({**r.to_dict(),**stats,"triage_flags":";".join(flags),
                        "note":"RMS is not a speech-quality verdict; listen for word clipping, masked speech and transcript mismatch."})
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(outrows).to_csv(out,index=False,encoding="utf-8-sig")
    print(f"Audited rows: {len(outrows)}")
    print(f"Audit saved to: {out}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
