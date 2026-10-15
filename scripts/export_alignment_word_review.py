#!/usr/bin/env python3
"""Export each aligned Hindi word with its actual timestamps for manual review.

The existing hindi_alignment_review.csv is record-level QA only; use this word-level
sheet to inspect starts/ends and confidence. Human status/notes are preserved when
the same record, transcript hash, word index and token are exported again.
"""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPROVED = {"PASS", "APPROVED", "PASS_HUMAN"}

def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out=[]
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                row=json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSONL: {exc}") from exc
            if not isinstance(row,dict):
                raise ValueError(f"{path}:{lineno}: each line must be a JSON object")
            out.append(row)
    return out

def read_csv(path: Path, key: str) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open("r",encoding="utf-8-sig",newline="") as handle:
        return {row.get(key,""):row for row in csv.DictReader(handle)}

def build_word_rows(records: list[dict], prior_words: dict[tuple,dict], prior_summary: dict[str,dict]) -> list[dict]:
    rows=[]
    for rec in records:
        rid=str(rec.get("id",""))
        transcript_sha=str(rec.get("transcript_sha256",""))
        # word_alignment_details retain per-word confidence; hi_words are the final-format
        # w/start/end subset and are used only as a fallback.
        words=rec.get("word_alignment_details") or rec.get("hi_words") or []
        summary=prior_summary.get(rid,{})
        record_issues="; ".join(str(x) for x in (rec.get("alignment_issues") or []))
        for idx, word in enumerate(words, start=1):
            token=str(word.get("w",""))
            try:
                start=float(word["start"]); end=float(word["end"])
            except (KeyError,TypeError,ValueError):
                start=end=float("nan")
            raw_conf=word.get("alignment_confidence")
            try:
                confidence=float(raw_conf) if raw_conf is not None else float("nan")
            except (TypeError,ValueError):
                confidence=float("nan")
            low=math.isfinite(confidence) and confidence < 0.05
            key=(rid, transcript_sha, str(idx), token)
            old=prior_words.get(key,{})
            old_status=old.get("timing_review_status","")
            summary_status=summary.get("timing_review_status","PENDING")
            status=old_status or summary_status or "PENDING"
            notes=old.get("reviewer_notes","")
            local_flag="LOW_CTC_POSTERIOR" if low else ""
            if not math.isfinite(start) or not math.isfinite(end) or end <= start:
                local_flag=";".join(x for x in [local_flag,"INVALID_OR_NONPOSITIVE_SPAN"] if x)
            rows.append({
                "record_id":rid,
                "audio_path":rec.get("audio_path",""),
                "transcript":rec.get("transcript",""),
                "transcript_sha256":transcript_sha,
                "word_index":idx,
                "word":token,
                "start_seconds":round(start,4) if math.isfinite(start) else "",
                "end_seconds":round(end,4) if math.isfinite(end) else "",
                "duration_seconds":round(end-start,4) if math.isfinite(start) and math.isfinite(end) else "",
                "alignment_confidence":round(confidence,6) if math.isfinite(confidence) else "",
                "qa_flags":local_flag,
                "record_alignment_issues":record_issues,
                "timing_review_status":status,
                "reviewer_notes":notes,
                "aligner_model":rec.get("aligner_model",""),
                "alignment_status":rec.get("alignment_status","CANDIDATE_PENDING_MANUAL_AUDIT"),
                "diagnostic_only":str(bool(rec.get("diagnostic_only",False))).lower(),
            })
    return rows

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"data/synthetic/hindi_word_alignments.jsonl")
    parser.add_argument("--output",type=Path,default=ROOT/"manifests/hindi_alignment_word_review.csv")
    parser.add_argument("--summary-csv",type=Path,default=ROOT/"manifests/hindi_alignment_review.csv")
    parser.add_argument("--force",action="store_true",help="replace word review sheet, including human notes")
    args=parser.parse_args()
    if not args.input.is_file():
        print(f"Alignment candidates not found: {args.input}",file=sys.stderr)
        print("Run scripts/align_hindi_words.py first. For diagnostic alignment only use --allow-pending; diagnostic output must not be released.",file=sys.stderr)
        return 2
    prior_words={}
    if args.output.is_file() and not args.force:
        with args.output.open("r",encoding="utf-8-sig",newline="") as handle:
            for row in csv.DictReader(handle):
                key=(row.get("record_id",""),row.get("transcript_sha256",""),row.get("word_index",""),row.get("word",""))
                prior_words[key]=row
    prior_summary=read_csv(args.summary_csv,"id")
    rows=build_word_rows(read_jsonl(args.input),prior_words,prior_summary)
    if not rows:
        print("No word-level alignment rows found; input JSONL is empty or has no hi_words.",file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fields=["record_id","audio_path","transcript","transcript_sha256","word_index","word","start_seconds","end_seconds","duration_seconds","alignment_confidence","qa_flags","record_alignment_issues","timing_review_status","reviewer_notes","aligner_model","alignment_status","diagnostic_only"]
    tmp=args.output.with_suffix(args.output.suffix+".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(args.output)
    low=sum("LOW_CTC_POSTERIOR" in str(r["qa_flags"]) for r in rows)
    invalid=sum("INVALID_OR_NONPOSITIVE_SPAN" in str(r["qa_flags"]) for r in rows)
    print(json.dumps({"records":len({r["record_id"] for r in rows}),"word_rows":len(rows),"low_confidence_word_rows":low,"invalid_span_rows":invalid,"output":str(args.output),"note":"CSV includes timestamps for review; low posterior is a warning, not an automatic rejection. Any row with diagnostic_only=true cannot enter final Part A."},ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
