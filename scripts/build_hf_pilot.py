#!/usr/bin/env python3
"""Export a small, reviewed-candidate pilot from the gated IndicVoices HF stream.

IMPORTANT: Output is a *pilot review bundle*, NOT a Part A final manifest. It does
not include English translations or word alignments, and transcript candidates
must be verified by listening before being accepted into Part A.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sarvam_parta.hf_pilot import audio_bytes_to_mono_24k, candidate_transcript, parse_verification_report, row_quality_eligible  # noqa: E402


def disable_audio_decoding(dataset: Any) -> Any:
    decode = getattr(dataset, "decode", None)
    if callable(decode):
        try:
            return decode(False)
        except (TypeError, AttributeError, NotImplementedError):
            pass
    features = getattr(dataset, "features", None)
    cast_column = getattr(dataset, "cast_column", None)
    if features and callable(cast_column):
        from datasets import Audio  # type: ignore[import-not-found]
        for name, feature in features.items():
            if feature.__class__.__name__ == "Audio":
                dataset = dataset.cast_column(name, Audio(decode=False))
        return dataset
    raise RuntimeError("Could not disable Audio decoding. Upgrade datasets; do not install random TorchCodec versions.")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def audio_suffix(path_value: Any, payload: bytes) -> str:
    suffix = Path(str(path_value or "")).suffix.lower()
    if suffix in {".flac", ".wav", ".ogg", ".opus"}:
        return suffix
    if payload.startswith(b"fLaC"):
        return ".flac"
    if payload.startswith(b"RIFF") and payload[8:12] == b"WAVE":
        return ".wav"
    return ".audio"



def existing_csv_map(path: Path, key: str) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return {row.get(key, ""): row for row in csv.DictReader(f)}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="ai4bharat/IndicVoices")
    parser.add_argument("--config", default="hindi")
    parser.add_argument("--split", default="train")
    parser.add_argument("--target-minutes", type=float, default=5.0, help="Small smoke pilot; increase only after review")
    parser.add_argument("--min-duration", type=float, default=10.0)
    parser.add_argument("--max-duration", type=float, default=60.0)
    parser.add_argument("--max-scanned", type=int, default=3000)
    parser.add_argument("--shuffle-buffer", type=int, default=200)
    parser.add_argument("--max-per-speaker", type=int, default=1)
    parser.add_argument("--max-per-scenario", type=int, default=8)
    parser.add_argument("--allowed-decisions", default="excellent,good")
    parser.add_argument(
        "--exclude-flags",
        default="",
        help=("Comma-separated verification_report flags to reject when true, "
              "e.g. noise_persistent,echo_present,chatter_persistent,mispronunciation"),
    )
    parser.add_argument(
        "--exclude-persistent-noise",
        action="store_true",
        help="Convenience option equivalent to adding noise_persistent to --exclude-flags",
    )
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    if args.target_minutes <= 0 or args.min_duration < 0 or args.max_duration > 60 or args.min_duration >= args.max_duration:
        parser.error("Require target-minutes > 0 and 0 <= min-duration < max-duration <= 60")
    if min(args.max_scanned, args.shuffle_buffer, args.max_per_speaker, args.max_per_scenario) < 1:
        parser.error("max-scanned, shuffle-buffer and diversity caps must be positive")

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
        import soundfile as sf
    except ImportError:
        print("Install dependencies with: python -m pip install -r requirements-pilot.txt", file=sys.stderr)
        return 2

    out = Path(args.output_dir).resolve()
    raw_dir = out / "data" / "raw" / "indicvoices_hindi"
    wav_dir = out / "data" / "interim" / "indicvoices_pilot_audio"
    manifests_dir = out / "manifests"
    reports_dir = out / "reports"
    for folder in (raw_dir, wav_dir, manifests_dir, reports_dir):
        folder.mkdir(parents=True, exist_ok=True)
    previous_transcript_reviews = existing_csv_map(manifests_dir / "pilot_transcript_review.csv", "id")
    previous_source_reviews = existing_csv_map(manifests_dir / "pilot_source_files.csv", "source_id")

    allowed = {x.strip().lower() for x in args.allowed_decisions.split(",") if x.strip()}
    excluded_flags = {x.strip().lower() for x in args.exclude_flags.split(",") if x.strip()}
    if args.exclude_persistent_noise:
        excluded_flags.add("noise_persistent")
    target_seconds = args.target_minutes * 60.0
    stats: Counter[str] = Counter()
    selected_seconds = 0.0
    speaker_counts: Counter[str] = Counter()
    scenario_counts: Counter[str] = Counter()
    hashes: set[str] = set()
    candidate_records: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    source_file_rows: list[dict[str, Any]] = []

    print(f"Streaming {args.dataset}/{args.config} [{args.split}] for a {args.target_minutes:.1f}-minute candidate pilot")
    try:
        ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True, token=True)
        ds = disable_audio_decoding(ds)
        if hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)

        for index, row in enumerate(ds):
            if index >= args.max_scanned or selected_seconds >= target_seconds:
                break
            stats["rows_scanned"] += 1
            duration = safe_float(row.get("duration"))
            if duration < args.min_duration:
                stats["reject_duration_too_short"] += 1
                continue
            if duration > args.max_duration:
                stats["reject_duration_too_long"] += 1
                continue
            if not str(row.get("speaker_id") or "").strip():
                stats["reject_missing_speaker"] += 1
                continue
            if not str(row.get("verbatim") or "").strip():
                stats["reject_missing_verbatim_candidate"] += 1
                continue
            ok, reason, quality = row_quality_eligible(row, allowed, excluded_flags)
            if not ok:
                stats[f"reject_{reason}"] += 1
                continue

            speaker = str(row.get("speaker_id")).strip()
            scenario = str(row.get("scenario") or "UNKNOWN").strip() or "UNKNOWN"
            if speaker_counts[speaker] >= args.max_per_speaker:
                stats["reject_speaker_cap"] += 1
                continue
            if scenario_counts[scenario] >= args.max_per_scenario:
                stats["reject_scenario_cap"] += 1
                continue

            audio_obj = row.get("audio_filepath")
            if not isinstance(audio_obj, dict):
                stats["reject_audio_field_shape"] += 1
                continue
            payload = audio_obj.get("bytes")
            if not isinstance(payload, (bytes, bytearray)) or not payload:
                stats["reject_missing_audio_bytes"] += 1
                continue
            payload = bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            if sha in hashes:
                stats["reject_duplicate_audio_hash"] += 1
                continue

            try:
                mono, original_sample_rate = audio_bytes_to_mono_24k(payload)
                duration_24k = len(mono) / 24000.0
                source_duration = float(sf.info(io.BytesIO(payload)).duration)
                if duration_24k < args.min_duration or duration_24k > args.max_duration:
                    stats["reject_decoded_duration_out_of_range"] += 1
                    continue
                record_id = f"ivhi-{sha[:12]}"
                suffix = audio_suffix(audio_obj.get("path"), payload)
                source_name = f"{record_id}{suffix}"
                wav_name = f"{record_id}.wav"
                source_path = raw_dir / source_name
                wav_path = wav_dir / wav_name
                if source_path.exists() and hashlib.sha256(source_path.read_bytes()).hexdigest() != sha:
                    raise RuntimeError(f"Hash/path collision at {source_path}")
                source_path.write_bytes(payload)
                sf.write(str(wav_path), mono, 24000, format="WAV", subtype="PCM_16")
            except Exception as exc:
                stats["reject_audio_decode_or_write_error"] += 1
                print(f"Skip row {index}: audio decode/write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            hashes.add(sha)
            speaker_counts[speaker] += 1
            scenario_counts[scenario] += 1
            selected_seconds += duration_24k
            stats["selected_records"] += 1
            stats["selected_seconds"] = round(selected_seconds, 3)
            original_path = str(audio_obj.get("path") or source_name)
            report = parse_verification_report(row.get("verification_report"))
            candidate = candidate_transcript(row)
            source_rel = source_path.relative_to(out).as_posix()
            wav_rel = wav_path.relative_to(out).as_posix()

            record = {
                "id": record_id,
                "audio": wav_rel,
                "duration": round(duration_24k, 4),
                "speaker_id": speaker,
                "source": {
                    "corpus": "IndicVoices",
                    "source_file": source_rel,
                    "original_hf_audio_path": original_path,
                    "source_sha256": sha,
                    "start": 0.0,
                    "end": round(source_duration, 6),
                    "synthetic": False,
                },
                "pilot_metadata": {
                    "split": args.split,
                    "scenario": scenario,
                    "task_name": str(row.get("task_name") or ""),
                    "state": str(row.get("state") or ""),
                    "district": str(row.get("district") or ""),
                    "gender": str(row.get("gender") or ""),
                    "age_group": str(row.get("age_group") or ""),
                    "original_sample_rate_hz": original_sample_rate,
                    "verification_report": report,
                    "transcript_review_status": "PENDING",
                    "final_hi_text": "",
                },
                "transcript_candidates": {
                    "unsanitized_verbatim": str(row.get("unsanitized_verbatim") or ""),
                    "verbatim": str(row.get("verbatim") or ""),
                    "text": str(row.get("text") or ""),
                    "normalized": str(row.get("normalized") or ""),
                },
                "translation_status": "NOT_STARTED",
                "alignment_status": "NOT_STARTED",
                "notice": "Pilot only; not eligible for final Part A until rights, transcript, translation and alignment are reviewed.",
            }
            candidate_records.append(record)
            review_item = {
                "id": record_id,
                "wav_path": wav_rel,
                "duration_seconds": round(duration_24k, 3),
                "speaker_id": speaker,
                "scenario": scenario,
                "task_name": str(row.get("task_name") or ""),
                "state": str(row.get("state") or ""),
                "source_sha256": sha,
                "transcript_candidate_unsanitized": str(row.get("unsanitized_verbatim") or ""),
                "transcript_candidate_verbatim": str(row.get("verbatim") or ""),
                "transcript_candidate_normalized": str(row.get("normalized") or ""),
                "quality_decision": str(report.get("decision", "UNKNOWN")),
                "noise_persistent": str(report.get("noise_persistent", "UNKNOWN")),
                "transcript_review_status": "PENDING",
                "corrected_hi_text": "",
                "boundary_complete": "",  # YES / UNCERTAIN / NO after listening
                "intelligibility": "",  # CLEAN / MILD_NOISE / MODERATE_NOISE / HEAVILY_MASKED
                "transcript_faithful": "",  # YES / CORRECTION_NEEDED / UNCERTAIN
                "self_contained_meaning": "",  # YES / NO
                "reviewer_notes": "",
            }
            old_review = previous_transcript_reviews.get(record_id, {})
            # Preserve edits only when both the source audio hash and transcript candidates are unchanged.
            same_transcript_basis = (old_review.get("source_sha256") == sha and
                old_review.get("transcript_candidate_unsanitized", "") == review_item["transcript_candidate_unsanitized"] and
                old_review.get("transcript_candidate_verbatim", "") == review_item["transcript_candidate_verbatim"])
            if same_transcript_basis:
                for field in ["transcript_review_status", "corrected_hi_text", "boundary_complete", "intelligibility", "transcript_faithful", "self_contained_meaning", "reviewer_notes"]:
                    if field in old_review: review_item[field] = old_review[field]
            review_rows.append(review_item)
            source_item = {
                "source_id": record_id,
                "corpus": "IndicVoices",
                "dataset_url": f"https://huggingface.co/datasets/{args.dataset}",
                "config": args.config,
                "split": args.split,
                "original_hf_audio_path": original_path,
                "local_source_file": source_rel,
                "source_file_sha256": sha,
                "source_start_seconds": 0.0,
                "source_end_seconds": round(source_duration, 6),
                "speaker_id": speaker,
                "licence_label": "CC-BY-4.0 (verify current access conditions and attribution before final inclusion)",
                "redistribution_review": "PENDING",
                "consent_review": "PENDING",
                "source_interval_review": "PENDING",
                "notes": "Pilot only. Verify licence/access/attribution and whether the HF chunk or original parent recording is the counted source interval before final inclusion.",
            }
            old_source = previous_source_reviews.get(record_id, {})
            if old_source.get("source_file_sha256") == sha:
                for field in ["redistribution_review", "consent_review", "source_interval_review", "notes"]:
                    if field in old_source: source_item[field] = old_source[field]
            source_file_rows.append(source_item)

        if not candidate_records:
            print("No candidates selected. Try --max-scanned 10000, check QA decisions, access, and dependencies.", file=sys.stderr)
            return 1

        jsonl_path = manifests_dir / "pilot_candidates.jsonl"
        with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
            for record in candidate_records:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        csv_path = manifests_dir / "pilot_transcript_review.csv"
        fields = list(review_rows[0].keys())
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(review_rows)

        source_registry_path = manifests_dir / "pilot_source_files.csv"
        with source_registry_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(source_file_rows[0].keys()))
            writer.writeheader()
            writer.writerows(source_file_rows)

        report = {
            "dataset": args.dataset,
            "config": args.config,
            "split": args.split,
            "seed": args.seed,
            "target_minutes": args.target_minutes,
            "selected_minutes": round(selected_seconds / 60.0, 3),
            "target_reached": selected_seconds >= target_seconds,
            "min_duration_seconds": args.min_duration,
            "max_duration_seconds": args.max_duration,
            "excluded_quality_flags": sorted(excluded_flags),
            "allowed_quality_decisions": sorted(allowed),
            "rows_scanned": stats.get("rows_scanned", 0),
            "selected_records": len(candidate_records),
            "unique_speakers": len(speaker_counts),
            "scenarios_selected": dict(scenario_counts),
            "rejections_and_counts": dict(stats),
            "outputs": {
                "candidate_manifest": str(jsonl_path.relative_to(out).as_posix()),
                "transcript_review_csv": str(csv_path.relative_to(out).as_posix()),
                "source_file_registry": str(source_registry_path.relative_to(out).as_posix()),
                "raw_audio_dir": str(raw_dir.relative_to(out).as_posix()),
                "normalized_audio_dir": str(wav_dir.relative_to(out).as_posix()),
            },
            "important": [
                "This is not the official Part A manifest and must not be submitted as-is.",
                "Listen to every selected WAV and correct the transcript to match speech, keeping fillers/repetitions and English words in Devanagari.",
                "Quality flags are a triage aid, not proof of clean boundaries; human listening is still required.",
                "Do not assume the displayed normalized text is verbatim.",
                "Rights/redistribution review remains PENDING; confirm dataset terms and attribution before final inclusion.",
                "The selected HF audio assets are treated as source files with interval 0..duration. Resolve parent-recording interval provenance before final source-hour accounting if required by your chosen source interpretation.",
                "No translation or word-level alignment has been generated at this stage.",
            ],
        }
        report_path = reports_dir / "indicvoices_pilot_build_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\nOpen and review audio in: {wav_dir}")
        print(f"Transcript review sheet: {csv_path}")
        print("Do NOT append these records to manifests/part_a.jsonl yet.")
        return 0 if report["target_reached"] else 3

    except Exception as exc:
        print(f"Pilot build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "connection" in str(exc).lower() or "server disconnected" in str(exc).lower():
            print("Check network connectivity, HF authentication and access approval, then retry.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
