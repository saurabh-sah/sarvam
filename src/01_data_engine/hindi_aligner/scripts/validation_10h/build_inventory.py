from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from requests.adapters import HTTPAdapter

_THREAD_LOCAL = __import__("threading").local()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation_common import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    read_jsonl,
    sha256_file,
    utc_now,
    write_csv,
)

DATASET_ID = "team2-2-59/sarvam-midterm-dataset"
HEADER_BYTES = 4096


def parse_wav_header(buf: bytes) -> dict[str, Any]:
    if len(buf) < 12 or buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt: dict[str, Any] | None = None
    data_size: int | None = None
    data_offset: int | None = None
    pos = 12
    while pos + 8 <= len(buf):
        chunk_id = buf[pos : pos + 4]
        chunk_size = int.from_bytes(buf[pos + 4 : pos + 8], "little")
        body = pos + 8
        if chunk_id == b"fmt " and body + 16 <= len(buf):
            fmt = {
                "audio_format": int.from_bytes(buf[body : body + 2], "little"),
                "channels": int.from_bytes(buf[body + 2 : body + 4], "little"),
                "sample_rate": int.from_bytes(buf[body + 4 : body + 8], "little"),
                "byte_rate": int.from_bytes(buf[body + 8 : body + 12], "little"),
                "block_align": int.from_bytes(buf[body + 12 : body + 14], "little"),
                "bit_depth": int.from_bytes(buf[body + 14 : body + 16], "little"),
            }
        elif chunk_id == b"data":
            data_size = chunk_size
            data_offset = body
            break
        pos = body + chunk_size + (chunk_size & 1)
    if fmt is None:
        raise ValueError("WAV fmt chunk not found in first bytes")
    if data_size is None or data_offset is None:
        raise ValueError("WAV data chunk not found in first bytes")
    if not fmt["channels"] or not fmt["sample_rate"] or not fmt["bit_depth"]:
        raise ValueError("invalid WAV fmt header")
    bytes_per_frame = fmt["channels"] * (fmt["bit_depth"] // 8)
    if bytes_per_frame <= 0:
        raise ValueError("invalid WAV block size")
    duration = data_size / (float(fmt["sample_rate"]) * bytes_per_frame)
    return {
        **fmt,
        "data_size": data_size,
        "data_offset": data_offset,
        "expected_file_bytes": data_offset + data_size,
        "audio_duration": round(duration, 6),
        "file_format": "WAV PCM" if fmt["audio_format"] == 1 else f"WAV format={fmt['audio_format']}",
    }


def session_for(token: str) -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None or getattr(_THREAD_LOCAL, "token", None) != token:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=128, pool_maxsize=128, max_retries=0)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({"Authorization": f"Bearer {token}"})
        _THREAD_LOCAL.session = session
        _THREAD_LOCAL.token = token
    return session


class RateLimitError(RuntimeError):
    def __init__(self, retry_after: float) -> None:
        super().__init__(f"HTTP 429 (retry_after={retry_after:.1f}s)")
        self.retry_after = retry_after


def read_header(url: str, token: str) -> dict[str, Any]:
    last_error = ""
    for attempt in range(8):
        try:
            session = session_for(token)
            with session.get(
                url,
                headers={"Range": f"bytes=0-{HEADER_BYTES - 1}"},
                stream=True,
                timeout=(10, 60),
            ) as resp:
                if resp.status_code == 429:
                    try:
                        retry_after = float(resp.headers.get("Retry-After", "0") or 0)
                    except ValueError:
                        retry_after = 0.0
                    raise RateLimitError(retry_after)
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                buf = b""
                for chunk in resp.iter_content(8192):
                    buf += chunk
                    if len(buf) >= HEADER_BYTES:
                        break
            return parse_wav_header(buf)
        except RateLimitError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            backoff = max(exc.retry_after, min(60.0, 5.0 * (2 ** attempt)))
            time.sleep(backoff * (0.8 + 0.4 * random.random()))
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(min(30.0, 1.5 * (attempt + 1)) * (0.8 + 0.4 * random.random()))
    raise RuntimeError(last_error or "header read failed")


def transcript_of(record: dict[str, Any]) -> str:
    return " ".join(str(s.get("hi_text", "")) for s in record.get("sentences", []))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--exclude-synthetic", action="store_true", default=True)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be set in the environment")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source_dir = out_dir / "_sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    started = utc_now()

    manifest_local = hf_hub_download(
        DATASET_ID,
        "manifest.jsonl",
        repo_type="dataset",
        token=token,
        local_dir=str(source_dir),
    )
    manifest_path = Path(manifest_local)
    manifest_sha = sha256_file(manifest_path)
    records = [json.loads(line) for line in manifest_path.open(encoding="utf-8") if line.strip()]

    api = HfApi(token=token)
    info = api.dataset_info(DATASET_ID, files_metadata=True)
    siblings = {s.rfilename: s for s in info.siblings}
    audio_urls = {f: hf_hub_url(DATASET_ID, f, repo_type="dataset") for f in siblings if f.lower().endswith(".wav")}

    header_path = work_dir / "inventory_headers.jsonl"
    done = {
        str(row["clip_id"]): row
        for row in read_jsonl(header_path)
        if bool(row.get("header_ok", False))
    }
    pending = [r for r in records if r["id"] not in done]
    print(f"inventory: {len(records)} records, {len(done)} headers cached, {len(pending)} to inspect", flush=True)

    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_inspect_one, r, siblings, audio_urls, token): r["id"]
                for r in pending
            }
            for idx, future in enumerate(as_completed(futures), 1):
                clip_id = futures[future]
                try:
                    row = future.result()
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "clip_id": clip_id,
                        "header_ok": False,
                        "header_error": f"{type(exc).__name__}: {exc}",
                    }
                append_jsonl(header_path, row)
                if idx % 200 == 0 or idx == len(pending):
                    print(f"inventory headers: {idx}/{len(pending)}", flush=True)
    headers = {str(row["clip_id"]): row for row in read_jsonl(header_path)}

    id_counts = collections.Counter(r["id"] for r in records)
    path_counts = collections.Counter(r["audio"] for r in records)
    first_by_hash: dict[str, str] = {}
    hash_counts: collections.Counter[str] = collections.Counter()
    for rec in records:
        sibling = siblings.get(rec["audio"])
        if sibling is not None:
            content_hash = (sibling.lfs.sha256 if sibling.lfs else None) or sibling.blob_id
            hash_counts[content_hash] += 1
            if content_hash not in first_by_hash:
                first_by_hash[content_hash] = rec["id"]

    rows: list[dict[str, Any]] = []
    issue_counter: collections.Counter[str] = collections.Counter()
    eligible_count = 0
    actual_total = 0.0
    manifest_total = 0.0
    for rec in records:
        clip_id = str(rec["id"])
        audio_path = str(rec["audio"])
        h = headers.get(clip_id, {})
        transcript = transcript_of(rec)
        src = rec.get("source", {}) or {}
        sibling = siblings.get(audio_path)
        content_hash = ""
        file_size = ""
        if sibling is not None:
            content_hash = (sibling.lfs.sha256 if sibling.lfs else None) or sibling.blob_id or ""
            file_size = int(sibling.size)
        duration_actual = float(h.get("audio_duration", 0.0))
        duration_manifest = float(rec.get("duration", 0.0) or 0.0)
        actual_total += duration_actual
        manifest_total += duration_manifest
        issues: list[str] = []

        if sibling is None:
            issues.append("missing_audio_file")
        if not transcript.strip():
            issues.append("empty_or_missing_transcript")
        if id_counts[clip_id] > 1:
            issues.append("duplicate_clip_id")
        if path_counts[audio_path] > 1:
            issues.append("duplicate_audio_path")
        if not h.get("header_ok", False):
            issues.append("unreadable_or_corrupt_audio")
        if content_hash and hash_counts[content_hash] > 1:
            issues.append("duplicate_audio_content_hash")
            if first_by_hash[content_hash] != clip_id:
                issues.append("duplicate_audio_content_not_canonical")
        if rec.get("hi_words"):
            issues.append("prior_word_timings_present")
        if bool(src.get("synthetic")):
            issues.append("synthetic_record")
        if duration_actual and abs(duration_actual - duration_manifest) > 0.02:
            issues.append("duration_metadata_mismatch")
        if h.get("channels", 1) != 1:
            issues.append("stereo_or_multichannel")
        if h.get("sample_rate", 24000) != 24000:
            issues.append("unexpected_sample_rate")
        if h.get("bit_depth", 16) != 16:
            issues.append("unexpected_bit_depth")
        if h.get("expected_file_bytes") and file_size and int(h["expected_file_bytes"]) > int(file_size):
            issues.append("truncated_wav_data_chunk")

        blocking = {
            "missing_audio_file",
            "empty_or_missing_transcript",
            "duplicate_clip_id",
            "duplicate_audio_path",
            "unreadable_or_corrupt_audio",
            "duplicate_audio_content_not_canonical",
        }
        if args.exclude_synthetic:
            blocking.add("synthetic_record")
        exclusions = [i for i in issues if i in blocking]
        eligible = not exclusions
        eligible_count += int(eligible)
        for issue in issues:
            issue_counter[issue] += 1

        rows.append(
            {
                "clip_id": clip_id,
                "audio_path": audio_path,
                "transcript": transcript,
                "speaker_id": str(rec.get("speaker_id", "unknown")),
                "session_id": str(src.get("source_file", "unknown")),
                "source_id": str(src.get("corpus", "unknown")),
                "audio_duration": round(duration_actual, 6),
                "duration_metadata_seconds": duration_manifest,
                "duration_delta_seconds": round(duration_actual - duration_manifest, 6),
                "original_sample_rate": h.get("sample_rate", ""),
                "channel_count": h.get("channels", ""),
                "bit_depth": h.get("bit_depth", ""),
                "file_format": h.get("file_format", ""),
                "file_size": file_size,
                "content_sha256": content_hash,
                "source_corpus": str(src.get("corpus", "")),
                "source_file": str(src.get("source_file", "")),
                "source_start": src.get("start", ""),
                "source_end": src.get("end", ""),
                "synthetic": bool(src.get("synthetic")),
                "translation_method": str(rec.get("translation_method", "")),
                "header_ok": bool(h.get("header_ok", False)),
                "header_error": h.get("header_error", ""),
                "issues": ";".join(issues),
                "eligible": eligible,
                "exclusion_reason": ";".join(exclusions),
            }
        )

    inventory_csv = out_dir / "dataset_inventory.csv"
    write_csv(
        inventory_csv,
        [
            "clip_id", "audio_path", "transcript", "speaker_id", "session_id", "source_id",
            "audio_duration", "duration_metadata_seconds", "duration_delta_seconds",
            "original_sample_rate", "channel_count", "bit_depth", "file_format", "file_size",
            "content_sha256", "source_corpus", "source_file", "source_start", "source_end",
            "synthetic", "translation_method", "header_ok", "header_error", "issues",
            "eligible", "exclusion_reason",
        ],
        rows,
    )

    by_group: dict[str, dict[str, float]] = collections.defaultdict(lambda: {"clips": 0, "seconds": 0.0})
    by_corpus: dict[str, dict[str, float]] = collections.defaultdict(lambda: {"clips": 0, "seconds": 0.0})
    for row in rows:
        group = "synthetic" if row["synthetic"] else "natural/non-synthetic"
        by_group[group]["clips"] += 1
        by_group[group]["seconds"] += float(row["audio_duration"])
        by_corpus[str(row["source_corpus"])]["clips"] += 1
        by_corpus[str(row["source_corpus"])]["seconds"] += float(row["audio_duration"])

    metadata = {
        "run_id": args.run_id,
        "created_at_utc": started,
        "dataset_repo": DATASET_ID,
        "dataset_revision": info.sha,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "manifest_records": len(records),
        "audio_files_in_repo": len(audio_urls),
        "actual_duration_seconds_from_wav_headers": round(actual_total, 6),
        "actual_duration_hours_from_wav_headers": round(actual_total / 3600.0, 6),
        "manifest_duration_seconds": round(manifest_total, 6),
        "manifest_duration_hours": round(manifest_total / 3600.0, 6),
        "unique_clip_ids": len(id_counts),
        "unique_audio_paths": len(path_counts),
        "unique_content_hashes": len(hash_counts),
        "duplicate_clip_ids": sum(1 for v in id_counts.values() if v > 1),
        "duplicate_audio_paths": sum(1 for v in path_counts.values() if v > 1),
        "duplicate_content_hashes": sum(1 for v in hash_counts.values() if v > 1),
        "eligible_clips_real_speech_policy": eligible_count,
        "eligible_duration_hours_real_speech_policy": round(
            sum(float(r["audio_duration"]) for r in rows if r["eligible"]) / 3600.0, 6
        ),
        "issue_counts": dict(issue_counter),
        "groups": {
            k: {"clips": int(v["clips"]), "hours": round(v["seconds"] / 3600.0, 6)}
            for k, v in by_group.items()
        },
        "corpora": {
            k: {"clips": int(v["clips"]), "hours": round(v["seconds"] / 3600.0, 6)}
            for k, v in sorted(by_corpus.items())
        },
        "eligibility_policy": {
            "blocking_issues": sorted(blocking),
            "synthetic_excluded": bool(args.exclude_synthetic),
            "duration_source": "WAV data-chunk size / (sample_rate * channels * bytes_per_sample)",
            "content_hash_source": "HF LFS SHA-256 when available, otherwise git blob id",
            "header_read_method": f"HTTP byte-range read of first {HEADER_BYTES} bytes per WAV",
        },
        "artifacts": {
            "dataset_inventory_csv": str(inventory_csv),
            "inventory_headers_jsonl": str(header_path),
        },
    }
    atomic_write_json(out_dir / "inventory_metadata.json", metadata)

    lines = [
        "# Original Dataset Inventory",
        "",
        f"- Run ID: `{args.run_id}`",
        f"- Dataset: `{DATASET_ID}` @ `{info.sha}`",
        f"- Inventory time (UTC): `{started}`",
        f"- Manifest records: **{len(records):,}**",
        f"- WAV files found in repository: **{len(audio_urls):,}**",
        f"- Actual duration from WAV headers: **{actual_total / 3600.0:.4f} h** ({actual_total:.2f} s)",
        f"- Manifest-declared duration: **{manifest_total / 3600.0:.4f} h**",
        f"- Unique clip IDs: **{len(id_counts):,}**; duplicate IDs: **{sum(1 for v in id_counts.values() if v > 1):,}**",
        f"- Unique audio paths: **{len(path_counts):,}**; duplicate paths: **{sum(1 for v in path_counts.values() if v > 1):,}**",
        f"- Unique content hashes: **{len(hash_counts):,}**; duplicate content hashes: **{sum(1 for v in hash_counts.values() if v > 1):,}**",
        "",
        "## Issue counts",
        "",
    ]
    lines.extend(f"- `{k}`: {v:,}" for k, v in sorted(issue_counter.items()))
    lines.extend(
        [
            "",
            "## Eligibility policy applied before sampling",
            "",
            "All records are inventoried. For the real-speech validation sample, records are excluded "
            "only for pre-declared reasons: missing audio, empty transcript, duplicate ID/path/content "
            "not selected as canonical, unreadable/corrupt audio, and explicitly synthetic audio. "
            "Prior `hi_words` timestamps are reported but are **not** treated as human gold and do not "
            "enter the aligner input.",
            "",
            f"Eligible real-speech clips: **{eligible_count:,}** "
            f"({sum(float(r['audio_duration']) for r in rows if r['eligible']) / 3600.0:.4f} h).",
            "",
            "## Groups",
            "",
        ]
    )
    for k, v in by_group.items():
        lines.append(f"- {k}: {int(v['clips']):,} clips, {v['seconds'] / 3600.0:.4f} h")
    lines.extend(["", "## Corpora", ""])
    for k, v in sorted(by_corpus.items()):
        lines.append(f"- {k}: {int(v['clips']):,} clips, {v['seconds'] / 3600.0:.4f} h")
    atomic_write_text(out_dir / "inventory_report.md", "\n".join(lines) + "\n")
    print(json.dumps(metadata, indent=2)[:4000], flush=True)


def _inspect_one(
    rec: dict[str, Any],
    siblings: dict[str, Any],
    audio_urls: dict[str, str],
    token: str,
) -> dict[str, Any]:
    audio_path = str(rec["audio"])
    if audio_path not in siblings:
        return {"clip_id": rec["id"], "header_ok": False, "header_error": "audio path absent from HF repo"}
    h = read_header(audio_urls[audio_path], token)
    return {"clip_id": rec["id"], "header_ok": True, **h}


if __name__ == "__main__":
    main()
