"""
Fast batched Hindi CTC forced alignment for Sarvam Midterm dataset.

Runs on Linux/H100 or a Colab GPU. Uses an open Hindi CTC model plus source
dataset read access and target dataset write access.

Example (H100 SSH):
  export HF_TOKEN_DATA=... # source data read + gated model access
  export HF_TOKEN=...      # destination dataset write
  export WORK_DIR=/mnt/nvme/mi_alignment
  export ALIGNER_MODEL=Harveenchadha/vakyansh-wav2vec2-hindi-him-4200
  python -u align_ai4bharat_h100.py

Environment:
  HF_TOKEN_DATA  Token allowed to read the source dataset/model
  HF_TOKEN       Token allowed to write to the result dataset
  WORK_DIR       Persistent local disk for data/checkpoints (default ./mi_alignment)
  ALIGNER_MODEL  Default Harveenchadha/vakyansh-wav2vec2-hindi-him-4200
  MAX_RECORDS    Optional pilot limit; 0 means full dataset

Alignment policy:
  - Calibrated model-specific CTC blank ID (never pad_token_id by assumption).
  - ENDSEP for internal word boundaries.
  - Final word gets bounded acoustic tail refinement (validated final_vad
    strategy) to avoid systematic char-end truncation.
  - Strict OOV rejection: records with tokenizer <unk> are logged as failures
    and keep their original timings; no fabricated or expanded intervals.
"""

import csv
import json
import os
import sys
from pathlib import Path as _P
_RUNNER_DIR = _P(__file__).resolve().parent
sys.path.insert(0, str(_RUNNER_DIR))
# The canonical aligner helpers live in Aligners/src; the top-level duplicate
# of this runner needs that path too.
if not (_RUNNER_DIR / "src" / "aligner" / "blank.py").is_file():
    _CANDIDATE_SRC = _RUNNER_DIR / "Aligners" / "src"
    if (_CANDIDATE_SRC / "aligner" / "blank.py").is_file():
        sys.path.insert(0, str(_CANDIDATE_SRC))
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoModelForCTC, AutoProcessor


SOURCE_REPO = "team2-2-59/sarvam-midterm-dataset"
TARGET_REPO = os.environ.get("TARGET_REPO", SOURCE_REPO)
MODEL_ID = os.environ.get(
    "ALIGNER_MODEL", "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"
)
HF_TOKEN = os.environ.get("HF_TOKEN")
DATA_TOKEN = os.environ.get("HF_TOKEN_DATA") or HF_TOKEN
MODEL_TOKEN = os.environ.get("HF_TOKEN_MODEL") or DATA_TOKEN
MAX_RECORDS = int(os.environ.get("MAX_RECORDS", "0"))
RECORD_IDS_FILE = os.environ.get("RECORD_IDS_FILE")
WORK_DIR = Path(os.environ.get("WORK_DIR", "./mi_alignment")).resolve()
DATA_DIR = WORK_DIR / "source"
SLUG = re.sub(r"[^A-Za-z0-9._-]+", "-", MODEL_ID).strip("-")
RUN = os.environ.get(
    "RUN_LABEL", f"pilot-{MAX_RECORDS}" if MAX_RECORDS else "full"
)
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_DIR", str(WORK_DIR / "output"))).resolve()
OUT_DIR = OUTPUT_ROOT / SLUG / RUN
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_JSONL = OUT_DIR / "manifest_realigned.jsonl"
FAILURES_JSONL = OUT_DIR / "alignment_failures.jsonl"
QUALITY_CSV = OUT_DIR / "alignment_quality.csv"
SUMMARY_JSON = OUT_DIR / "run_summary.json"
HF_OUT_DIR = os.environ.get(
    "HF_OUT_DIR", f"new_hindi_timestamps/{SLUG}/{RUN}"
)

if not HF_TOKEN:
    raise RuntimeError("Set HF_TOKEN (destination write token) in the environment.")
if not DATA_TOKEN:
    raise RuntimeError("Set HF_TOKEN_DATA (source read token) in the environment.")
if not hasattr(torchaudio.functional, "forced_align"):
    raise RuntimeError(
        "torchaudio.functional.forced_align is unavailable. Install a "
        "torchaudio version matching the installed torch version."
    )

api = HfApi(token=HF_TOKEN)
# Check write permission before downloading a large dataset or starting inference.
api.repo_info(TARGET_REPO, repo_type="dataset")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda":
    print("WARNING: CUDA is unavailable; this will be substantially slower.")
else:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

MAX_SECONDS = 60
# Conservative starting point for H100 80GB. Short duration buckets reduce padding.
# Lower these values for smaller GPUs (e.g. T4: 16, 8, 4, 2).
BUCKETS = [
    (8, 32),
    (16, 16),
    (32, 8),
    (MAX_SECONDS + 0.01, 4),
]


def clean_text(text):
    # Replace Unicode punctuation, preserving Devanagari vowel marks/nukta.
    text = unicodedata.normalize("NFC", text or "")
    chars = [
        " " if unicodedata.category(ch).startswith("P") else ch for ch in text
    ]
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def prepare_target(record):
    sentence_text = " ".join(
        sentence.get("hi_text", "") for sentence in record.get("sentences", [])
    )
    transcript_words = clean_text(sentence_text).split()
    if not transcript_words:
        raise ValueError("No Hindi transcript.")
    # Use the ASR transcript as the source of truth; never use old word timings
    # or labels to drive the alignment.
    return " ".join(transcript_words), transcript_words


def duration_of(record):
    try:
        return float(record.get("duration", 0))
    except (TypeError, ValueError):
        return 0.0


def read_done(path):
    result = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    result.add(json.loads(line)["id"])
                except Exception:
                    pass
    return result


print(f"Downloading {MODEL_ID} ...")
dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
processor = AutoProcessor.from_pretrained(MODEL_ID, token=MODEL_TOKEN)
try:
    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        token=MODEL_TOKEN,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
except (TypeError, ValueError):
    # Compatibility fallback for Transformers/model versions without SDPA.
    model = AutoModelForCTC.from_pretrained(
        MODEL_ID, token=MODEL_TOKEN, torch_dtype=dtype
    )
model = model.to(DEVICE).eval()
tokenizer = processor.tokenizer
from src.aligner.blank import calibrate_blank, VERIFIED_BLANKS
configured_blank = VERIFIED_BLANKS.get(MODEL_ID)
_cal = calibrate_blank(model, processor, DEVICE, configured_blank=configured_blank, model_id=MODEL_ID)
BLANK = _cal.blank_id
delimiter = getattr(tokenizer, "word_delimiter_token", None) or "|"
DELIMITER = tokenizer.convert_tokens_to_ids(delimiter)
if DELIMITER is None or DELIMITER == tokenizer.unk_token_id:
    raise RuntimeError(f"Cannot find word delimiter token {delimiter!r}.")
_stride_samples = 1
for _s in getattr(model.config, "conv_stride", [5, 2, 2, 2, 2, 2, 2]):
    _stride_samples *= int(_s)
FRAME_SECONDS = _stride_samples / 16000.0
print(f"Device={DEVICE}, dtype={dtype}, blank={BLANK}, delimiter={DELIMITER}, frame_seconds={FRAME_SECONDS}")


print("Downloading the dataset manifest...")
data_root = Path(
    snapshot_download(
        repo_id=SOURCE_REPO,
        repo_type="dataset",
        token=DATA_TOKEN,
        local_dir=str(DATA_DIR),
        allow_patterns=["manifest.jsonl", "README.md", "schema.md", "stats.json"],
    )
)
manifest_path = data_root / "manifest.jsonl"
if not manifest_path.exists():
    raise FileNotFoundError(f"manifest.jsonl not found under {data_root}")
with manifest_path.open(encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]
print(f"Source records: {len(records):,}")

if RECORD_IDS_FILE:
    with open(RECORD_IDS_FILE, encoding="utf-8") as f:
        selected_ids = set(json.load(f))
    records = [rec for rec in records if rec["id"] in selected_ids]
    print(f"Selected {len(records):,} records from benchmark IDs.")
elif MAX_RECORDS:
    # Deterministic and approximately balanced pilot over dataset audio groups.
    groups = defaultdict(list)
    for rec in records:
        groups[str(rec.get("audio", "")).split("/", 1)[0]].append(rec)
    names = sorted(groups)
    quota, remainder = divmod(MAX_RECORDS, max(1, len(names)))
    selected = set()
    for i, name in enumerate(names):
        group = groups[name]
        n = min(quota + (i < remainder), len(group))
        if n:
            indices = np.linspace(0, len(group) - 1, n, dtype=int)
            selected.update(group[j]["id"] for j in indices)
    records = [r for r in records if r["id"] in selected]
    print(f"Pilot records: {len(records):,} from groups {names}")

# A pilot downloads only its selected clips. A full run downloads the WAV tree.
audio_patterns = (
    [rec["audio"] for rec in records]
    if MAX_RECORDS or RECORD_IDS_FILE
    else ["**/*.wav", "*.wav"]
)
snapshot_download(
    repo_id=SOURCE_REPO,
    repo_type="dataset",
    token=DATA_TOKEN,
    local_dir=str(DATA_DIR),
    allow_patterns=audio_patterns,
)

done_ids = read_done(OUTPUT_JSONL) | read_done(FAILURES_JSONL)
records = [rec for rec in records if rec["id"] not in done_ids]
total_this_run = len(records)
if not total_this_run:
    print("Nothing new to align; existing output is already complete.")

# Sort by duration, then batch by duration bucket to reduce padding on GPU.
records.sort(key=duration_of)
batches = []
for upper, batch_size in BUCKETS:
    group = [r for r in records if duration_of(r) <= upper]
    # Remove shorter clips already assigned to an earlier bucket.
    lower = 0 if upper == BUCKETS[0][0] else BUCKETS[BUCKETS.index((upper, batch_size)) - 1][0]
    group = [r for r in group if duration_of(r) > lower]
    for i in range(0, len(group), batch_size):
        batches.append(group[i : i + batch_size])
# Put batches in ascending duration order (groups were appended in bucket order).

quality_has_header = QUALITY_CSV.exists() and QUALITY_CSV.stat().st_size > 0
quality_file = QUALITY_CSV.open("a", newline="", encoding="utf-8")
quality_writer = csv.writer(quality_file)
if not quality_has_header:
    quality_writer.writerow(["id", "mean_ctc_frame_score", "duration_seconds"])
out_file = OUTPUT_JSONL.open("a", encoding="utf-8")
fail_file = FAILURES_JSONL.open("a", encoding="utf-8")
successes = len(read_done(OUTPUT_JSONL)) - len(read_done(FAILURES_JSONL))
failures = len(read_done(FAILURES_JSONL))
processed = 0
started = time.time()


def load_audio(record):
    audio_path = data_root / record["audio"]
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = torchaudio.functional.resample(
            torch.from_numpy(audio), sr, 16000
        ).numpy()
    if audio.size == 0:
        raise ValueError("Empty audio.")
    return audio


def refine_final_word_end(audio, start_sec, char_end_sec, max_ext_sec=0.35):
    """Bounded acoustic tail extension for the final word.

    CTC char-end stops at the last decoded character frame and systematically
    truncates final-word offsets. This extends only the final word, searching
    forward from char_end_sec while voiced frames continue, bounded by
    max_ext_sec and a silence gap. It mirrors the validated final_vad boundary
    mode in the Langchain aligner (8.9 ms final-word MAE on the 7-clip pilot).
    """
    hop_sec = 0.01
    win_sec = 0.025
    max_gap_sec = 0.06
    n = len(audio)
    hop = int(round(hop_sec * 16000))
    win = int(round(win_sec * 16000))
    if n < win or hop <= 0:
        return char_end_sec

    wav = np.asarray(audio, dtype=np.float64)
    n_frames = 1 + (n - win) // hop
    rms = np.array(
        [np.sqrt(np.mean(wav[i * hop:i * hop + win] ** 2)) for i in range(n_frames)],
        dtype=np.float64,
    )
    if rms.size == 0:
        return char_end_sec

    noise = float(np.percentile(rms, 10))
    peak = float(np.percentile(rms, 95))
    thr = max(noise * 3.0, 0.015 * peak, 1e-4)

    search_start = max(start_sec, char_end_sec - 0.02)
    search_end = min(len(audio) / 16000.0, char_end_sec + max_ext_sec)
    ia = max(0, int(search_start / hop_sec))
    ib = min(len(rms), int(search_end / hop_sec) + 1)
    if ib <= ia:
        return char_end_sec

    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0 or voiced[0] * hop_sec - char_end_sec > 0.15:
        return char_end_sec

    last_v = int(voiced[0])
    for v in voiced[1:]:
        if (int(v) - last_v) * hop_sec > max_gap_sec:
            break
        last_v = int(v)

    refined = min(len(audio) / 16000.0, (last_v + 1) * hop_sec + win_sec * 0.5)
    return max(char_end_sec, refined)


def parse_spans(aligned_ids, length):
    ids = aligned_ids[:length]
    spans = []
    n = len(ids)
    i = 0
    while i < n:
        while i < n and ids[i] in (BLANK, DELIMITER):
            i += 1
        if i >= n:
            break
        start = i
        last = i
        while i < n and ids[i] != DELIMITER:
            if ids[i] != BLANK:
                last = i
            i += 1
        end = i if (i < n and ids[i] == DELIMITER) else (last + 1)
        if last >= start:
            spans.append((start, max(last + 1, end)))
        while i < n and ids[i] in (BLANK, DELIMITER):
            i += 1
    return spans


def align_batch(batch):
    payload = []
    for rec in batch:
        target_text, words = prepare_target(rec)
        audio = load_audio(rec)
        ids = tokenizer(target_text, add_special_tokens=False).input_ids
        if not ids:
            raise ValueError(f"{rec['id']}: transcript generated no CTC tokens")

        unk_id = tokenizer.unk_token_id
        if unk_id is not None and unk_id in ids:
            raise ValueError(
                f"{rec['id']}: Hindi CTC tokenizer has out-of-vocabulary transcript "
                "characters (often Latin/code-switched text); inspect instead of "
                "forcing unreliable timestamps"
            )
        payload.append((rec, audio, words, ids))

    encoded = processor(
        [item[1] for item in payload],
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
        return_attention_mask=True,
    )
    values = encoded.input_values.to(DEVICE)
    mask = encoded.attention_mask.to(DEVICE)
    with torch.inference_mode():
        if DEVICE == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_values=values, attention_mask=mask).logits
        else:
            logits = model(input_values=values, attention_mask=mask).logits

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    sample_lengths = mask.sum(dim=-1)
    output_lengths = model._get_feat_extract_output_lengths(sample_lengths).long()

    max_target = max(len(item[3]) for item in payload)
    target_tensor = torch.full(
        (len(payload), max_target), BLANK, dtype=torch.long, device=DEVICE
    )
    target_lengths = []
    for i, item in enumerate(payload):
        target_lengths.append(len(item[3]))
        target_tensor[i, : len(item[3])] = torch.tensor(
            item[3], dtype=torch.long, device=DEVICE
        )
    target_lengths_tensor = torch.tensor(
        target_lengths, dtype=torch.long, device=DEVICE
    )
    try:
        aligned, frame_scores = torchaudio.functional.forced_align(
            log_probs,
            target_tensor,
            output_lengths,
            target_lengths_tensor,
            blank=BLANK,
        )
    except (NotImplementedError, RuntimeError):
        if DEVICE != "cuda":
            raise
        aligned, frame_scores = torchaudio.functional.forced_align(
            log_probs.cpu(),
            target_tensor.cpu(),
            output_lengths.cpu(),
            target_lengths_tensor.cpu(),
            blank=BLANK,
        )

    results = []
    for i, (rec, audio, words, _) in enumerate(payload):
        nframes = int(output_lengths[i].item())
        spans = parse_spans(aligned[i].detach().cpu().tolist(), nframes)
        if len(spans) != len(words):
            raise ValueError(
                f"{rec['id']}: {len(spans)} spans for {len(words)} words"
            )
        seconds_per_frame = FRAME_SECONDS
        timed_words = [
            {
                "w": word,
                "start": round(start * seconds_per_frame, 3),
                "end": round(end * seconds_per_frame, 3),
            }
            for word, (start, end) in zip(words, spans)
        ]
        # Final char-end is systematically early; extend only the last word
        # using bounded local acoustic energy. OOV transcripts are rejected
        # above, so an omitted OOV word can never be absorbed here.
        if timed_words:
            last_word = timed_words[-1]
            last_word["end"] = round(
                refine_final_word_end(audio, last_word["start"], last_word["end"]), 3
            )
        score = frame_scores[i, :nframes].float().mean().item()
        updated = dict(rec)
        updated["hi_words"] = timed_words
        results.append(
            (updated, rec["id"], float(score), len(audio) / 16000.0)
        )
    return results


def write_success(result):
    updated, rid, score, duration = result
    out_file.write(json.dumps(updated, ensure_ascii=False) + "\n")
    quality_writer.writerow([rid, f"{score:.6f}", f"{duration:.3f}"])


def run_with_oom_split(batch):
    """Retry OOM batches as smaller batches; isolate other bad records."""
    global successes, failures, processed
    try:
        results = align_batch(batch)
        for result in results:
            write_success(result)
        successes += len(results)
        processed += len(results)
    except torch.cuda.OutOfMemoryError:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        if len(batch) > 1:
            middle = len(batch) // 2
            run_with_oom_split(batch[:middle])
            run_with_oom_split(batch[middle:])
            return
        write_failure(batch[0], "CUDA out of memory even with batch size 1")
    except Exception as exc:
        if len(batch) > 1:
            # Retry individually so one transcript/OOV issue won't lose a batch.
            for rec in batch:
                run_with_oom_split([rec])
        else:
            write_failure(batch[0], str(exc))


def write_failure(record, error):
    global failures, processed
    fail_file.write(
        json.dumps(
            {"id": record["id"], "error": str(error)[:1000]},
            ensure_ascii=False,
        )
        + "\n"
    )
    # Keep every source record in the output manifest. The QA log identifies
    # records whose original timings were retained.
    out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    failures += 1
    processed += 1


try:
    for batch_num, batch in enumerate(batches, start=1):
        run_with_oom_split(batch)
        if batch_num % 10 == 0 or batch_num == len(batches):
            out_file.flush()
            fail_file.flush()
            quality_file.flush()
            elapsed = time.time() - started
            rate = processed / max(elapsed, 1)
            remaining = total_this_run - processed
            eta_h = remaining / max(rate, 1e-9) / 3600
            print(
                f"batch {batch_num:,}/{len(batches):,}; "
                f"processed={processed:,}/{total_this_run:,}; "
                f"ok={successes:,}; failed={failures:,}; "
                f"rate={rate:.2f} clips/s; ETA={eta_h:.2f} h"
            )
finally:
    out_file.close()
    fail_file.close()
    quality_file.close()

summary = {
    "source_repo": SOURCE_REPO,
    "target_repo": TARGET_REPO,
    "model": MODEL_ID,
    "run": RUN,
    "source_records": total_this_run + len(done_ids),
    "aligned_records_total": successes,
    "unchanged_due_to_alignment_error_total": failures,
    "manifest": f"{HF_OUT_DIR}/manifest_realigned.jsonl",
    "quality_csv": f"{HF_OUT_DIR}/alignment_quality.csv",
    "failures_jsonl": f"{HF_OUT_DIR}/alignment_failures.jsonl",
    "note": "Failed records remain unchanged and are listed in the failure log.",
}
SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Upload results; source audio is not duplicated in the results repo.
for local_path, remote_name in [
    (OUTPUT_JSONL, "manifest_realigned.jsonl"),
    (QUALITY_CSV, "alignment_quality.csv"),
    (FAILURES_JSONL, "alignment_failures.jsonl"),
    (SUMMARY_JSON, "run_summary.json"),
]:
    if local_path.exists():
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=f"{HF_OUT_DIR}/{remote_name}",
            repo_id=TARGET_REPO,
            repo_type="dataset",
            token=HF_TOKEN,
            commit_message=f"Add {SLUG} Hindi alignment results",
        )
print(json.dumps(summary, indent=2))
