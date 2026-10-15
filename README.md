# Sarvam Inter-IIT Tech Meet 15.0 — Part A Starter

This repository is a conservative first scaffold for building the Part A dataset described in the Sarvam problem statement. It intentionally starts with provenance, manifest format, WAV validation and source-hour accounting. It does **not** yet download third-party data or generate/translate speech automatically.

## Why start here?

A record that cannot be traced to a legal source, rebuilt, checked, and audited is not useful for this competition. The validator catches structural and audio-format failures before ASR, alignment, translation, and synthesis are added.

## Requirements

- Python 3.11+
- No third-party Python package required for the initial validator

## Setup

### Windows PowerShell

```powershell
cd sarvam_part_a_starter
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

### Linux/macOS

```bash
cd sarvam_part_a_starter
python3.11 -m venv .venv
source .venv/bin/activate
python --version
```

## Repository layout

```text
configs/part_a.yaml             Human-readable target constraints
manifests/source_registry.csv   Source/licence intake register
manifests/part_a.jsonl          Final-record manifest (starts empty)
schemas/part_a_record.schema.json
src/sarvam_parta/validator.py   Metadata + WAV contract validator
src/sarvam_parta/hours.py       Conservative source-hour accounting
scripts/                             Command-line entry points
```

Raw audio and derived audio belong under `data/`, which is excluded from Git. Do not commit private, gated, or redistribution-restricted audio into a public repository.

## First commands

Inspect only a few Hindi records from the official candidate dataset before deciding on a bulk download. This optional step requires a Hugging Face account, acceptance of the repository's terms, and the `datasets` package:

```bash
python -m pip install datasets
hf auth login
python scripts/inspect_hf_dataset.py --dataset ai4bharat/IndicVoices --config hindi --split train --samples 3
```

If `train` is not a valid split for the current repository config, use the split name shown by the dataset card. The helper streams a tiny sample and reports fields/audio metadata; it does not download the entire dataset or save audio. It explicitly disables Hugging Face audio decoding because this inspection step needs only metadata, and automatic decoding can fail if TorchCodec/FFmpeg native DLLs are missing or incompatible. Do not paste or commit an access token.

If a request fails with a Hugging Face connection interruption after this change, retry once and check network/proxy access and dataset permissions. That is separate from the TorchCodec decoding problem.

Validate the current manifest (it is intentionally empty at project creation):

```bash
python scripts/validate_manifest.py manifests/part_a.jsonl --root . --allow-empty
```

After adding records and WAVs, omit `--allow-empty`:

```bash
python scripts/validate_manifest.py manifests/part_a.jsonl --root .
python scripts/audit_hours.py manifests/part_a.jsonl
```

Exit code `0` means the command's checks passed; a non-zero exit means fix the reported problems before proceeding.

## Initial workflow (do these in order)

1. Review `docs/source_audit.md` and accept each source only after its licence, access conditions, attribution, redistribution rights, and consent basis have been recorded.
2. Add one row per source version/file to `manifests/source_registry.csv` before processing any audio.
3. Select a small pilot (roughly 20–30 minutes across multiple speakers/conditions) rather than downloading the full 200-hour allowance.
4. Store immutable source audio under `data/raw/`; store normalized/segmented audio under `data/interim/`; place only accepted record WAVs under `data/final/audio/`.
5. Fill one JSON object per line in `manifests/part_a.jsonl` following the problem statement's §5.2 format.
6. Run the validator and source-hour audit.
7. Manually audit transcript, translation and word-alignment correctness before scaling the pipeline.

## Rules encoded in the validator

- WAV must be mono, 16-bit PCM, 24 kHz.
- Clip duration must be greater than zero and no more than 60 seconds.
- Audio path must remain inside the selected dataset root.
- Required record/source/sentence fields must exist and be non-empty where specified.
- Timings must be finite, non-negative and inside the clip; word intervals must be ordered.
- IDs must be unique.
- Synthetic records must identify the generating model and voice.

The validator cannot determine if audio truly contains one speaker, whether a transcript is verbatim, whether the English translation preserves intent, whether a licence permits redistribution, or whether forced alignment is acoustically correct. Those require separate automated checks and/or human review.

## Reproducibility policy

- Keep original source files unchanged.
- Store source interval, file hash, source version and licence evidence in the source registry.
- Archive all non-deterministic outputs (LLM translations, TTS outputs) and their generation settings; do not rely on regenerating identical outputs from a future API call.
- Pin code/dependencies and record Git commit hashes for dataset releases.
- Freeze the mid-term dataset. The problem statement prohibits adding new records or hours after the mid-term; only existing records may be improved.

## Important legal and competition caveat

A dataset listing a permissive licence is a lead, not a substitute for reviewing the actual licence, access agreement and source-level conditions. Follow the competition's requirement that real recordings be redistributable, keep attribution where required, and exclude sources with unclear rights. Do not publicly redistribute Sarvam API outputs or the competition checkpoint.

## Next stage: profile and export an audit-only Hindi pilot

The first three observed Hindi rows included durations of 25.694 s, 1.311 s, and 0.832 s. Two very short rows shared a speaker ID and neighbouring chunk names. Therefore, do **not** turn the first three rows directly into final records. First profile the duration and scenario distribution, then export only a small pilot with enough context.

The current IndicVoices card labels the repository CC BY 4.0 and states that access requires accepting its conditions. It also says full-length audio recordings are available separately, with a corresponding JSON metadata/annotation file for each recording. Review those terms and attribution requirements before final inclusion. Reference: https://huggingface.co/datasets/ai4bharat/IndicVoices

Install the pilot-only dependencies in your active `.venv`:

```powershell
python -m pip install -r requirements-pilot.txt
```

### 1. Profile metadata first (no audio export)

```powershell
python scripts/profile_hf_dataset.py `
    --dataset ai4bharat/IndicVoices `
    --config hindi `
    --split train `
    --max-rows 3000 `
    --output reports/indicvoices_profile.json
```

This shuffles a bounded stream sample, removes the `audio_filepath` column, and reports duration buckets, unique speakers, scenarios, tasks and transcript/quality metadata. It is a sample, not a census of the full dataset.

### 2. Export a five-minute candidate pilot

```powershell
python scripts/build_hf_pilot.py `
    --dataset ai4bharat/IndicVoices `
    --config hindi `
    --split train `
    --target-minutes 5 `
    --min-duration 10 `
    --max-duration 60 `
    --max-scanned 3000 `
    --max-per-speaker 1
```

The builder disables Hugging Face/TorchCodec decoding, saves the exact received source audio bytes under `data/raw/indicvoices_hindi/`, then uses `soundfile` and `scipy` to create mono PCM-16/24 kHz review WAVs under `data/interim/indicvoices_pilot_audio/`. The 5-minute default is a smoke test, not a commitment to the full data budget. Increase only after the files and transcript process are verified.

Expected outputs:

- `manifests/pilot_candidates.jsonl` — provenance and transcript candidates; **not** the official Part A manifest.
- `manifests/pilot_transcript_review.csv` — open with Excel, listen to the referenced WAVs, and complete `corrected_hi_text`, `transcript_review_status`, and notes.
- `manifests/pilot_source_files.csv` — per-file hashes and source-review status, intentionally marked `PENDING`.
- `reports/indicvoices_pilot_build_report.json` — selection/rejection statistics and warnings.

Use the unsanitized/verbatim fields only as candidates. The `normalized` field is not the required verbatim transcript. The final Hindi transcript must match audio: preserve fillers, repetitions and self-corrections; render English words in Devanagari as spoken; and add sentence-final punctuation. Noise tags are optional in the competition rules.

**Do not append pilot candidates to `manifests/part_a.jsonl` yet.** The pilot lacks reviewed English translations and Hindi word-level timestamps. Its source-recording interval interpretation, redistribution approval and attribution must also be resolved before final inclusion. The builder treats each downloaded HF audio asset as its immediate source file with interval `0..asset_duration`; if the audit requires intervals against the full parent recording, use the official full-length audio plus JSON annotations and map the chunk to that parent before freezing Part A.

### Tests

```powershell
python -m unittest discover -s tests -v
```

### If metadata profiling raises a TorchCodec error

The profiler disables Hugging Face `Audio` decoding before dropping the audio column.
Upgrade to this patched version and rerun the profile. Do not install random TorchCodec
versions for metadata-only operations. If the log still ends with `Server disconnected`
or a socket error after the TorchCodec error is gone, retry once and then check network/proxy
connectivity and the Hugging Face repository access permissions.


## v0.4 — Pilot review and parent-source mapping

Read `docs/pilot_review_and_source_decision.md` before scaling dataset collection. The uploaded pilot's audit is in `reports/pilot_audio_qa_audit.csv` and `reports/pilot_audio_qa_summary.json`.

To map chunk candidates to probable parent recording names:

```powershell
python scripts/map_indicvoices_parent_sources.py `
    --candidates manifests/pilot_candidates.jsonl `
    --output manifests/indicvoices_parent_targets.csv
```

After extracting one of the official full-length Hindi archives, match parent names against local source audio and JSON:

```powershell
python scripts/index_indicvoices_parent_archive.py `
    --source-root "D:\data\IndicVoices" `
    --targets manifests/indicvoices_parent_targets.csv `
    --output manifests/indicvoices_parent_matches.csv
```

These scripts do not download archives, reconstruct or concatenate audio, or mark records approved. Basename matching must be confirmed before any source intervals are used in the final manifest. For acoustic statistics on local WAVs:

```powershell
python scripts/audit_pilot_wavs.py `
    --review-csv manifests/pilot_transcript_review.csv `
    --audio-dir data/interim/indicvoices_pilot_audio `
    --output reports/pilot_audio_qa_audit.csv
```

RMS/energy statistics are triage signals only; human listening and transcript verification remain mandatory.


## v0.5 — strict quality and duration-cohort pilot

The first 23-record pilot showed that the source `decision=excellent` alone does not guarantee clean audio or complete boundaries. Read `docs/archive_size_and_next_experiment.md`. Do not download all five large `.tgz` archives just to match 23 candidate parents.

The pilot exporter now accepts `--exclude-flags` and `--exclude-persistent-noise`, to reject rows where selected `verification_report` flags are true. These flags are filters for candidate selection, not final quality decisions.

Run two pilots with separate output directories to compare short complete utterances against longer clips without overwriting your first pilot:

```powershell
python scripts/build_hf_pilot.py `
    --dataset ai4bharat/IndicVoices `
    --config hindi `
    --split train `
    --target-minutes 5 `
    --min-duration 5 `
    --max-duration 9.99 `
    --max-scanned 5000 `
    --max-per-speaker 1 `
    --max-per-scenario 10 `
    --exclude-flags noise_persistent,echo_present,chatter_persistent,mispronunciation,long_pauses `
    --output-dir pilot_strict_5_10

python scripts/build_hf_pilot.py `
    --dataset ai4bharat/IndicVoices `
    --config hindi `
    --split train `
    --target-minutes 5 `
    --min-duration 10 `
    --max-duration 60 `
    --max-scanned 5000 `
    --max-per-speaker 1 `
    --max-per-scenario 10 `
    --exclude-flags noise_persistent,echo_present,chatter_persistent,mispronunciation,long_pauses `
    --output-dir pilot_strict_10_60
```

Compare both groups by listening for boundary completeness, intelligibility, transcript fidelity and whether the utterance is self-contained. Do not assume short clips are bad or long clips are good. Do not append either pilot to the final Part A manifest until review, source, transcript, translation and alignment gates are complete.


## v0.6 — controlled synthetic Hindi TTS pipeline

We have paused corpus expansion. The next branch creates 36 controlled Hindi seed utterances with paired English translation candidates. This isolates audio synthesis and TTS fidelity from broad corpus acquisition. All translations are marked **pending bilingual review**; all audio candidates are marked pending review. This is not a final Part A manifest.

Official Sarvam Text-to-Speech REST accepts `model=bulbul:v3`, language-specific codes such as `hi-IN`, `speaker`, `speech_sample_rate`, `output_audio_codec`, `pace`, and `temperature`; the result's `audios` entries are base64-encoded WAV. See https://docs.sarvam.ai/api-reference/text-to-speech/convert . For the first tiny test, this project pins v3 / `hi-IN` / `shubh` / 24 kHz / pace 1.0 / temperature 0.2. The API may not regenerate identical audio later, so every successful response is archived and hashed.

Install and validate text before calling the API:

```powershell
python -m pip install -r requirements-synthetic.txt
python scripts/validate_synthetic_texts.py
python scripts/synthesize_hindi_seed_audio.py --dry-run --max-records 3
```

For the first actual run, ask for the key securely, rather than typing it into a command that becomes part of shell history:

```powershell
$secure = Read-Host "Enter Sarvam API key" -AsSecureString
$ptr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $env:SARVAM_API_KEY = [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    python scripts/synthesize_hindi_seed_audio.py --max-records 3
} finally {
    [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    Remove-Item Env:SARVAM_API_KEY -ErrorAction SilentlyContinue
}
```

Do not paste API keys into chat or commit them. The TTS script defaults to at most three new API calls. It resumes from `data/synthetic/generated_audio.jsonl`, saves output WAVs under `data/synthetic/audio/`, and creates `manifests/synthetic_audio_review.csv`. Keep the output audio and response manifest backed up in private storage; do not publish/redistribute Sarvam API outputs. See `docs/SYNTHETIC_PIPELINE.md` for details.


## v0.7 — finish the Part A candidate pipeline before Part B

**Stay in Part A until reviewed audio, verbatim transcript, sentence translation, Hindi word timing, metadata and reproducibility checks are all complete.** This version adds an ASR cross-check, a sentence-level translation review queue, a local Hindi CTC word aligner, an alignment review sheet and a fail-closed builder that writes a *separate* ready manifest. It never appends to `manifests/part_a.jsonl`.

### 1. Review all current synthetic seed translations

The first 3 WAVs were listened to by the team, but transcript fidelity has not yet been ASR-cross-checked. The English targets in the seed bank also need bilingual review. A candidate in `synhi-0010` was corrected from “yesterday evening” to “tomorrow evening” because the Hindi says `कल ... हो जाएगी` (future). The revised bank is archived separately as `data/synthetic/hindi_seed_bank_v1_1.jsonl`; the Hindi TTS text is unchanged, so prior WAVs can be reused by fingerprint. Other self-correction examples are intentionally flagged for full-utterance review because evaluation references require the corrected meaning, not an abandoned value left as the final fact.

Create the review sheet (it contains 108 sentence-level rows):

```powershell
python scripts/build_translation_review.py
```

Fill `hi_text_reviewed`, `en_text_reviewed`, set `translation_review_status=PASS` only after bilingual verification, and use `reviewer_notes` for entity/number/correction decisions. The script refuses to overwrite a pre-existing sheet unless `--force` is supplied.

### 2. Run Sarvam ASR on the 3 reviewed WAVs

The official REST STT endpoint supports `saaras:v4`, `mode=verbatim`, and Hindi `hi-IN`; it returns a transcript but **does not support word-level timestamps**. Audio is resampled to 16 kHz for the ASR request; the archived Part A candidate remains 24 kHz. References: https://docs.sarvam.ai/api-reference/speech-to-text/transcribe and https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api.

```powershell
python -m pip install -r requirements-asr.txt
python scripts/run_sarvam_asr_audit.py --dry-run --max-records 3
python scripts/run_sarvam_asr_audit.py --max-records 3
```

Set `SARVAM_API_KEY` in the current PowerShell process first, as done in the v0.6 TTS instructions. Outputs are `data/synthetic/asr_outputs.jsonl` (cache/traceability) and `reports/synthetic_asr_comparison.csv` (editable human decision). The cache avoids repeat API charges for unchanged audio+settings. The script preserves human decisions if rerun. The ASR transcript is a cross-check, **not gold truth**; a low WER/CER is not an automatic pass, and spelling/loanword differences should be resolved by listening.

### 3. Fill the audio/transcript review sheet

Open `manifests/synthetic_audio_review.csv` and inspect each corresponding audio. For each record:

- `audio_review_status=PASS` only if audio quality and intelligibility are acceptable.
- `boundary_status=PASS` only if the beginning and end are complete.
- Put the transcript verified against audio in `hi_text_reviewed`; keep Hindi numbers as spoken words and English loanwords in Devanagari as the competition specifies.
- Set `transcript_fidelity_status=PASS` only after listening and resolving the ASR differences.

TTS input text is an excellent starting reference for synthetic audio, but it is not by itself proof that the synthesizer pronounced or emitted every word exactly.

### 4. Generate Hindi word-level timings

Sarvam's STT API reports only sentence/phrase-level timestamps, so it cannot satisfy the Part A word timing requirement by itself. This project uses a local CTC Viterbi forced aligner with `ai4bharat/indicwav2vec-hindi` to propose word boundaries. The model card is gated: accept its conditions on https://huggingface.co/ai4bharat/indicwav2vec-hindi, authenticate with `hf auth login`, then install dependencies. The model expects 16 kHz mono audio; this script resamples in memory and leaves the original 24 kHz WAV untouched.

```powershell
python -m pip install -r requirements-alignment.txt
hf auth login
python scripts/align_hindi_words.py --max-records 3 --allow-pending
python scripts/export_alignment_review.py
```

`--allow-pending` is for the initial aligner smoke test only. Once transcripts are reviewed, omit this switch. Alignments land in `data/synthetic/hindi_word_alignments.jsonl`, review rows in `manifests/hindi_alignment_review.csv`. The aligner is allowed to force-fit a wrong transcript; its timestamps and confidence are candidates. Inspect flags and sample word spans near clip start, middle, and end, then set `timing_review_status=PASS` only when the timings are acceptable. If transcript text changes, realign—the transcript hash check intentionally blocks stale alignments.

### 5. Build a separate ready manifest

The builder requires all of: audio review pass, complete boundary pass, transcript fidelity pass, a successful ASR result for the exact audio hash with human decision resolved, a word alignment plus reviewed timing status, and a bilingual-reviewed English target for every sentence. It will fail closed and explain blockers instead of silently including pending rows.

```powershell
python scripts/build_part_a_synthetic_ready.py
```

If all gates pass it writes `manifests/part_a_synthetic_ready.jsonl` and validates its Part A shape and local WAV files. Run a source-hour audit:

```powershell
python scripts/audit_hours.py manifests/part_a_synthetic_ready.jsonl
python scripts/validate_manifest.py manifests/part_a_synthetic_ready.jsonl --root .
```

This synthetic-only ready file is not yet the full competition submission: the licensed real-recording branch still needs its approved source intervals, transcript/alignment/translation QA and provenance accounting. Merge source branches only after their own release gates pass and the combined source-hour union is below 200 hours.

### Reproducibility requirements

- Do not regenerate/replace audio just to recover the same text: archive exact non-deterministic TTS and ASR outputs. Request fingerprints and WAV hashes are stored.
- Rerunnable synthesis now preserves fields in a prior review CSV rather than resetting human decisions to `PENDING`.
- Review sheets are separate editable artifacts. Do not run a `--force` review-sheet generation after manual edits unless you intend to reset them.
- Save the code commit, dependency versions, seed-bank version/hash, API settings, archived API response IDs, final manifests and QA reports for the frozen release.
- Keep competition API outputs private; do not publish them.


## Alignment workflow troubleshooting (v0.8)

If `align_hindi_words.py` skips all rows because review statuses are PENDING, it does not create `data/synthetic/hindi_word_alignments.jsonl`. The exporter now reports this situation without a traceback.

For a diagnostic-only model smoke test (not final Part A), run:

```powershell
python scripts/align_hindi_words.py --max-records 3 --allow-pending
python scripts/export_alignment_review.py
```

For final alignment, first compare with ASR, listen to the WAV, fill `hi_text_reviewed`, and set `audio_review_status`, `transcript_fidelity_status`, and `boundary_status` to `PASS` only after verifying each one. Then run `align_hindi_words.py` **without** `--allow-pending`. Alignment output is still only a candidate and requires word-timing review.
