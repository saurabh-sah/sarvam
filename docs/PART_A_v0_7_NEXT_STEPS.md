# Part A workflow — v0.7

Do not start Part B until Part A audio, verbatim transcript, sentence-level English targets, Hindi word timings, source metadata, the source-hour budget, and the reproducibility audit are complete.

## What is and is not complete right now

- Three Bulbul v3 Hindi candidate recordings have been generated and the user has reported that they sound clear and pronounce words/numbers correctly. The uploaded human-review CSV still has review fields set to `PENDING`; explicitly record the human decisions locally.
- The 36-item controlled Hindi seed bank and 108-row translation review queue exist. English targets remain candidate translations until bilingual review is complete.
- The 23-record IndicVoices pilot exists locally as a separate candidate branch (~5.15 minutes); it has not been source-rights/provenance approved, verbatim-corrected, translated, or aligned.
- The ASR, alignment and finalization scripts are implemented, but API ASR and gated-model alignment must be run in the user's local environment. Never paste API credentials into chat.
- No final Part A submission manifest has yet been approved.

## Recommended run order

**Current immediate goal:** validate the three already-generated Hindi TTS samples end to end. Do not spend credits synthesizing more utterances yet. The uploaded `synthetic_audio_review.csv` has three rows but `hi_text_reviewed` and review-status fields are still blank/PENDING; preserve that sheet and fill the decisions after ASR/listening. The ASR reference initially falls back to `tts_input_text`, which is useful for the first comparison. If the reviewed transcript differs, rerun the audit; its cache should reuse the same audio inference and refresh text metrics.

### 1. Validate the controlled text bank

```powershell
python scripts/validate_synthetic_texts.py --input data/synthetic/hindi_seed_bank_v1_1.jsonl --report reports/synthetic_text_validation_v1_1.json
python scripts/synthesize_hindi_seed_audio.py --dry-run --max-records 3
```

### 2. Cross-check speech with ASR

```powershell
python -m pip install -r requirements-asr.txt
python scripts/run_sarvam_asr_audit.py --dry-run --max-records 3
python scripts/run_sarvam_asr_audit.py --max-records 3
```

`run_sarvam_asr_audit.py` uses Saaras v4 in verbatim mode. It resamples a request copy to 16 kHz (REST STT works best at 16 kHz and the synchronous REST path supports up to 30 seconds) while leaving the archived 24 kHz WAV unchanged. ASR output is not gold truth: human review must resolve disagreements. See https://docs.sarvam.ai/api-reference/speech-to-text/transcribe.

In `reports/synthetic_asr_comparison.csv`, compare the hypothesis against the exact human-reviewed Hindi transcript and set `human_decision=PASS` only after listening to all meaningful differences. If you edit `hi_text_reviewed`, rerun the ASR audit; reference-text hashes intentionally invalidate stale ASR review decisions without repeating calls when only text metrics can be recalculated.

### 3. Complete audio/transcript review

Edit `manifests/synthetic_audio_review.csv` for each generated item:

- `hi_text_reviewed`: exactly what the waveform says, with competition orthography.
- `audio_review_status=PASS`: acceptable intelligibility and no severe artifacts.
- `boundary_status=PASS`: no word/sentence clipped at the start or end.
- `transcript_fidelity_status=PASS`: transcript verified against listening and ASR disagreements resolved.

Do not mark transcript fidelity PASS just because ASR matches the TTS prompt. ASR can share errors, omit fillers, or normalize numbers.

### 4. Bilingual translation audit

Create (only if absent) the editable sentence-by-sentence review queue:

```powershell
python scripts/build_translation_review.py
```

For the current three-record smoke pilot, review the sentence rows for `synhi-0001`, `synhi-0002`, and `synhi-0003` first (typically nine sentence rows). Fill `hi_text_reviewed`, `en_text_reviewed`, and `translation_review_status=PASS` only after bilingual checking. Review the remaining rows before synthesizing those records; do not expand the TTS batch until the three-record path passes. Check entities, every digit, lakh/crore units, negation, conditions and corrections in the full utterance context. The `synhi-0010` candidate was changed to “tomorrow evening”; that candidate still requires a bilingual review. Never use `--force` after manual edits unless you intentionally want to recreate the sheet.

### 5. Hindi word-level alignment

Accept the model conditions for https://huggingface.co/ai4bharat/indicwav2vec-hindi and authenticate with `hf auth login`, then install the alignment dependencies and run:

```powershell
python -m pip install -r requirements-alignment.txt
python scripts/align_hindi_words.py --max-records 3 --allow-pending  # diagnostics only
python scripts/export_alignment_review.py
```

Use `--allow-pending` only for a small diagnostic smoke test. After transcript review, rerun without this flag. Review timings in `manifests/hindi_alignment_review.csv`, especially low-posterior words and the first/middle/final words. If transcript text changes, realign because alignments are bound to an exact transcript hash. CTC alignment can force-fit a wrong transcript; timestamps are candidates, not ground truth.

### 6. Build only fully reviewed synthetic Part A records

```powershell
python scripts/build_part_a_synthetic_ready.py
python scripts/validate_manifest.py manifests/part_a_synthetic_ready.jsonl --root .
python scripts/audit_hours.py manifests/part_a_synthetic_ready.jsonl
```

The builder writes to a separate manifest and fails closed if any review gate is pending. It does not append to `manifests/part_a.jsonl`. Passing these checks finishes only the reviewed synthetic branch, not full Part A.

### 7. Record reproducibility state

```powershell
python scripts/build_part_a_run_card.py
```

The run card contains artifact hashes, dependency versions, current Git commit (if available), and pipeline counts; it does not store API keys. Archive exact TTS/ASR outputs and configuration. API outputs can be nondeterministic, so reproducibility means reusing archived results where deterministic reconstruction is not possible.

## Before declaring Part A complete

1. Finish review on the synthetic examples used; expand the synthetic bank only after ASR/alignment/translation QA passes on the pilot.
2. Process the real-data branch separately: source licence/redistribution evidence, exact source-file and interval provenance, human-corrected verbatim transcript, English targets, Hindi word timings, validation, and hour accounting.
3. Make one combined Part A JSONL only from approved real and synthetic records.
4. Run the official-format validator and source-hour audit on the *combined* manifest; enforce the 200-hour limit, with real interval union and each distinct synthetic output counted once.
5. Freeze the dataset, run card, code commit, manifests, review sheets, hashes and QA statistics; verify the build from a clean checkout.

Part B remains out of scope until the combined Part A release passes its dataset audit and reproducibility checks.

## Real IndicVoices branch (run only after its transcript review is complete)

### A. Approve source provenance before using records

For each source row in `manifests/pilot_source_files.csv`, resolve `redistribution_review`, `consent_review`, and `source_interval_review` from documented source terms/access conditions and a clear decision about whether the HF chunk itself or the original parent recording is the counted source. The source interval field must be approved explicitly. Do not set these to APPROVED merely because the Hugging Face README shows CC BY 4.0; preserve attribution, repository/version and exact source hash. Confirm source files in `data/raw/indicvoices_hindi/` still match their hashes.

### B. ASR cross-check reviewed real transcripts

After completing `corrected_hi_text`, `transcript_review_status`, `boundary_complete`, `transcript_faithful`, `intelligibility`, and `self_contained_meaning` in `manifests/pilot_transcript_review.csv`, run:

```powershell
python scripts/run_sarvam_asr_audit.py --root . --review-csv manifests/pilot_transcript_review.csv --output-jsonl data/real/asr_outputs.jsonl --output-csv reports/real_asr_comparison.csv --max-records 23
```

The REST endpoint rejects input clips over 30 seconds in this helper. If a candidate exceeds the limit, use the Sarvam Batch API or create a compliant reviewed subclip; do not silently truncate. The ASR comparison is evidence for human review, not an automatic transcript pass.

### C. Draft context-aware English translations

Only rows with a transcript status of PASS/APPROVED are processed. The helper sends the whole utterance and its sentence list as context to Sarvam Chat Completions (`sarvam-105b`) and requires JSON output with one candidate English translation per Hindi sentence. It caches candidates, stores the request ID/model and transcript hash, and preserves human edits only when the source transcript hash is unchanged.

```powershell
python scripts/draft_real_english_translations.py --dry-run --max-records 3
python scripts/draft_real_english_translations.py --max-records 3
```

The second command calls the API; set `SARVAM_API_KEY` locally first. Review `manifests/real_translation_review.csv`: populate/verify `en_text_reviewed`, set `translation_review_status=PASS` only after checking intent, names, amounts, dates, phone/account digits, negation, conditions and self-corrections. Never accept a translation draft solely because its JSON parses.

### D. Align Hindi words and inspect boundaries

After reviewed transcripts have `transcript_review_status=PASS`:

```powershell
python scripts/align_reviewed_hindi_csv.py --max-records 3
python scripts/export_alignment_review.py --input data/real/hindi_word_alignments.jsonl --output manifests/real_alignment_review.csv
```

If the gated model isn't installed/accepted, follow the alignment setup in step 5. Then listen with the alignment CSV open and set `timing_review_status=PASS` only after reviewing flags and timing around the beginning, middle and end.

### E. Finalize real, then combine approved branches

```powershell
python scripts/build_part_a_real_ready.py
python scripts/build_part_a_synthetic_ready.py
python scripts/build_final_part_a.py
python scripts/validate_manifest.py manifests/part_a.jsonl --root .
python scripts/audit_hours.py manifests/part_a.jsonl
python scripts/build_part_a_run_card.py
```

The real finalizer requires source-registry `redistribution_review` and `consent_review` to be approved. The combined release command reads `part_a_real_ready.jsonl` and `part_a_synthetic_ready.jsonl`, rejects duplicate IDs, validates the WAV/JSONL schema, unions real source intervals, counts each distinct synthetic source file once, and will not write a new final manifest if any error occurs or estimated total hours exceed 200.
