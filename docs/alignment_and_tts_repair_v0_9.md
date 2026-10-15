# Part A v0.9 — what the diagnostic output means and what to do next

## 1. ASR punctuation
Saaras v4's transcript may omit punctuation. Our ASR comparison normalizes punctuation and whitespace before calculating WER/CER, so this is not a lexical mismatch. The final Hindi transcript must still include sentence-final punctuation per the competition rules.

ASR is an independent cross-check, not ground truth. Resolve disagreements by listening to the original 24 kHz WAV.

## 2. Decision for `synhi-0001`
The user heard “fund” where the intended seed text was “रिफंड”; Saaras also returned “fund”. This is a word omission/mispronunciation, not punctuation. Do not approve this candidate for final Part A and do not use its diagnostic alignment for training.

Keep the old output and manifests immutable for reproducibility, and mark it as rejected/needs replacement in the human review sheet. The v0.9 repair seed bank has two alternative candidates:
- `synhi-0001-r1`: uses Latin `refund` only in `tts_text_override` to test code-switched TTS pronunciation. The canonical Hindi transcript candidate stays in Devanagari and must be reviewed against output audio.
- `synhi-0001-r2`: uses the Hindi paraphrase “मेरे पैसे कब तक वापस आएँगे?” with an English target preserving refund semantics.

These are experiments, not approved records. Synthesize only two calls; listen and run ASR again. Choose an actually correct audio, not whichever WER happens to be lowest.

## 3. Why the digit sequence in `synhi-0003` is flagged
The diagnostic alignment reports low CTC posterior for `नौ आठ सात छह पाँच चार तीन दो एक`. This means the selected acoustic model did not assign strong frame-level support to those target tokens. It does not prove the timestamps are wrong, but it requires manual checking because account digits are critical entities. Inspect the per-word start/end values, play the clip around each digit, and reject/realign any span that crosses word boundaries or omits a digit.

The old `hindi_alignment_review.csv` is a record-level summary; it does not contain individual word boundaries. Use the new word-level exporter below.

## 4. Diagnostic alignments vs reviewed alignments
`--allow-pending` writes records with `diagnostic_only=true` and `alignment_status=DIAGNOSTIC_ONLY`. These must never enter Part A. v0.9 also changes the alignment cache policy: if a record was aligned diagnostically while review was pending, a later ordinary run will recompute the alignment after required review statuses are approved, even if audio/transcript hashes match.

## 5. Immediate workflow

### A. Review original candidates
- `synhi-0001`: do not PASS transcript fidelity; add note “TTS/ASR said fund, intended refund; rejected for replacement.”
- `synhi-0002` and `synhi-0003`: if your listening confirms audio and boundaries, fill `hi_text_reviewed` with the exact spoken words; mark `audio_review_status`, `transcript_fidelity_status`, and `boundary_status` PASS only after reviewing each gate. Punctuation differences in ASR do not stop approval.
- For `synhi-0003`, inspect the per-word alignment confidence and timestamps and leave `timing_review_status=PENDING` until timing review is completed.

### B. Synthesize the two repair candidates separately
```powershell
python scripts/synthesize_hindi_seed_audio.py `
  --input data/synthetic/hindi_repair_seed_bank_v1.jsonl `
  --config configs/synthetic_tts.json `
  --output-dir data/synthetic/audio_repair `
  --manifest data/synthetic/generated_audio_repair.jsonl `
  --review-csv manifests/synthetic_audio_repair_review.csv `
  --max-records 2
```
Then run ASR on only these repair candidates:
```powershell
python scripts/run_sarvam_asr_audit.py `
  --review-csv manifests/synthetic_audio_repair_review.csv `
  --generated-manifest data/synthetic/generated_audio_repair.jsonl `
  --output-jsonl data/synthetic/asr_repair_outputs.jsonl `
  --output-csv reports/synthetic_asr_repair_comparison.csv `
  --max-records 2
```
Use the same secure PowerShell API-key method as before. Do not store the API key in files.

### C. Export per-word timings for manual review
After you have an existing alignment JSONL:
```powershell
python scripts/export_alignment_word_review.py `
  --input data/synthetic/hindi_word_alignments.jsonl `
  --output manifests/hindi_alignment_word_review.csv `
  --summary-csv manifests/hindi_alignment_review.csv
```
Each row contains one word, its start/end time, duration, CTC confidence, flags, transcript hash and reviewer fields. Preserve the original record-level summary CSV.

### D. Re-align after the reviewed transcript is accepted
For `synhi-0002` and `synhi-0003`, after setting `hi_text_reviewed` and all three review gates to PASS, run:
```powershell
python scripts/align_hindi_words.py --max-records 3
python scripts/export_alignment_review.py
python scripts/export_alignment_word_review.py
```
The aligner cache must not reuse a diagnostic-only alignment for a final reviewed run.

## 6. Data quality rule
Never change the transcript to match an incorrect TTS output just to make the checks pass. For final Part A, transcript words must match what is actually spoken, translation must preserve the intended semantics, and alignment must be over the reviewed transcript. If TTS dropped a word, either regenerate an acceptable recording or exclude that candidate.
