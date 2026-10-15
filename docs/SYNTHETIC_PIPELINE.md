# Part A synthetic Hindi TTS pipeline — v0.6

## Why a controlled seed bank first

We are deliberately not asking an LLM to invent thousands of examples in the first experiment. Each seed has a known Hindi utterance and a paired English translation, plus tags for numbers, entities, negation, conditions, and self-corrections. This isolates TTS/audio fidelity from translation-generation errors. The seed translations are **pending bilingual review** and are not approved targets.

## Competition boundary

Part A permits synthetic Hindi speech, but the final audio must still have a transcript matching what was actually spoken, sentence-level English translation, Hindi word-level alignment, complete source metadata, and reproducible provenance. Every generated output is an intermediate candidate. Do not copy it into `manifests/part_a.jsonl` before audio QA, transcript correction, translation review and word alignment.

The TTS adapter is pinned to Sarvam `bulbul:v3`, `language_code=hi-IN`, speaker `shubh`, 24 kHz WAV, pace 1.0 and temperature 0.2 for the first comparison. The official API returns base64-encoded WAV. The adapter decodes, rechecks/resamples to mono 24 kHz PCM-16 without loudness normalization, hashes each audio output, records all request settings and keeps the audio. The API is not guaranteed to regenerate byte-identical audio; cached outputs and their hashes are the reproducibility source of truth.

Sarvam API outputs made with competition credits may be used for the competition but must not be publicly published or redistributed. Store generated audio in a private storage location, do not commit it to a public repository, and disclose the API/model in the data card.

## Setup (Windows PowerShell)

```powershell
python -m pip install -r requirements-synthetic.txt
python scripts/validate_synthetic_texts.py
python scripts/synthesize_hindi_seed_audio.py --dry-run --max-records 3
```

Set the API key in the current terminal only. Never paste it into chat, source code, `.env.example`, a manifest, or Git:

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

This prompts without echoing the key, exposes it only as a temporary environment variable to the running command, then removes it. The command defaults to **at most three new API calls**. Inspect/listen to every generated WAV and complete `manifests/synthetic_audio_review.csv` before expanding the batch.

## Resumability and manifests

- `data/synthetic/hindi_seed_bank.jsonl`: tracked, deterministic text source of truth.
- `data/synthetic/audio/`: TTS WAVs (ignored by Git). Keep these in private backed-up storage for the actual project/dataset.
- `data/synthetic/generated_audio.jsonl`: generation manifest: source text, model/voice/language, rate, pace, temperature, request fingerprint, API request ID and output hash.
- `manifests/synthetic_audio_review.csv`: human QA sheet.

Rerunning with identical text and settings reuses a cached record whose WAV still exists. If settings/text change, the request fingerprint and filename change. Do not delete generated outputs once used in an experiment.

## Human/audio QA gate

For each generated record, listen for missing, repeated, or mispronounced words; verify entities and digit sequences; check beginning/end truncation and silence; correct `hi_text_reviewed`; and set `audio_review_status`, `transcript_fidelity_status`, and `boundary_status` only after listening. Translation candidates need a bilingual reviewer. For TTS input, English-origin words are written in Devanagari and numbers are spelled out as spoken.

For this first 3-record run, do not automatically use ASR to overwrite the source text. ASR disagreement should trigger a review/regeneration decision, not become ground truth. After these examples pass, add an optional independent ASR cross-check and word aligner.

## Recommended next stages

1. Produce exactly three controlled Hindi TTS examples and audit every one.
2. Fix script/text/audio issues before generating further records.
3. Add an independent ASR fidelity check and configurable retry/regeneration policy.
4. Add Hindi word-level alignment using a Hindi-capable aligner, with human audit of timestamps.
5. Review translations, then compile a Part A-compliant manifest with sentence start/end times.
6. Extend the bank by topic/error category; diversify voices only after evaluating the baseline voice.
7. Freeze code/config/seed version and archive non-deterministic API outputs; build the final dataset from these archived artifacts rather than re-calling the API.
