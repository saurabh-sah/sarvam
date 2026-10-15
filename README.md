# Sarvam — Streaming Hindi-to-English Speech Translation

> **Inter-IIT Tech Meet 15.0 · Speech-to-Speech Translation Challenge**  
> Data pipeline first: curated Hindi audio → verified verbatim transcripts → word-level timing → reviewed English translations → reproducible dataset release.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Current focus](https://img.shields.io/badge/current%20focus-Part%20A%20data%20engineering-0A7B83)](#current-status) [![Audio contract](https://img.shields.io/badge/audio-mono%20PCM16%20%40%2024%20kHz-6A5ACD)](#part-a-dataset-contract)

This repository contains the data-engineering pipeline for the Sarvam Inter-IIT Tech Meet 15.0 challenge: building a high-quality dataset and, later, fine-tuning a supplied model for **streaming Hindi speech → English speech translation**.

The project is deliberately proceeding in small, auditable increments. It does **not** yet claim a completed Part A dataset, a fine-tuned checkpoint, or a deployed streaming system. The current focus is validating each data transformation and keeping unreviewed records out of the final manifest.

## Why this problem is interesting

A real-time speech translator must do more than produce a fluent sentence after hearing a complete recording. It must preserve intent while producing irreversible audio incrementally. Hindi’s subject–object–verb structure can delay decisive information until late in an utterance; premature generation can guess or commit to an action before the verb or a self-correction is heard.

The data and later evaluation focus on failure modes that sentence-level translation metrics can miss:

- **Intent:** agents, actions, negation, conditions, requests, refusals and corrections.
- **Entities:** names, places, dates, phone/account identifiers, digit sequences, amounts and units such as lakh/crore.
- **Hindi–English code-switching:** English-origin words spoken inside Hindi sentences.
- **Causally safe streaming:** low first-audio delay without premature commitments that later need to be withdrawn.
- **Audio delivery:** intelligible, continuous English speech with no protocol violations.

The competition’s final KPI weighting makes intent accuracy (18 points), entity accuracy (18) and latency (16) particularly important, followed by translation quality (12) and audio naturalness (6). Dataset audit and deployment gates are prerequisites, not optional polish.

## Current status

### Part A — dataset engineering (**in progress**)

Implemented or prototyped:

- **IndicVoices profiling:** a shuffled sample of 3,000 Hindi training rows was inspected without decoding audio. The sample contained 398 speakers; median clip duration was 6.397 s; 777 rows were 10–30 s, totalling approximately 3.0566 h before quality filtering.
- **Real-audio pilot:** 23 candidate records, 5.147 minutes total, 23 speakers and three scenarios (8 Extempore, 8 Read, 7 Conversation). Exported as mono 24 kHz PCM-16 WAV for manual review.
- **Quality observations:** manual listening found noticeable background noise and unclear/clipped beginnings or endings in some clips. Dataset-level “excellent” flags were not treated as sufficient evidence of intelligibility.
- **Controlled synthetic text bank:** 36 Hindi utterance/English translation candidates across 14 domains, with emphasis on numbers, amounts, entities, negation, conditions, self-corrections and code-switching.
- **TTS prototype:** Hindi speech candidates generated using Sarvam Bulbul v3, language code `hi-IN`, speaker `shubh`, WAV/24 kHz, with declared pace/temperature and cached output provenance.
- **ASR cross-check:** integrated Sarvam Saaras v4 in verbatim mode to compare generated speech with candidate transcripts. ASR is used as an independent disagreement detector, not as ground truth.
- **Hindi word-alignment prototype:** local CTC forced-alignment pipeline with separate word-level review exports. Low-confidence alignments and timing candidates remain subject to manual audit.
- **Fail-closed dataset assembly:** separate real/synthetic ready-manifest builders and a combined builder check review gates, schema, source accounting and the 200-hour cap before writing final output.
- **Reproducibility tooling:** source registries, stable IDs and hashes, cached non-deterministic API outputs, review sheets, source-hour audit and a run-card generator.

### Measured pilot facts (not full-dataset claims)

| Measurement | Current observation | Interpretation |
|---|---:|---|
| IndicVoices rows inspected | 3,000 | Shuffled metadata sample, not a census |
| Unique speakers in sample | 398 | Coverage observed in this sample |
| Median duration | 6.397 s | Many rows are short chunks |
| Rows of 10+ seconds | 777 / 3,000 | About 3.0566 h before quality review |
| Initial audio pilot | 23 records | 5.147 min; QA pilot only |
| Persistent-noise flag in initial pilot | 8 / 23 | Requires listening-based decisions |
| Synthetic seed utterances | 36 | Text bank; translations still need review |
| Initial synthetic TTS sample | 3 utterances | Listening performed; further gates remain |

A rough extrapolation of the 10+ second sample to the reported 445,160 Hindi training rows suggests a large potential pool, but it is **not** an estimate of approved usable hours: sample representativeness, duplication, overlapping source intervals, source permissions and transcript/audio failures have not been resolved at full scale.

### Explicitly not complete yet

- Final, reviewed and frozen Part A dataset.
- Full source rights/provenance decisions and parent-recording interval accounting for real data.
- Completed bilingual translation review and approved word-level timings for all candidate records.
- Final combined JSONL and reproducibility release audit.
- Part B fine-tuning, model evaluation, streaming WebSocket service and final container.

## Pipeline design

~~~text
Real speech source (IndicVoices candidate)
  └─ metadata profile → source/licence register → small pilot
      → audio + verbatim transcript review → ASR cross-check
      → Hindi word alignment → English translation draft/review
      → provenance + interval/hour audit → real-ready JSONL

Controlled Hindi seed bank
  └─ versioned Hindi/English text candidates → Bulbul v3 Hindi TTS
      → cached WAV + generation metadata → listening + Saaras ASR
      → transcript correction → Hindi word alignment
      → bilingual English review → synthetic-ready JSONL

real-ready JSONL + synthetic-ready JSONL
  └─ schema/WAV validation + duplicate-ID checks + source-hour audit
      → combined Part A manifest (only when every release gate passes)
~~~

Each branch remains separate until its review gates pass. Candidate manifests are intentionally not the official final manifest.

## Part A dataset contract

The target Part A records follow the competition’s dataset specification. The pipeline validates:

- **Audio:** mono, 16-bit PCM WAV, 24 kHz; positive duration, no longer than 60 seconds.
- **Hindi transcript:** verbatim speech, including meaningful fillers/repetitions and self-corrections; English-origin words represented in Devanagari as spoken; sentence-final punctuation.
- **Hindi word timings:** start/end timestamps for each transcript word, ordered, finite, non-negative and within clip duration. Aligner output is only a candidate until audited.
- **English translation:** sentence-level and semantically faithful, preserving names, numbers, monetary units, negation, conditions and corrected intent.
- **Provenance:** source/version, file identity/hash, real-source interval or synthetic generation source, model/voice/configuration and required source/translation metadata.
- **Budget:** no more than 200 hours. Real recordings are accounted for by the union of source intervals; each distinct synthetic audio file counts once under the competition rules.
- **Human gates:** audio quality, boundary completeness, transcript fidelity, translation fidelity, timing review and source rights cannot be inferred from file-format checks alone.

The validator is intentionally conservative. It catches structural defects but cannot prove that speech is intelligible, transcript wording is verbatim, translations preserve meaning, rights permit redistribution, or acoustic alignment is correct.

## Current design decisions

1. **Start with a small pilot, not a bulk download.** This exposes schema, audio, transcript and licensing problems before major storage and review costs accumulate.
2. **Treat IndicVoices as a candidate, not an automatically approved source.** Its public README identifies CC BY 4.0, but source access conditions, attribution and exact redistribution permissions still need documented review.
3. **Keep complete short utterances when useful.** The competition’s 10–60 s range describes evaluation sessions; it is not a universal 10-second minimum for every Part A record. Reject fragments, not duration alone.
4. **Investigate parent recordings before scaling chunked audio.** The Hugging Face chunk metadata omits original source offsets; separate full recordings and JSON annotations may recover context and correct source-hour accounting. Do not download all five large archives until a small parent-match experiment justifies it.
5. **Start synthetic data with controlled text.** Paired, versioned utterances isolate TTS fidelity from translation-generation errors. Expand by measured error category rather than by volume alone.
6. **ASR is a verifier, not the authority.** Orthographic and punctuation differences are useful diagnostics; disagreement triggers listening and review, never automatic replacement of the reference transcript.
7. **Forced alignment is not proof.** A CTC aligner can fit an incorrect transcript. Preserve confidence signals and manually audit word boundaries, especially names and number sequences.
8. **Fail closed.** Pending review, missing provenance, stale transcript hashes, unreviewed word timings or an hour-budget violation block finalization.

See [docs/decision_log.md](docs/decision_log.md), [docs/source_audit.md](docs/source_audit.md) and [docs/pilot_review_and_source_decision.md](docs/pilot_review_and_source_decision.md) for decisions, assumptions and unresolved issues.

## Repository structure

This is a high-level guide to the current project areas. Audio and generated data are selectively ignored, although exploratory pilot directories currently exist in the repository; these should remain **candidate artefacts only**, not approved training data.

~~~text
sarvam/
├── configs/
│   ├── part_a.yaml                 # language, audio and hour-budget constraints
│   └── synthetic_tts.json          # pinned Sarvam TTS settings
├── data/
│   ├── raw/                        # local source audio; intended to stay private
│   ├── interim/                    # normalized/processed audio; intended to stay private
│   └── synthetic/
│       ├── hindi_seed_bank.jsonl   # controlled text/translation candidates
│       ├── hindi_seed_bank_v1_1.jsonl
│       ├── hindi_repair_seed_bank_v1.jsonl
│       ├── asr_outputs.jsonl       # cached ASR result records
│       ├── asr_repair_outputs.jsonl
│       ├── hindi_word_alignments.jsonl
│       └── audio_repair/           # local repair WAVs; review sharing restrictions
├── docs/
│   ├── source_audit.md
│   ├── decision_log.md
│   ├── pilot_review_and_source_decision.md
│   ├── archive_size_and_next_experiment.md
│   ├── SYNTHETIC_PIPELINE.md
│   ├── PART_A_v0_7_NEXT_STEPS.md
│   └── alignment_and_tts_repair_v0_9.md
├── manifests/
│   ├── source_registry.csv
│   ├── pilot_candidates.jsonl
│   ├── pilot_source_files.csv
│   ├── pilot_transcript_review.csv
│   ├── synthetic_audio_repair_review.csv
│   ├── synthetic_translation_review.csv
│   ├── synthetic_translation_repair_review.csv
│   ├── hindi_alignment_review.csv
│   ├── hindi_alignment_word_review.csv
│   └── part_a.jsonl               # final target manifest; currently empty
├── pilot_strict_5_10/              # exploratory duration cohort
├── pilot_strict_10_60/             # exploratory duration cohort
├── reports/                        # profiling, pilot, ASR and QA outputs
├── schemas/
│   └── part_a_record.schema.json
├── scripts/                        # CLI entry points; see summary below
├── src/sarvam_parta/
│   ├── validator.py
│   ├── hours.py
│   ├── hf_pilot.py
│   ├── synthetic_tts.py
│   ├── asr_qa.py
│   └── ctc_alignment.py
├── tests/                          # unit/regression tests for the data pipeline
├── requirements-pilot.txt
├── requirements-synthetic.txt
├── requirements-asr.txt
├── requirements-alignment.txt
├── pyproject.toml
├── .gitignore
└── README.md
~~~

Important CLI groups in `scripts/`:

- **Source intake:** `inspect_hf_dataset.py`, `profile_hf_dataset.py`, `build_hf_pilot.py`, `map_indicvoices_parent_sources.py`, `index_indicvoices_parent_archive.py`, `audit_pilot_wavs.py`.
- **Synthetic candidate generation:** `validate_synthetic_texts.py`, `synthesize_hindi_seed_audio.py`, `run_sarvam_asr_audit.py`.
- **Review and alignment:** `build_translation_review.py`, `draft_real_english_translations.py`, `align_hindi_words.py`, `align_reviewed_hindi_csv.py`, `export_alignment_review.py`, `export_alignment_word_review.py`.
- **Validation and release:** `build_part_a_synthetic_ready.py`, `build_part_a_real_ready.py`, `build_final_part_a.py`, `audit_hours.py`, `build_part_a_run_card.py`, `validate_manifest.py`.

The tree omits individual WAVs and generated artefacts. See the actual repository for the precise current file list; review CSVs and ignored files can differ by machine.

## Setup

Python 3.11+ is the current development target. On Windows PowerShell:

~~~powershell
git clone https://github.com/saurabh-sah/sarvam.git
cd sarvam

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
~~~

Dependencies are separated by stage so metadata-only work does not require every audio/ML dependency:

~~~powershell
# Metadata profiling / pilot extraction
python -m pip install -r requirements-pilot.txt

# Synthetic Hindi TTS
python -m pip install -r requirements-synthetic.txt

# Saaras ASR cross-check
python -m pip install -r requirements-asr.txt

# Hindi CTC alignment
python -m pip install -r requirements-alignment.txt
~~~

Install only the dependency group required for your current stage. Some stages require Hugging Face authentication and acceptance of the acoustic model’s access conditions; API stages require a Sarvam API key.

## Reproducible workflow

### 1. Inspect and profile IndicVoices metadata

First review and accept the current [IndicVoices dataset terms](https://huggingface.co/datasets/ai4bharat/IndicVoices) and authenticate with Hugging Face. Metadata inspection disables audio decoding to avoid unnecessary TorchCodec/FFmpeg dependencies.

~~~powershell
hf auth login
python scripts/inspect_hf_dataset.py --dataset ai4bharat/IndicVoices --config hindi --split train --samples 3
python scripts/profile_hf_dataset.py --dataset ai4bharat/IndicVoices --config hindi --split train --max-rows 3000 --output reports/indicvoices_profile.json
~~~

Profiling is a bounded sample, not a census. Network failures are separate from audio-decoding compatibility. Do not infer whole-dataset quality from these statistics.

### 2. Export a small candidate pilot

~~~powershell
python scripts/build_hf_pilot.py --dataset ai4bharat/IndicVoices --config hindi --split train --target-minutes 5 --min-duration 10 --max-duration 60 --max-scanned 3000 --max-per-speaker 1
~~~

For duration-cohort and stricter quality pilots, see [docs/archive_size_and_next_experiment.md](docs/archive_size_and_next_experiment.md) and [docs/pilot_review_and_source_decision.md](docs/pilot_review_and_source_decision.md). Candidate exports are **not** final data. Do not append them to `manifests/part_a.jsonl` before review.

### 3. Validate the seed bank and synthesize a tiny batch

~~~powershell
python -m pip install -r requirements-synthetic.txt
python scripts/validate_synthetic_texts.py
python scripts/synthesize_hindi_seed_audio.py --dry-run --max-records 3
~~~

For a live run, set `SARVAM_API_KEY` only in the current shell/session. Never put credentials in source files, manifests, README, or commits. Read [docs/SYNTHETIC_PIPELINE.md](docs/SYNTHETIC_PIPELINE.md) first.

**Privacy:** audio created with competition API credits must be kept in private storage and must not be published or redistributed. Verify ignore status before adding any audio artefacts to Git.

### 4. Run an ASR cross-check

~~~powershell
python scripts/run_sarvam_asr_audit.py --dry-run --max-records 3
python scripts/run_sarvam_asr_audit.py --max-records 3
~~~

Requires `SARVAM_API_KEY`. Outputs are cached with audio/settings fingerprints to avoid repeat calls for unchanged inputs. Inspect `reports/synthetic_asr_comparison.csv`. Do not treat an ASR transcript or WER/CER score as automatic proof of correctness.

### 5. Review transcripts, translations and alignments

- Complete the human review fields in the local synthetic-audio review CSV and the relevant translation review CSV.
- Review English targets bilingually; pay special attention to names, numbers, negation, conditions, self-corrections and monetary units.
- Accept the [AI4Bharat Hindi CTC model](https://huggingface.co/ai4bharat/indicwav2vec-hindi) terms and authenticate with `hf auth login` before alignment.
- Run the aligner after transcript review. Diagnostic-only pending mode is for smoke tests; pending or diagnostic outputs are not final alignments.

~~~powershell
python -m pip install -r requirements-alignment.txt
python scripts/align_hindi_words.py --max-records 3
python scripts/export_alignment_review.py
python scripts/export_alignment_word_review.py
~~~

Forced alignment can assign plausible times to incorrect text. Manual inspection of word boundaries and confidence flags is required.

### 6. Build branch manifests and final audit

The finalizers fail closed and write separate outputs for real and synthetic branches. The combined manifest is written only if both branch files exist, IDs are unique, validation passes and the source-hour estimate stays within the cap.

~~~powershell
python scripts/build_part_a_synthetic_ready.py
python scripts/build_part_a_real_ready.py
python scripts/build_final_part_a.py

python scripts/validate_manifest.py manifests/part_a.jsonl --root .
python scripts/audit_hours.py manifests/part_a.jsonl
python scripts/build_part_a_run_card.py
~~~

These are **end-stage commands**, not a promise that the current review sheets will pass. If release gates are pending, the builders should stop and report blockers; complete the reviews instead of bypassing them.

## Part B — planned after Part A freeze

Part B has not started. Once the dataset is approved and frozen:

1. Inspect the released Sarvam checkpoint, supported training interface and inference code; establish an unchanged-checkpoint baseline.
2. Generate English target audio for supervised pairs using the required Bulbul v3 configuration: speaker `shubh`, language code `en-IN`, 24 kHz; archive settings and exact outputs.
3. Align English target words and manually audit names, amounts and numbers.
4. Start with supported parameter-efficient fine-tuning (for example, LoRA/adapters) if compatible with the supplied model; benchmark full fine-tuning only if architecture and compute justify it.
5. Compare baseline and fine-tuned versions on a held-out, speaker/source-separated evaluation set.
6. Measure translation quality, intent/entity accuracy, time to first English audio, ongoing lag, end-of-input completion and audio naturalness.
7. Experiment with streaming-aware supervision and chunk/latency policies only when supported by the released checkpoint; avoid premature commitments in Hindi verb-final constructions.
8. Deploy the fine-tuned checkpoint behind the required WebSocket protocol, without an external ASR→MT/LLM→TTS translation cascade; package dependencies and weights for offline inference and validate with the official harness.

The exact training architecture, hyperparameters and streaming method depend on the checkpoint and code released by the organizers. Those choices will be made from measured baselines, not assumed in advance.

## Source references and data handling

- [AI4Bharat IndicVoices dataset and README](https://huggingface.co/datasets/ai4bharat/IndicVoices) — candidate natural/spontaneous Hindi speech; verify current access and licence terms.
- [IndicVoices paper](https://arxiv.org/abs/2403.01926) — dataset design and collection process.
- [IndicVoices preprocessing code](https://github.com/AI4Bharat/IndicVoices/tree/master/data_prep_scripts) — chunk extraction from original audio and JSON annotations.
- [Sarvam TTS API](https://docs.sarvam.ai/api-reference/text-to-speech/convert) — TTS configuration and response format.
- [Sarvam speech-to-text API](https://docs.sarvam.ai/api-reference/speech-to-text/transcribe) — ASR configuration.
- [AI4Bharat Hindi wav2vec2/CTC model](https://huggingface.co/ai4bharat/indicwav2vec-hindi) — candidate local acoustic model for word alignment.

**Licensing and privacy:** a repository-level licence does not replace source/version-level terms and attribution review. Do not commit gated, sensitive or redistribution-restricted recordings. Do not publish Sarvam API outputs made using competition credits, secrets, or competition model weights.

## Development and tests

Run unit and regression tests from the project root:

~~~powershell
python -m unittest discover -s tests -v
~~~

Tests cover manifest/audio validation, source-hour accounting, pilot selection, synthetic TTS caching, ASR comparison/cache behaviour, CTC alignment, review preservation and finalization gates. A passing unit suite validates code paths and invariants; it does **not** certify the real dataset or substitute for manual review and the competition harness.

## Guiding principle

**Build an auditable data pipeline before scaling data or fine-tuning a model.** Every included record should be traceable, acoustically faithful, semantically correct, temporally aligned, legal to use, and reproducible from archived inputs.
