# VaniStream — Real-Time Hindi → English Speech-to-Speech Translation

**Inter-IIT Tech Meet 15.0 · Sarvam AI High-Prep Problem Statement**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.9.1](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white)
![Base: Hibiki-Zero 3B](https://img.shields.io/badge/Base-Hibiki--Zero%203B-1f6feb)
![Dataset: 199.41 h](https://img.shields.io/badge/Part%20A-199.41h%20%7C%2040%2C732%20clips-2ea44f)
![Container: PASS 3/3](https://img.shields.io/badge/Container-PASS%203%2F3-2ea44f)

> **Documents:** [Final Report (PDF)](docs/final_report.pdf) · [Mid-Term Report (PDF)](docs/midterm_report.pdf) · [Problem Statement (PDF)](docs/problem_statement.pdf) · [Training Recipe](TRAINING.md) · [Model Card](model_card.md) · [Data Card](data_card.md)

---

## Overview

VaniStream is an end-to-end streaming **Hindi → English speech-to-speech translation (S2ST)** system that translates live Hindi speech into 24 kHz English speech while the speaker is still talking — with **no external ASR, MT, LLM, or TTS at inference time**.

### What We Were Tasked With
- **Live simultaneous translation:** Translate conversational Hindi (often code-mixed with English) into natural English speech in real time over WebSocket (`80 ms` frames, offline container).
- **Hard linguistic constraints:** Hindi is verb-final (SOV) while English puts the verb early, and emitted audio cannot be retracted (*no take-backs*). Amounts (`lakh`, `crore`), digits (OTPs, PNRs, account numbers), names, negations, and self-corrections must survive accurately.
- **Two-phase deliverable:**
  - **Part A:** Build a reproducible, ≤ 200 h Hindi speech dataset with verbatim transcripts, word-level timings, and sentence-level English translations.
  - **Part B:** Fine-tune Sarvam's base **Hibiki-Zero 3B** streaming checkpoint solely on Part A data (with Bulbul v3 English targets) and deploy it as a self-contained offline service.

### What We Did
We engineered a **199.41 h (40,732-clip)** verified Hindi corpus blending public data, volunteer recordings, and voice-cloned synthetic dialogues rich in numeric entities and self-repairs. We then built **34,682 causally aligned training pairs**, audited Hibiki-Zero 3B mechanistically, adapted it with **rank-64 LoRA + post-hoc WiSE-FT scaling (`×0.65`, depth `×0.40`, audio `T=0.6`)**, and finished with **GRPO-style latency RL (`RL u300`)** to bring streaming latency below Base while preserving translation quality.

---

## Part A Architecture — Hindi Speech Data Engine

![Part A Data Engine Architecture](assets/architecture/part_a_data_engine.png)

**Core Components (`src/01_data_engine/`):**
- **Three Audio Sources:**
  - *Public corpora (`109.93 h`):* Row-level gated filtration across 8 Hindi/Hinglish corpora (`filtration_and_scraping/`).
  - *Volunteer recordings (`2.98 h`):* 312 consented 10–60 s clips from 99 speakers across 14 prompt categories.
  - *Voice-cloned synthetic speech (`86.50 h`):* Spec+LLM dialogues and YouTube transcripts rendered with **OmniVoice** across 220 voices (19 L1 accents), verified by closed-loop ASR and WavLM speaker-similarity checks (`tts_corpus_builder/`, `voice_cloning/`).
- **Audio Preprocessing:** Safe stereo downmix, 24 kHz mono PCM-16 normalization, and pause-aware splitting (10–60 s clips).
- **ASR & Forced Alignment:** **Indic-Transcribe-Core** transcribes verbatim spoken Hindi; **Vakyansh CTC** generates initial word timestamps, later rebuilt with **`HindiAlignNew`** (`hindi_aligner/`) to eliminate boundary defects across all 40,732 clips.
- **Punctuation & Monotone Translation:** **Cadence** restores sentence boundaries; **IndicTrans2** drafts faithful translations (`en_text`), refined via **SimAlign** word links and **DeepSeek v4.1 Flash** to produce monotone streaming candidates (`en_alt`).
- **Validation:** Schema, duration, audio-header, and 200-hour cap verification before emitting the §5.2 JSONL manifest (`core_pipeline/`).

---

## Part B Architecture — Causal Pairs, Fine-Tuning & RL

![Part B Causal Architecture](assets/architecture/part_b_causal_architecture.png)

**Core Components (`src/02_causal_pairs/` – `src/07_mechanistic_audit/`):**
- **Target Synthesis & Alignment:** All English targets are synthesized with **Bulbul v3** (`shubh`, `en-IN`, 24 kHz, pace `1.0`, temp `0.7`) and word-aligned using **MFA 3.4.5** (`0` zero-width spans across all 40,732 clips).
- **Causal Silence Planner (`Tight+`):** Pairs **SimAlign** (mBERT layer-8) Hindi→English word links with Hindi word end times to schedule each English word on the `80 ms` Mimi grid so no word is spoken before its source context (`5 ms` faded silence splicing, Hindi-only augmentation).
- **LoRA SFT (`src/03_lora_sft/`):** Rank-64 LoRA on all 354 linear modules of Hibiki-Zero 3B (`148.63M` trainable params, 2× weighting on numbers and named entities), trained on 33,421 cached pairs across group-disjoint 92/3/5 splits.
- **WiSE-FT Scaling (`src/04_weight_scaling/`):** Post-hoc weight interpolation (`×0.65` uniform, `×0.40` depth transformer) plus audio temperature `T=0.6` recovers fluency and speech naturalness without retraining.
- **GRPO-Style Latency RL (`src/05_rl_grpo/`):** Rank-16 temporal-only LoRA trained with pause-unit checkpoint rewards (prefix quality, negation, entity recall, gated end offset) and audio-only KL regularization to produce the submitted **`RL u300`** model (`T_text=0.65`).
- **Evaluation & Mechanistic Audit (`src/06_evaluation/`, `src/07_mechanistic_audit/`):** Unified 1,998-clip test harness plus logit-lens/ablation analysis confirming speak-or-wait decisions form in the final temporal layers (`L26–L27`).

---

## Results Summary

Evaluated on the **1,998-clip held-out test split** (full tables and confidence intervals in the [Final Report](docs/final_report.pdf) and [Model Card](model_card.md)):

| Model | MetricX-24 ↓ | chrF++ ↑ | Intent ↑ | Entity Recall ↑ | Negation Flips ↓ | LAAL (s) ↓ | UTMOS ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (Hibiki-Zero 3B)** | 7.66 | 62.07 | 0.317 | 0.560 | 0.293 | 3.89 | 3.81 |
| **V2 ×0.65 (+dep040) + T=0.6** | **7.48** | 65.10 | **0.434** | 0.601 | **0.240** | 4.54 | **3.96** |
| **RL u300 (submitted)** | 7.52 | **65.28** | 0.407 | **0.604** | 0.297 | **3.76** | **3.96** |

- **Supervised Best (`V2 ×0.65 (+dep040) + T=0.6`):** Outperforms Base on **all 12 quality metrics**, with the largest gains on amounts (`+0.256`), digit strings (`+0.190`), and naturalness (`UTMOS +0.15`).
- **Submitted RL Model (`RL u300`):** Eliminates the `+0.65 s` latency overhead — reaching **`3.76 s` LAAL** (faster than Base) at unchanged translation quality (`MetricX 7.52`), while trading back part of the intent and negation gains.
- **Deployment Ready:** Self-contained offline WebSocket container (`0.0.0.0:8000/ws`, `/health` in `8.0 s`, `RTF = 0.31`) passed **3/3** official verification sessions.

---

## Repository Structure

```text
├── README.md                 # Project overview & architecture summary
├── TRAINING.md               # End-to-end training & reproducibility guide
├── model_card.md             # Model specifications, full tables & limitations
├── data_card.md              # Part A dataset composition & §5.2 schema
├── LICENSE                   # Competition IP & non-redistribution notice
├── assets/architecture/      # Part A and Part B architecture diagrams
├── docs/                     # Problem statement, mid-term & final reports, container info
└── src/
    ├── 01_data_engine/       # Filtration, voice cloning, corpus builder, core pipeline & HindiAlignNew
    ├── 02_causal_pairs/      # Bulbul v3, MFA 3.4.5, Tight+ planner, augmentation & splits
    ├── 03_lora_sft/          # Version 2 rank-64 LoRA SFT
    ├── 04_weight_scaling/    # WiSE-FT ×0.65, depth ×0.40 & audio T=0.6
    ├── 05_rl_grpo/           # GRPO-style temporal RL (RL u300)
    ├── 06_evaluation/        # Held-out evaluation harness
    └── 07_mechanistic_audit/ # Logit-lens & ablation analysis
```

---

## Quickstart & Compliance

Setup and reproduction commands for each stage are documented in [`TRAINING.md`](TRAINING.md). Per the Sarvam Inter-IIT Problem Statement (§10.3–§10.5), audio files, model weights, and Sarvam API outputs are excluded from this repository; see [`LICENSE`](LICENSE).
