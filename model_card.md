---
language:
- hi
- en
license: other
license_name: sarvam-inter-iit-competition-terms
tags:
- speech-to-speech
- translation
- hindi-english
- s2st
- lora
- wise-ft
- grpo
- rl
- moshi
- hibiki-zero
- real-time
- streaming
- kyutai
datasets:
- <private-hf-org>/sarvam-midterm-dataset
metrics:
- metricx
- chrf
- mqm
- intent_accuracy
- entity_accuracy
- laal
- utmos
- dnsmos
library_name: moshi
pipeline_tag: audio-to-audio
model-index:
- name: sarvam-s2st-rl-u300
  results:
  - task:
      type: speech-to-speech-translation
      name: Real-Time Hindi→English Streaming S2ST
    dataset:
      type: sarvam-midterm-dataset
      name: Sarvam Part A Dataset (Group-Disjoint Held-Out Test Split, 1,998 clips)
      config: hi-en
      split: test
    metrics:
    - type: metricx
      value: 7.52
      name: MetricX-24 (↓)
    - type: chrf
      value: 65.28
      name: chrF++ (↑)
    - type: mqm
      value: 54.7
      name: MQM errors / 100 words (↓)
    - type: intent_accuracy
      value: 0.407
      name: Intent Pass Rate (↑)
    - type: entity_accuracy
      value: 0.604
      name: Entity Recall (↑)
    - type: entity_precision
      value: 0.674
      name: Entity Precision (↑)
    - type: laal
      value: 3.76
      name: LAAL (s, ↓)
    - type: utmos
      value: 3.96
      name: UTMOS (↑)
    - type: dnsmos
      value: 3.42
      name: DNSMOS (↑)
---

# Sarvam S2ST — `RL u300` (Team VaniStream, Inter-IIT Tech Meet 15.0)

End-to-end streaming **Hindi → English** speech-to-speech translation model built by adapting Sarvam's **Hibiki-Zero 3B** checkpoint (Kyutai Moshi/Hibiki family) with causal word-linked training pairs, rank-64 LoRA SFT with post-hoc WiSE-FT scaling, and temporal-only GRPO-style latency RL. Served completely offline as a single merged checkpoint with **no external ASR, MT, LLM, or TTS cascade**.

> **Full recipe:** See [`TRAINING.md`](TRAINING.md). **Dataset details:** See [`data_card.md`](data_card.md). **IP & licence:** See [`LICENSE`](LICENSE).

---

## Model Summary

| Property | Value |
| --- | --- |
| **Submitted Model** | **`RL u300`** (`models/u300_t065`, decoded at `T_a = 0.6`, `T_text = 0.65`, `top_k = 250`) |
| **Supervised Parent** | `V2 x0.65 (+dep040) + T=0.6` (internal alias: `v9_best`, decoded at `T_text = 0.8`) |
| **Base Checkpoint** | `dhruvsarvam/sarvam-base-checkpoint` @ `d11f5f7adddd4e9d96666d8ca810815b232e44fd` |
| **Architecture** | **Hibiki-Zero 3B** (Moshi-based multistream causal Transformer + Mimi codec; **no Whisper encoder**) |
| **Parameters (excl. Mimi)** | `3,131,686,912` (`5.83 GiB` in `bf16`) |
| **Task & Languages** | Real-time streaming Hindi (`hi`, code-mixed) → English (`en-IN`) speech |
| **Audio I/O** | Mono 16-bit PCM (`pcm_s16le`) @ `24 kHz`, `80 ms` frames (`3,840 B` input) |
| **Streaming Service** | Offline Docker/Enroot container, `0.0.0.0:8000`, WebSocket `/ws`, `GET /health` |
| **Serving Speed** | Real-time factor (RTF) `0.31` on `1× NVIDIA H100 80 GB` |
| **Container Check (2026-12-05)** | **PASS** (3/3 sessions: `check-01`, `check-02`, `check-03`), `/health` HTTP 200 in `8.0 s` |
| **Weights Repo (private)** | `<private-hf-org>/sarvam_hf` @ `72098cff11cf934606eaf362770f1575c424c17c` |
| **Code Commit (Report Table XXI)** | `sarvam-s2st-rl@5dd646dc` (`V2 x0.65 (+dep040) + T=0.6` adapter commit `319c5bd1`, `sha256 a0f900f2…`) |

---

## Architecture (Hibiki-Zero 3B)

Unlike encoder–decoder cascade models, **Hibiki-Zero 3B** operates directly on discrete codec streams at `12.5 Hz` (`80 ms` frames; `1,920` samples/frame):

- **33 parallel token streams:** `1` English text + `16` English audio + `16` Hindi audio (acoustic streams lag the semantic stream by `2` frames / `160 ms`). Input EOS is codec value `2048`.
- **Temporal transformer (`1,761,722,368` params, `56.25%`):** `28` causal layers (`112` linears), `3,000`-frame (`240 s`) context. Predicts one English text token per `80 ms` step (or `PAD` id `3` while waiting).
- **Depth transformer (`905,981,952` params, `28.93%`):** `6` layers (`216` linears + `25` depth I/O/norm/head linears = `133,089,280` params). Runs `16` serial codebook steps per frame conditioned on the temporal hidden state and text token.
- **Embeddings & text head:** Audio input embeddings `32 × 2,049` (`134,283,264` params, `4.29%`); text embedding + output head (`196,610,048` params, `6.28%`); tokenizer `tokenizer_spm_48k_multi6_2.model`.
- **Audio codec:** **Mimi** (`mimi-pytorch-e351c8d8@125.safetensors`), causal streaming `24 kHz` codec.

### Training Stages (Summary)

1. **Part B causal pairs:** Group-disjoint `92/3/5` split of Part A (`37,515 / 1,219 / 1,998`). Bulbul v3 English targets (`shubh`, `en-IN`, `24 kHz`, pace `1.0`, temp `0.7`) aligned with **MFA 3.4.5**; Hindi realigned with **`HindiAlignNew`**; linked via **SimAlign** (mBERT layer 8); scheduled with **Tight+** (`K=1`, `m=0.25 s`, `4 s` start budget, `3 s` holds, `1 s` Hindi tail cap, `5 ms` linear fades); Hindi-only augmentation (`1` clean + `2` augmented token copies).
2. **Stage 1 — LoRA SFT Version 2:** Fresh `r = 64`, `α = 2` (direct multiply, `α_eff = 128`) on **all `354` linears** (`148.63M` fp32 params), entity/number token weighting `w = min(2, 1 + n + e)`, OneCycle peak `3e-5`, `2,100` steps over `33,421` cached pairs; **step `1,500`** chosen by decoding.
3. **Stage 2 — Post-hoc WiSE-FT scaling (`V2 x0.65 (+dep040) + T=0.6`):** Uniform scale `s = 0.65`, depth transformer `s = 0.40`, audio temp `T_a = 0.6` (`T_text = 0.8`, `top_k = 250`), merged into one `bf16` checkpoint.
4. **Stage 3 — Latency RL (`RL u300`):** Fresh rank-`16` (`α = 32`, `α/r = 2`) LoRA on **`112` temporal-transformer linears only** (depth frozen); `7,998` train prompts (`34.4 h`, `25%` noise-prepended), `G = 4` rollouts/clip, pause-unit checkpoint rewards `R1–R5` + guards, audio-only `k3` KL `β = 0.02`, lr `3e-6`, seed `20261204`; **update `300`** decoded at **`T_text = 0.65`**.

---

## Held-Out Test Results (`1,998` Clips — Final Report Table II)

Evaluated on the identical **group-disjoint held-out test split** (`1,998` clips: `1,408` real / `5.64 h`, `590` synthetic / `4.32 h`; test IDs hash `2910825e`) using the same evaluator pipeline across every run.

*Δ is `V2 x0.65 (+dep040) + T=0.6` minus `Base`, signed so **positive is better**, with paired clip-bootstrap 95% CIs (`1,000` resamples).*

| Metric | Better | Base | Version 1 | V2 unscaled | V2 ×0.65 | V2 x0.65 (+dep040) + T=0.6 | **RL u300 (submitted)** | Δ (`dep040` vs Base) [95% CI] |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 MetricX-24 | ↓ | 7.66 | 9.09 | 8.39 | 7.77 | **7.48** | 7.52 | +0.18 [0.04, 0.31] |
| T2 chrF++ | ↑ | 62.07 | 61.22 | 61.95 | 64.47 | 65.10 | **65.28** | +3.04 [2.80, 3.77]‡ |
| T3 MQM errors / 100 words | ↓ | 61.9 | 69.3 | 59.0 | 56.6 | 55.0 | **54.7** | +6.9 [4.9, 8.8] |
| T3 critical-error rate | ↓ | 0.693 | 0.741 | 0.666 | **0.647** | **0.647** | **0.647** | +0.046 [0.022, 0.068] |
| I1 intent pass rate | ↑ | 0.317* | 0.262* | 0.399 | 0.428 | **0.434** | 0.407 | +0.116* (+0.075 [0.049, 0.101]) |
| I2 NLI contradiction | ↓ | 0.360 | 0.349 | **0.317** | 0.327 | 0.319 | 0.320 | +0.041 [0.018, 0.065] |
| I3 negation flip rate | ↓ | 0.293 | 0.285 | 0.287 | 0.271 | **0.240** | 0.297 | +0.053 [0.007, 0.100] |
| E1 entity recall | ↑ | 0.560 | 0.551 | 0.537 | 0.583 | 0.601 | **0.604** | +0.041 [0.028, 0.053] |
| E2 entity precision | ↑ | 0.613 | 0.619 | 0.628 | 0.657 | 0.664 | **0.674** | +0.051 [0.019, 0.088] |
| L1 LAAL (s) | ↓ | 3.89 | **3.51** | 5.44 | 4.72 | 4.54 | 3.76 | −0.65 [−0.73, −0.57] |
| L2 end offset (s) | ↓ | 2.10 | 2.02 | 3.58 | 2.93 | 2.76 | **1.93** | −0.66 [−0.78, −0.54] |
| L3 context lag (s) | ↓ | 2.30 | **2.03** | 3.82 | 3.04 | 2.85 | 2.08 | −0.55 [−0.62, −0.48] |
| A1 UTMOS | ↑ | 3.81 | 2.95† | 3.71 | 3.83 | **3.96** | **3.96** | +0.15 [0.14, 0.16] |
| A2 DNSMOS | ↑ | 3.37 | 3.31† | 3.32 | 3.40 | **3.42** | **3.42** | +0.046 [0.042, 0.051] |
| A3 long pauses / min | ↓ | 3.75 | 4.91 | 4.76 | 2.36 | 2.29 | **1.55** | +1.46 [1.30, 1.61] |

**Table footnotes (verbatim from Final Report Table II):**
- **‡** The chrF++ 95% CI is for sentence-level chrF++ (`+3.3`); the Δ shown (`+3.04`) is corpus-level.
- **\*** The LLM judge hit rate limits on `227` clips of Base and `368` of Version 1 (scored as fails); `V2 x0.65 (+dep040) + T=0.6` had `11` further unscored clips. Over the `1,760` clips judged in both Base and `V2 x0.65 (+dep040) + T=0.6`, the paired gain is **`+0.075 [0.049, 0.101]`**. `RL u300`'s judge scored all `1,998` clips.
- **†** Includes a click artefact from Version 1's evaluation; re-measured UTMOS is about `3.67`.

### Key Paired Comparisons on Test

- **`V2 x0.65 (+dep040) + T=0.6` vs `Base`:** Beats Base on **all 12 quality metrics** (every 95% CI excludes zero) at `+0.65 s` LAAL (`4.54` vs `3.89 s`). Anticipated words fell from `1.99%` to `1.53%`.
- **`RL u300` vs `V2 x0.65 (+dep040) + T=0.6` (paired):** Cuts LAAL by **`−0.78 s [0.71, 0.86]`** (`3.76` vs `4.54 s`), end offset by `−0.83 s [0.72, 0.94]`, context lag by `−0.77 s [0.70, 0.84]`, long pauses by `−0.74/min [0.61, 0.88]`, and starts `0.32 s` earlier (`4.74` vs `5.06 s`). MetricX (`+0.03 [−0.09, +0.16]`), chrF++ (`+0.40 [−0.05, +0.88]`), and MQM (`−0.26 [−2.09, +1.62]`) do not change significantly. Intent pass rate drops by `−0.026 [0.001, 0.050]` and negation flip rate rises by `+0.057 [0.010, 0.105]`.
- **`RL u300` vs `Base` (unpaired):** `0.13 s` faster LAAL (`3.76` vs `3.89 s`), better MetricX (`7.52` vs `7.66`), chrF++ (`65.28` vs `62.07`), MQM (`54.7` vs `61.9`), entities (E1 `0.604` vs `0.560`, E2 `0.674` vs `0.613`), and audio (UTMOS `3.96` vs `3.81`, long pauses `1.55` vs `3.75/min`), with slightly later first speech (`4.74` vs `4.63 s`) and slightly higher negation flip rate (`0.297` vs `0.293`).

![Latency vs MetricX and Intent on Held-Out Test Split](assets/results/final_latency_metricx_intent.png)

![RL Latency-Accuracy Frontier](assets/results/final_rl_frontier.png)

---

## Entity & Intent Breakdown (`1,998` Test Clips — Final Report Table III)

| Category | N | Base | V2 x0.65 (+dep040) + T=0.6 | Δ vs Base [95% CI] | RL u300 (submitted) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Entity Recall (↑)** | | | | | |
| Names | 1,067 | 0.642 | 0.679 | +0.037 [0.012, 0.063] | **0.683** |
| Places | 813 | 0.807 | 0.838 | +0.031 [0.001, 0.058] | **0.845** |
| Organisations | 1,095 | 0.558 | 0.574 | +0.016 [−0.015, 0.048] | **0.579** |
| Amounts *(incl. lakh/crore)* | 227 | 0.419 | **0.674** | +0.256 [0.178, 0.335] | 0.661 |
| Dates and times | 926 | 0.636 | 0.635 | −0.001 [−0.028, 0.026] | **0.671** |
| Numbers | 1,158 | 0.364 | **0.390** | +0.026 [−0.005, 0.056] | 0.387 |
| Digit strings | 273 | 0.245 | **0.436** | +0.190 [0.122, 0.254] | 0.388 |
| Products | 67 | 0.343 | **0.493** | +0.149 [0.017, 0.275] | 0.343 |
| **Intent Failure Rate (↓)** | | | | | |
| Negation flips (I3) | 580 | 0.293 | **0.240** | −0.053 [−0.100, −0.007] | 0.297 |
| Negation field | 1,760 | 0.091 | **0.080** | −0.011 [−0.027, 0.005] | 0.091† |
| Self-corrections | 1,760 | 0.033 | 0.025 | −0.008 [−0.018, 0.001] | **0.024†** |
| Roles (who did what to whom) | 1,760 | 0.566 | **0.491** | −0.075 [−0.102, −0.047] | 0.499† |
| Speech act | 1,760 | 0.169 | **0.132** | −0.037 [−0.057, −0.018] | 0.142† |

*† `RL u300` intent fields are evaluated over all `1,998` clips (judge scored every clip), so they are not strictly comparable with the `1,760`-clip paired columns.*

![Entity and Number Error Analysis](assets/results/entity_error_analysis.png)

---

## Intended Use

- **Primary:** Real-time streaming Hindi → English (`en-IN`) speech-to-speech translation under the Sarvam Inter-IIT Tech Meet 15.0 WebSocket serving contract (`port 8000`, `/ws`, offline, causal).
- **Research:** Studying causal silence planning, WiSE-FT post-hoc scaling, mechanistic interpretability of streaming speech LMs, and checkpoint-gated latency RL.
- **Out of scope:** Other language pairs, non-causal/offline batch editing, safety-critical medical/legal/financial interpretation without human verification.

---

## Limitations (Final Report Section VIII)

1. **Single training runs:** Each training configuration is one run, and pilot ablations are 300-step runs scored on 200 clips.
2. **Flat start budget lag:** The flat `4 s` start budget binds for the median target and builds a `1.27×` duration expansion, hence lag, into the Version 2 targets.
3. **Unmatched Base latency:** Base was not decoded at matched latency on the test set (`T_text < 0.8` also trades lag for accuracy on Base, so part of the gain may be reachable by decoding alone).
4. **Proxy alignment metrics:** Aligner (`HindiAlignNew`, MFA) and planner checks are audio-grounded proxies without human gold word boundaries.
5. **RL reward proxy mismatch:** RL rewards and the training stop guard use `chrF`, which missed a `MetricX` loss that only appeared once `MetricX` was added to checkpoint selection.
6. **RL checkpoint selection & negation regression:** RL checkpoints were chosen on a reused 200-clip dev suite; the independent 267-clip confirmation suite and test split disagreed on the chosen setting's MetricX (`+0.48` vs `+0.03`), and the confirmation-favored setting (`RL u250` at `T_text = 0.6`) was never decoded on test. `RL u300` is a single run and raised negation flips on test (`0.297` vs `0.240`) despite its negation reward (`R2`).
7. **In-domain test split:** Every test number comes from our held-out Part A split, which is in-domain, and its synthetic portion comes from the same voice-cloning pipeline (`OmniVoice`) as training.
8. **Test-informed decisions & judge variance:** The test split informed three decisions (text-stream diagnosis H15, retiring the 200-clip fast suite H16, and the final choice between `V2 x0.65 (+dep040) + T=0.6` and `RL u300`), and the LLM judge's run-to-run noise is not included in the reported bootstrap intervals.

---

## Ethical Considerations & Compliance

- **No cascade:** Translation is performed end-to-end by the fine-tuned Hibiki-Zero checkpoint with zero external ASR, MT, LLM, or TTS at inference time (PS §3 Part B).
- **Synthetic audio transparency:** `86.50 h` (`43.4%`) of Part A Hindi audio is voice-cloned with `k2-fsa/OmniVoice` (CC-BY-NC weights) and explicitly tagged `source.synthetic = true`.
- **Volunteer consent:** `312` volunteer recordings (`2.98 h`) were collected with explicit informed consent; the consent CSV containing PII is excluded from this repository.
- **No redistribution:** Base checkpoint weights, derived weights, and Sarvam API outputs (Bulbul v3) are NOT distributed in this repository (PS §10.3–§10.4). See [`LICENSE`](LICENSE).
- **Declared closed/paid APIs (data & eval only, never at inference):** Sarvam Bulbul v3 (`shubh`, `en-IN`), DeepSeek-v4.1-flash (Part A translation refinement/alternatives and LLM evaluation judge).

---

## Reproducibility

| Component | Path / Reference |
| --- | --- |
| Full training recipe | [`TRAINING.md`](TRAINING.md) |
| Part A dataset card | [`data_card.md`](data_card.md) |
| Part A data engine | `src/01_data_engine/` |
| Part B training pairs & MFA alignment | `src/02_causal_pairs/` |
| Stage 1 LoRA SFT Version 2 | `src/03_lora_sft/` |
| Stage 2 WiSE-FT & depth scaling | `src/04_weight_scaling/` |
| Stage 3 Latency RL (`RL u300`) | `src/05_rl_grpo/` |
| Evaluation suite | `src/06_evaluation/` |
| Mechanistic audit & experiments | `src/07_mechanistic_audit/` |

> **Artifact revision note:** Submission metadata pins Part A at `<private-hf-org>/sarvam-midterm-dataset@485ed9e95b5ed505bbe2025e92a0b49e6c2a390d` and merged weights at `<private-hf-org>/sarvam_hf@72098cff11cf934606eaf362770f1575c424c17c`. Final Report Table XXI cites short hash `d2d8f9ed` for Part A and `sarvam-s2st-rl@5dd646dc` for RL code. See [`TRAINING.md`](TRAINING.md#7-pinned-artifacts-revisions--known-discrepancies).

---

## Citation

```bibtex
@misc{vanistream_sarvam_interiit_2026,
  title={Cross-Language Communication: Real-Time Hindi-to-English Speech-to-Speech Translation},
  author={Team VaniStream},
  year={2026},
  howpublished={Sarvam AI Inter-IIT Tech Meet 15.0 Submission},
  note={Hibiki-Zero 3B adapted via Tight+ causal pairs, MFA 3.4.5, HindiAlignNew, rank-64 LoRA SFT, WiSE-FT scaling (x0.65, depth x0.40, T_a=0.6), and temporal-only GRPO-style latency RL (u300, T_text=0.65).}
}
```
