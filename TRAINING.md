# Training & Reproducibility Guide (`TRAINING.md`)

End-to-end training recipe for **Team VaniStream**'s real-time Hindi → English streaming speech-to-speech translation (S2ST) system submitted to the **Sarvam Inter-IIT Tech Meet 15.0** competition.

All numbers, hyperparameters, and design decisions below are grounded in the End-Term Report (`docs/final_report.pdf`) and `docs/container_info.txt`.

> **Internal naming alias:** In plots and the container image, the supervised starting point for RL — **`V2 x0.65 (+dep040) + T=0.6`** — is aliased as **`v9_best`** (`models/u300_t065` in the container holds merged `v9_best` + `RL u300` decoded at `T_text = 0.65`).

---

## 1. System Overview & Pipeline

```
Part A (199.41 h, 40,732 clips)
   │
   ├─► Group-disjoint 92/3/5 split (37,515 train / 1,219 val / 1,998 test)
   ├─► Bulbul v3 English targets (shubh, en-IN, 24 kHz, pace 1.0, T=0.7)
   ├─► MFA 3.4.5 English alignment + HindiAlignNew rebuild + SimAlign mBERT L8
   ├─► Tight+ causal silence planner (K=1, m=0.25 s, 4 s start budget, 3 s holds)
   └─► Hindi-only augmentation (1 clean + 2 augmented copies)
           │
           ▼
Stage 1: LoRA SFT Version 2 (r=64, α=2 direct, 354 linears, step 1,500 / 2,100)
           │
           ▼
Stage 2: Post-hoc WiSE-FT scaling (uniform s=0.65, depth s=0.40, T_a=0.6)
           │   └─► V2 x0.65 (+dep040) + T=0.6  [alias: v9_best]
           ▼
Stage 3: Latency RL / GRPO-style policy gradient (r=16 temporal-only, update 300)
               └─► RL u300 (submitted; T_a=0.6, T_text=0.65, top_k=250)
```

---

## 2. Base Checkpoint Specification

| Property | Value |
| --- | --- |
| Architecture | Sarvam Hindi→English adaptation of Kyutai **Hibiki-Zero 3B** (Moshi/Hibiki family) |
| Repository | `dhruvsarvam/sarvam-base-checkpoint` (private HF repo) |
| Pinned revision | `d11f5f7adddd4e9d96666d8ca810815b232e44fd` |
| Parameters (excl. Mimi) | `3,131,686,912` (`5.83 GiB` in `bf16`) |
| Frame rate / stride | `12.5 Hz` (`80 ms` per frame; `1,920` samples @ `24 kHz` mono PCM16) |
| Token streams | `33` total: `1` English text + `16` English audio + `16` Hindi audio |
| Acoustic-to-semantic lag | `2` frames (`160 ms`) |
| Input EOS token | Out-of-vocabulary codec value `2048` |
| Context window | `3,000` frames (`240 s`) |
| Tokenizer | `tokenizer_spm_48k_multi6_2.model` |
| Codec | `mimi-pytorch-e351c8d8@125.safetensors` |

### Parameter Breakdown (Final Report Table XI)

| Module Family | Parameters | Share | Linears |
| --- | ---: | ---: | ---: |
| Temporal transformer (28 causal layers) | `1,761,722,368` | 56.25% | 112 |
| Depth transformer (6 serial layers) | `905,981,952` | 28.93% | 216 |
| Audio input embeddings (`32 × 2,049`) | `134,283,264` | 4.29% | — |
| Text embedding & output head | `196,610,048` | 6.28% | 1 (head) |
| Depth I/O, norms & heads | `133,089,280` | 4.25% | 25 |
| **Total (excl. Mimi)** | **`3,131,686,912`** | **100%** | **354** |

---

## 3. Part B Training-Pair Construction

Source code: `src/02_causal_pairs/` (with `mfa_alignment/` and `dataset_splits/`).

### 3.1 Group-Disjoint 92/3/5 Split

Real (`29,502` clips, `112.91 h`) and synthetic (`11,230` clips, `86.50 h`) pools are split independently by the finest available identity across `9,361` disjoint groups so no speaker, source recording, or base cloned voice crosses splits:

- **Speaker ID:** Volunteer (`99`), Kathbath (`42`), Lahaja (`70`), MUCS Hinglish (`497`), IndicVoices (`880`), IndicVoices-R (`368`).
- **Source recording:** FLEURS (`speaker_id` unknown), Rasa (`Male`/`Female`), Shrutilipi (recording-level IDs).
- **Base cloned voice:** `392` raw voice variants collapsed to `220` base voices.

| Split | Clips | Hours | `en_text` / `en_alt` | Planned Pairs | Cached Pairs (Mimi) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | `37,515` | `183.46` | `26,961` / `10,554` | `33,587` | `33,421` |
| Val | `1,219` | `5.98` | `857` / `362` | `1,095` | `1,090` |
| Test (held out) | `1,998` | `9.97` | `1,465` / `533` | not planned | not planned |
| **Total** | **`40,732`** | **`199.41`** | **`29,283` / `11,449` (28%)** | **`34,682`** | **`34,511`** |

*Note:* `171` planned pairs whose tokenizer pieces crossed a word boundary were skipped during Mimi caching (`34,682 − 171 = 34,511`). Planned hours: `172.55 h` (train), `5.73 h` (val). Test split views: `1,408` real (`5.64 h`) + `590` synthetic (`4.32 h`).

### 3.2 English Target Synthesis (Bulbul v3)

- **Model:** `bulbul:v3`
- **Voice:** `shubh`
- **Language:** `en-IN`, mono `24 kHz`
- **Pace:** `1.0` (mean English length `15.31 s` vs `17.62 s` Hindi — ~13% shorter before causal silence insertion)
- **Temperature:** `0.7` (avoids flat prosody at 0.01–0.4 and digit/name instability at 0.85–1.0)
- **Target text selection:** monotonic alternative `en_alt` where present (`11,449` records), else faithful `en_text` (`29,283` records).

### 3.3 Word-Level Forced Alignment

- **English targets — MFA 3.4.5:** Replaced `Qwen3-ForcedAligner-0.6B` (which produced `48,169` zero-width words = `3.01%` in `58.91%` of clips on its 80 ms slot grid). MFA uses `english_us_arpa` (`10 ms` frame shift), G2P-expanded lexicon (`33,262` normalized word types, `0` OOV), two passes (beams `10/40`, then `100/400`).
  - Aligned: **`40,732 / 40,732`** primary targets (`173.20 h`, `1,618,683` words, `5,869,309` phones), `0` zero-width / overlapping / out-of-bounds spans, **`40,729` (99.993%)** exact transcript matches (3 repeat their final word). Same config used for the `11,449` `en_alt` targets.
- **Hindi sources — rebuilt `HindiAlignNew`:** Audited and rebuilt the original `vakyansh-wav2vec2-hindi-him-4200` character-CTC aligner to fix six boundary defects. Realigned all `40,732` clips (`199.41 h`) with `0` failures, word-count mismatches, or fallback words.
  - Voiced-frame F1 (proxy metric, 510 held-out clips / 2.54 h): original CTC `0.776` → MFA 3.4.5 IndicMFA `0.825` → **`HindiAlignNew` `0.936`** (before-start `3.7 ms`, after-end `8.7 ms`). Source code: `src/01_data_engine/hindi_aligner/`.

### 3.4 Word Linking & Tight+ Causal Silence Planner

1. **Spoken-form mapping:** Written English words mapped to spoken MFA words (`37,511 / 37,515` train records: `29,346` 1-to-1 + `8,165` remaps such as `"7:09"` → `"seven oh nine"`). Bare punctuation merged into neighboring words.
2. **Word linking:** **SimAlign** using **multilingual BERT layer 8**, mutual argmax + 1 IterMax round. Each English token gets at most one Hindi link. Only content words advance the Hindi frontier; `111` stop-list function words inherit the frontier.
3. **Causal deadline formula** (Δ = `80 ms`, lookahead `K`, margin `m`):
   - `u_j = max(u_{j-1}, max L_j)` if `e_j` is linked content, else `u_{j-1}`
   - `r_j = max(r_{j-1}, t_end_hi(h_{min(n-1, u_j + K)}) + m)`
   - `N_j = max(N_{j-1}, ceil((r_j - t_start_en(e_j))_+ / Δ))`
4. **Tight+ policy** (selected over Exact, Safe, and Tight in 300-step pilots, Table VI):
   - `K = 1` Hindi word lookahead, `m = 0.25 s` margin
   - `4 s` clip-start budget; `3 s` holds at sentence ends and commas
   - Hindi trailing silence trimmed/capped at **`1 s`** (`2,398` train tails = `7.1%`; `1,960` clips = `5.8%`)
5. **Backward silence placement order:** (1) existing sentence/comma gaps up to `0.9 s`; (2) mid-phrase gaps up to `0.3 s`; (3) clip start up to `4 s`; (4) holds up to `3 s` at sentence ends then commas; (5) remainder at start.
6. **Splicing & filtering:** `80 ms` silent chunks inserted at gap midpoints (≥ `20 ms` real gaps) with **`5 ms` linear fades** (no speech removed). Drop pairs needing `> 8 s` start silence (`3,918` train, `121` val) or `< 0.45` English/Hindi word ratio (`6` train, `3` val), plus `4` unmapped train pairs.
7. **Resulting statistics (Train):** start silence mean `3.96 s` / median `4.00 s` / p90 `5.92 s`; added silence mean `7.09 s` / p50 `6.24 s` (`15.31 s` clean + `7.09 s` = `22.40 s` vs `17.60 s` Hindi = `1.27×` expansion); `3.42` splices/clip; **`0`** early tokens relative to planner deadlines.

### 3.5 Hindi-Only Augmentation

Applied **only** to the Hindi input side before Mimi caching so English targets stay clean. Each clip has `1` clean + `2` augmented token copies; per epoch a deterministic hash of `(seed, epoch, pair_id)` selects one copy uniformly (`33.8%` clean, `66.2%` augmented; with `20%` of augmented copies drawing 0 transforms, ~`53%` of samples are degraded).

Number of transforms per augmented copy: `k ∈ {0,1,2,3,4}` with probabilities `(0.20, 0.35, 0.30, 0.12, 0.03)`.

| Transform | Share of Applied | Range |
| --- | ---: | --- |
| Noise (6 profiles) | 30.3% | `5–20 dB` SNR (50% bursts of `350–1,200 ms`) |
| Gain | 22.4% | `−24` to `+6 dB` |
| Synthetic reverberation | 22.4% | `RT60` `0.15–0.50 s` |
| Telephone band-pass | 13.2% | HP `250–400 Hz`, LP `3,000–3,800 Hz` |
| Time masking (dropouts) | 7.9% | `1–4` cut-outs of `15–50 ms` |
| Polarity inversion | 3.9% | phase flip |
| Time stretch / shift | **Disabled** | would shift Hindi words against fixed English deadlines |

---

## 4. Stage 1: LoRA SFT Version 2

Source code: `src/03_lora_sft/` (superseded baseline: `src/03_lora_sft/`).

| Hyperparameter | Value |
| --- | --- |
| Adapter type | Fresh LoRA (`B = 0` at init, step 0 identical to Base) |
| Rank (`r`) | `64` (preserves ~`18.3` ranks/B density of Moshi 7B `r=128` at 3.13B) |
| Scaling (`α`) | **`2`** applied **directly** (`W' = W + s · α · B A`, not `α/r`; `α_eff = 128` under `α/r` convention) |
| Target modules | **All `354` linears**: `112` temporal + `1` text head + `241` depth (fused QKV injected per projection) |
| Trainable params | **`148.63M` fp32** (`4.75%` of backbone); Mimi, embeddings (`313.21M`), and norms frozen |
| Loss | Native Moshi multistream loss: text:audio `1:1`; semantic codebook `100` vs `1` for other `15` (`100/115` of audio); `PAD`/`EPAD` weight `0.5` |
| Entity/number weighting | `w = min(2, 1 + n + e)` (`n`: numbers/amounts/dates; `e`: spaCy `PERSON, NORP, GPE, LOC, FAC, ORG, PRODUCT`); negation tokens weight `1` |
| Optimizer | AdamW, `β = (0.9, 0.95)`, weight decay `0.1`, grad clip `1.0` |
| Schedule | OneCycle, peak LR **`3e-5`**, `5%` linear warm-up |
| Precision | `bf16` weights/compute, `fp32` LoRA parameters |
| Batching | Length-bucketed micro-batch `4 ×` grad accum `4 =` **`16` pairs/step** |
| Training pairs & steps | `33,421` cached train pairs, `1` epoch = **`2,100` steps** (checkpoint every `150` steps) |
| Checkpoint selection | **By decoding, NOT validation loss:** **`step 1,500`** (val loss `1.695` vs `1.690` at step 2,100; best decoded MetricX `8.41` vs `8.46`) |

*Why all 354 linears?* Temporal-only adapters scored worse in 300-step pilots (MetricX `9.07` vs `8.79`, Hypothesis H12).

*Why select by decoding?* Version 1's validation loss fell smoothly to `1.88` while its decoded test MetricX regressed severely (`9.09` vs `7.66` Base, H21).

---

## 5. Stage 2: Post-Hoc WiSE-FT Scaling (`V2 x0.65 (+dep040) + T=0.6`)

Source code: `src/04_weight_scaling/`.

Unscaled Version 2 (`s = 1.0`) improves intent (`+0.081`) but overshoots: test MetricX `8.39` (`+0.73` worse than Base; `0.65` of the gap is in the text stream, H15) and LAAL `5.44 s` (`+1.55 s` slower). Rather than retraining, we interpolate in weight space (`W' = W + s_p · α · B_p A_p`) and tune audio sampling temperature on the `1,053`-clip validation subset:

| Parameter | Value | Effect / Justification |
| --- | --- | --- |
| Uniform scale `s` | **`0.65`** | Best of 11 scales (`0.40–1.00`): only scale significantly better than Base on val MetricX (`7.039` vs `7.263`), recovered `0.62` MetricX & `0.73 s` LAAL on test (Table XV), halved long pauses (`4.96 → 2.61/min` on val; `4.76 → 2.36/min` on test) |
| Depth transformer scale `s_depth` | **`0.40`** | Cut LAAL `−0.15 s`, raised UTMOS to `3.844` (cost `−0.68` chrF, n.s. MetricX change) |
| Audio temperature `T_a` | **`0.6`** | Cut slurring; with `s_depth=0.40`, reached val spoken MetricX `7.45`, UTMOS `3.933`, intent `0.477`, LAAL `−0.04 s` vs `×0.65` |
| Text temperature `T_text` / `top_k` | `0.8` / `250` | Kept default for `V2 x0.65 (+dep040) + T=0.6` (lower `T_text` buys accuracy at extra lag) |
| Deployment | Merged `bf16` | Zero adapter overhead at inference |

---

## 6. Stage 3: Latency Reinforcement Learning (`RL u300`)

Source code: `src/05_rl_grpo/`.

Because `65%` of supervised training targets start at or above the `4 s` budget (median `4.00 s`), further supervised training (Version 3, H22) worsened context lag (`+1.61 s`) and MetricX (`+0.70`). We therefore optimize latency directly on model rollouts using a GRPO-style policy gradient with an audio-only KL penalty.

### 6.1 Configuration (Final Report Table XIV)

| Setting | Value |
| --- | --- |
| Starting weights | Merged **`V2 x0.65 (+dep040) + T=0.6`** (`v9_best`) |
| Adapter | Fresh rank-**`16`** LoRA, **`α = 32`** (applied as `α/r = 2`, ~`17M` params), **`112` temporal-transformer linears only**; **depth transformer frozen** |
| Reference policy | Same model with RL adapter multiplied by `0` (`max |log r| = 0` verified before training) |
| Prompts | `8,000` drawn from train split (`5,704` real, `2,296` synthetic; prefers early start/end: median target head `3.68 s`, p90 `4.32 s`; `34%` contain negation); **`7,998` kept** (`≤ 45 s`, **`34.4 h`**) |
| Noise prepend | `25%` of clips prefixed with `2–4 s` noise (`10–25 dB` below speech), Hindi times shifted to match |
| Rollouts | **`G = 4`** per clip, `10` clips per update, up to `8` non-flat groups kept |
| Rollout sampling | `T_a = 0.6`, `T_text = 0.8`, `top_k = 250` |
| Loss & credit | Plain policy gradient with per-clip group baseline (fixed normalizer `C = 8,000`; 1 pass/batch so PPO/DAPO clips never activated). Tokens credited with checkpoint rewards at or after sampling step (audio tokens credited `+2` frames later for channel delay) |
| KL penalty | Audio tokens only, `k3` estimator, **`β = 0.02`** (max observed `0.0014`) |
| Optimizer | AdamW `(0.9, 0.999)`, LR **`3e-6`**, `10`-update warm-up, grad clip `1.0` |
| Seed & schedule | Seed **`20261204`**, `400` updates (~`40 s`/update); stopped twice by dev chrF++ guard (`−2.20`, then `−1.74` after rollback) |
| Submitted checkpoint | **Update `300`**, decoded at **`T_text = 0.65`**, `T_a = 0.6`, `top_k = 250` |

### 6.2 Pause-Unit Checkpoint Rewards & Guards (Final Report Table XIX)

Hindi word times are segmented into pause units at gaps `≥ 0.35 s` (units `< 4` words merged; `> 15` words split at clause boundaries). Each unit end `+ 1 s` defines a checkpoint (`K` total), plus one final checkpoint. Each term is centered per clip across its `G=4` rollouts and scaled by batch std (with floor).

| Term | Definition (scored at) | Weight | Floor |
| --- | --- | ---: | ---: |
| `R1` | `chrF (β = 2)` of output so far vs. reference words already due under Tight+ deadlines (each checkpoint) | `1.5 / K` | `0.02` |
| `R2` | `−|English − Hindi negation count|` (unit after a negation; end) | `0.5` | `0.1` |
| `R3` | Recall of entities due, numbers by value (unit after; end) | `0.25` | `0.05` |
| `R4` | `chrF++` of whole output (end) | `0.25` | `0.01` |
| `R5` | `−(end − Hindi end − 2 s)`, capped at `8`; set to **`−8` if `R4 < 0.535`** (end) | `0.6` | `0.1` |
| Pre-speech | `−`number of words emitted before first Hindi word *(never fired)* | `0.5` | `0.5` |
| Guards | Length ratio outside `[0.8, 1.3]`: `−2`; repeated 3-gram: `−2`; fillers: `−1`; pauses `> 3 s`: `−0.5` each (max `−1.5`) | raw | — |

### 6.3 Selection Caveat

On the 200-clip dev suite + 267-clip disjoint confirmation suite, **RL u250 at `T_text = 0.6`** was the most balanced point (`−0.06` / `−0.05` ΔMX, `−0.62` / `−0.68 s` ΔLAAL). **RL u300 at `T_text = 0.65`** was chosen for submission to save an additional `0.46 s` dev / `0.51 s` confirm LAAL; on the held-out 1,998-clip test set it achieved `ΔLAAL = −0.78 s` and `ΔMX = +0.03` (n.s.) vs `V2 x0.65 (+dep040) + T=0.6`, while giving back part of intent (`−0.026`) and negation (`+0.057` flip rate).

---

## 7. Pinned Artifacts, Revisions & Known Discrepancies

| Artifact | Source: Submission Metadata / `container_info.txt` | Source: Final Report Table XXI |
| --- | --- | --- |
| Base checkpoint | `dhruvsarvam/sarvam-base-checkpoint` @ `d11f5f7adddd4e9d96666d8ca810815b232e44fd` | `dhruvsarvam/sarvam-base-checkpoint` (hash not repeated) |
| **Part A dataset** *(flag)* | `<private-hf-org>/sarvam-midterm-dataset` @ **`485ed9e95b5ed505bbe2025e92a0b49e6c2a390d`** | `<private-hf-org>/sarvam-midterm-dataset` @ **`d2d8f9ed`** |
| Part B pairs | — | `Lorav9T/sarvam-hi-en-s2st` @ `f7c0f198` |
| `V2 x0.65 (+dep040) + T=0.6` adapter | — | `sha256 a0f900f2…`; commit `319c5bd1` |
| Merged submitted weights (`RL u300`) | `<private-hf-org>/sarvam_hf` @ `72098cff11cf934606eaf362770f1575c424c17c` (`models/u300_t065`) | code & logs `sarvam-s2st-rl@5dd646dc` |
| Test IDs hash (1,998 clips) | — | `2910825e` |

> **Transparency note on revision mismatch:** Submission metadata pins `<private-hf-org>/sarvam-midterm-dataset` at `485ed9e95b5ed505bbe2025e92a0b49e6c2a390d` ("audio-verified Part A manifest revision used for training"), whereas Final Report Table XXI cites short commit `d2d8f9ed` for the same repository. Both hashes are documented above pending final Hugging Face repo audit. Likewise, `container_info.txt` points to the merged serving weights repository (`<private-hf-org>/sarvam_hf@72098cff…`), whereas Table XXI cites the RL code commit (`sarvam-s2st-rl@5dd646dc`) and Part B pairs repo (`Lorav9T/sarvam-hi-en-s2st@f7c0f198`).

---

## 8. Container Serving & Official Check Summary

From `container_info.txt`:

- **Format:** Enroot squashfs (`~/submission/vanistream.sqsh`, `11,114,819,584` bytes / `11.1 GB`, `amd64`)
- **SHA-256:** `5b8fd2f180f0533ab7b25041c00b4ea3b67dc9db7ea7b88ea9135992d661b954`
- **Base / runtime:** `nvidia/cuda:12.8.1-base-ubuntu24.04`, Python `3.12` venv at `/opt/venv`, `HF_HUB_OFFLINE=1`, `NO_TORCH_COMPILE=1`
- **Service:** `0.0.0.0:8000`, WebSocket `/ws`, `GET /health`
- **Bundled files:** `/models/model.safetensors`, `config.json`, `mimi-pytorch-e351c8d8@125.safetensors`, `tokenizer_spm_48k_multi6_2.model`
- **Official container check (2026-12-05):** **PASS (3/3 sessions: `check-01`, `check-02`, `check-03`)**, `GET /health` HTTP 200 after **`8.0 s`** (well inside `300 s` limit). Runtime RTF: `0.31` on H100 80 GB.

---

## 9. Repository Code Map

| Stage | Repository Path |
| --- | --- |
| Part A data engine (`data_pipeline`, `notebooks`, `voice_generation`, `tts_corpus_builder`, `hindi_aligner`) | `src/01_data_engine/` |
| Part B training pairs (Bulbul v3, SimAlign, Tight+ planner, `mfa_alignment`, `dataset_splits`) | `src/02_causal_pairs/` |
| Stage 1 LoRA SFT Version 2 (`v2_full`) & Version 1 | `src/03_lora_sft/`, `src/03_lora_sft/` |
| Stage 2 WiSE-FT uniform & depth scaling | `src/04_weight_scaling/` |
| Stage 3 Latency RL (`RL u300`) | `src/05_rl_grpo/` |
| Evaluation suite (1,998-clip test & dev/confirm suites) | `src/06_evaluation/` |
| Mechanistic interpretability & speculative decoding | `src/07_mechanistic_audit/` |
| Compact training evidence, provenance & result tables | `the Final Report tables` |

---

## 10. Compute Environment

- **Target evaluation / training GPU:** `1× NVIDIA H100 80 GB HBM3` (16 CPU cores, 128 GB RAM in Sarvam evaluation harness; offline)
- **Software stack:** CUDA `12.8`, Python `3.12`, PyTorch `2.9.1`
- **Non-determinism:** RL rollouts use multinomial sampling on `bf16` CUDA kernels, so exact trajectories are statistically equivalent rather than bit-identical across runs.
