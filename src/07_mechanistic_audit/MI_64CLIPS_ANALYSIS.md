# Mechanistic Interpretability & Real-Audio Analysis (64 Real Hindi Clips + Multi-Stage Synthesis)

**Primary Evidence:**
- `sarvam_64_real_audio_mi/` (`per_clip_results.csv`, `per_clip_results.jsonl`, `reproducibility_config.json`, `64` `*_layerstats.json`, `192` pooled `.npy` activation files, `64` decoded transcripts)
- `64 clips report` (multi-stage synthesis covering synthetic MI, 30-clip base vs. fine-tuned behavioral eval, 5-clip real patching, and 4-bit quantization check)
- Baseline artifacts (`mi_sarvam_lowvram_artifacts/`, `mi_experiments/`) for cross-validation

**Model Under Audit:** `dhruvsarvam/sarvam-base-checkpoint` (Hibiki-Zero 3B, 3,131,686,912 params, BF16, `NO_CUDA_GRAPH=1`, `seed=42`, NVIDIA H100 80 GB).

---

## 1. Exact Clip & Sample Counts Across Every Experiment

| Experiment / Bundle | Clip / Probe Count | Input Type | What Was Measured | Status |
|---|---:|---|---|---|
| **`sarvam_64_real_audio_mi/`** | **64 real clips** (`12.13 min` total, `50–419` frames = `4.00–33.52 s`) | Real Hindi speech (`fleurs`: 18, `indicvoices`: 17, `scraped`: 15, `other`: 14) across 6 categories | 28-layer residual stats (`1,792` records), `L2/L14/L27` pooled representations (`192` `.npy`), streaming text WER, `decode_ratio`, RTF, VRAM (`9,159` hook calls, **64/64 succeeded**) | **Validated (Descriptive & Behavioral)** |
| **Base vs. FT Behavioral Eval** (`64 clips report` §4) | **30 stratified clips** (`short <8`, `mid 8–20`, `long >=20` words) | Real Hindi speech (`FLEURS`, `IndicVoices`, `Kathbath`, `MuCS`, `Rasa`) | `LMGen` streaming text WER: Base `0.801` (med `0.842`) vs. Sarvam ckpt `0.832` (med `1.000`) | **Descriptive** (text proxy only; no output ASR) |
| **Real-Data Causal Patching** (`64 clips report` §7.2) | **5 clips** (layers `L2`, `L14`, `L27`) | Real Hindi audio | Denoise recovery = `1.0000` at all 3 layers (trivial self-patch / weak counterfactual) | **Inconclusive** (no cross-example donor patching) |
| **Synthetic Baseline MI** (`mi_sarvam_lowvram_artifacts/`, `mi_experiments/`) | **1 synthetic probe** (`24` frames = `1.92 s`, `CORRUPT_CUT=12`) | Synthetic source slice `(17, 33)` | Architecture registry, `pos=0` outlier sink, `L27` logit lens, `depformer` text ablation (`delta=0.0`), patching/zero-ablation controls | **Structure Verified / Patching Invalid** |

---

## 2. Key Scientific Findings Across the 64 Real Hindi Clips

### 2.1 Replication of the `L2` Phase Transition & `L27` Commitment Across All 64 Real Utterances
Aggregating all `1,792` layer records (`64 clips × 28 layers`) in `sarvam_64_real_audio_mi/activations/*_layerstats.json` confirms that the `L2` pivot discovered on the 1 synthetic probe is a **universal architectural property on real Hindi speech**:

| Layer | `l2_mean` (mean ± SD) | `l2_last` (mean ± SD) | Tensor `std` (mean ± SD) | Interpretation |
|---|---:|---:|---:|---|
| **L0** | `2.121 ± 0.017` | `2.024 ± 0.070` | `0.0469 ± 0.0004` | Tight embedding-scale residual |
| **L1** | `1.891 ± 0.029` | `1.777 ± 0.039` | `0.0427 ± 0.0010` | Pre-pivot residual |
| **L2** | **`4.640 ± 1.425`** | `1.632 ± 0.031` | **`0.5295 ± 0.1213`** | **12.4× std jump** (`pos=0` outlier sink onset) |
| **L3–L14** | `4.674 → 4.681` | `1.656 → 1.573` | `0.533 → 0.553` | Stable plateau (`cos_to_prev ~ 1.000`) |
| **L26** | `6.312 ± 1.721` | `3.034 ± 0.342` | `0.5606 ± 0.1285` | Late residual norm buildup |
| **L27** | **`8.133 ± 1.423`** | **`5.283 ± 0.818`** | `0.4570 ± 0.1002` | **Final semantic/logit-lens commitment** (`l2_last` jumps 3.2× from L2) |

![64-Clip Layer Norms](mi_64clips_figures/fig9_64clips_layer_norms.png)
*Figure 9: Mean ± 1 SD residual L2 norms (`l2_mean`, `l2_last`) and tensor `std` across all 64 real Hindi clips.*

### 2.2 Behavioral Evaluation & The Short-Clip PAD-Prefix Confound
Across all 64 real clips, `dhruvsarvam/sarvam-base-checkpoint` achieves **Mean WER = `0.5962`** (Median `0.5712`, SD `0.2030`, min `0.2273`, max `1.0000`), with **`2` zero-decoded clips** and **`4` clips at `WER = 1.0`**:

| Category (`N=64`) | Clips | Mean Frames (Dur) | Mean Decoded Tokens | `decode_ratio` | Mean WER | Median WER |
|---|---:|---:|---:|---:|---:|---:|
| **Numbers** | 8 | 227.9 (`18.23 s`) | 61.8 | 25.2% | **0.479** | **0.443** |
| **LongMonologue** | 12 | 127.8 (`10.23 s`) | 26.9 | 20.8% | 0.515 | 0.561 |
| **NamedEntities** | 12 | 152.7 (`12.21 s`) | 35.8 | 21.9% | 0.521 | 0.504 |
| **Random** | 16 | 142.5 (`11.40 s`) | 30.6 | 19.4% | 0.567 | 0.544 |
| **Disfluencies** | 8 | 127.3 (`10.18 s`) | 25.0 | 16.1% | 0.706 | 0.728 |
| **PureHindi** | 8 | **76.0 (`6.08 s`)** | **6.0** | **7.0%** | **0.897** | **0.890** |

**By Source Corpus:** `other` (`rec-vc` / `rec-man`, 14 clips, mean `239.4` frames) = **`0.453`** WER; `scraped` (15 clips, `118.8` frames) = `0.591`; `indicvoices` (17 clips, `116.7` frames) = `0.625`; `fleurs` (18 clips, `109.9` frames) = `0.685`.

**Critical Diagnostic Discovery (`r = -0.807`):** Text WER correlates strongly and negatively with `decode_ratio` (`r = -0.807`) and clip length `n_frames` (`r = -0.691`). Because streaming Hibiki-Zero emits `PAD = 3` frames while waiting for sufficient Hindi SOV context, **short `4–6 s` utterances (`PureHindi`) end before the model exits its initial pad buffer** (`decode_ratio = 7%`). Thus, high WER on short clips (and the `1.000` median WER in the 30-clip behavioral sample of `64 clips report`) reflects **streaming latency/PAD-buffer truncation** on short clips rather than pure translation failure!

![64-Clip WER and Length Confound](mi_64clips_figures/fig10_64clips_wer_categories.png)
*Figure 10: Streaming text WER across 6 categories (Panel A) and the strong negative correlation with clip duration / `decode_ratio` (Panel B).*

### 2.3 Representation Probing (`L2`, `L14`, `L27` Pooled Vectors, `N=64`)
Analyzing the `192` pooled `(2048,)` vectors (`*_L2_pooled.npy`, `*_L14_pooled.npy`, `*_L27_pooled.npy`) via PCA, pairwise cosine similarity, and Leave-One-Out Cross-Validation (LOOCV) ridge / 4-fold logistic regression:

| Layer | Mean Norm ± SD | Cosine (Same / Diff Cat) | `PC1+PC2` Var | 6-Cat LOOCV (chance=0.167) | 4-Corpus LOOCV (chance=0.250) | `WER` Ridge $r$ | `n_frames` Ridge $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **L2** | `3.240 ± 1.268` | `0.9684 / 0.9573` | **99.2%** | `0.328` (`0.312` LR) | `0.484` | `0.766` | `0.934` |
| **L14** | `3.347 ± 1.437` | `0.9431 / 0.9337` | `96.0%` | **`0.375`** (`0.328` LR) | `0.484` | `0.785` | `0.834` |
| **L27** | **`6.188 ± 0.960`** | `0.8875 / 0.8895` | **`78.5%`** | `0.281` (**`0.344` LR**) | **`0.547`** | **`0.842`** | `0.950` |

**Scientific Interpretation:**
1. **Dimensionality Expansion (`99.2% → 78.5%`):** At `L2`, 99.2% of cross-clip variance lies in 2 dimensions dominated by `1/T` dilution of the `pos=0` outlier sink (`Len_r = 0.934`). By `L27`, cosine similarity drops (`0.968 → 0.888`) and top-2 PCA variance spreads out (`78.5%`), reflecting richer semantic/corpus separation (`4-corpus LOOCV = 54.7%`).
2. **Confound Caution:** Because `Numbers` clips (`18.2 s`) are 3× longer than `PureHindi` clips (`6.1 s`), linear probes predicting `Numbers` (`AUC = 0.857`) or `PureHindi` (`AUC = 0.911`) partially leverage clip-duration encoding (`Len_r = 0.950`). Future probing should length-match clips or strip `pos=0` before pooling.

![64-Clip PCA and Probing](mi_64clips_figures/fig11_64clips_pca_probing.png)
*Figure 11: L27 pooled residual PCA (Panel A) and layer-wise LOOCV accuracy / variance expansion across L2, L14, and L27 (Panel B).*

### 2.4 Hardware, Latency & Quantization Findings Across 64 Clips
- **Peak VRAM:** `6.598–7.219 GB` across `50–419` frames (`r = 0.932` with `n_frames`) — exceeds any strict `4.0 GB` budget, fits easily on 16 GB T4 or 80 GB H100.
- **Unoptimized Streaming RTF:** Mean **`1.304`** (`1.261–1.425`) on H100 (`clip_wall_s` `r = 0.999` with `n_frames`) when running uncompiled `LMGen` with Python activation hooks (`9,159` hook calls, `1,017.9 s` total) — directly motivating **`torch.compile` / CUDA Graphs and Depth-axis speculative decoding** to push `RTF < 1.0` for live 80 ms WebSocket serving.
- **4-Bit Quantization (`bitsandbytes`):** Fails on `moshi.LMModel` due to fused-projection shape mismatches (`64 clips report` §1).
- **Precision Sensitivity (`bf16` vs. `fp32`):** Max logit diff `0.447` (mean `0.064`).

![64-Clip VRAM and Latency](mi_64clips_figures/fig12_64clips_vram_latency.png)
*Figure 12: H100 peak VRAM (Panel A) and streaming wall-clock latency vs. real-time `1.0×` line (Panel B) across all 64 real clips.*

---

## 3. Consolidated Verdict & Implications for Fine-Tuning

1. **What the 64-Clip Run Establishes:** Confirms the `L2` outlier sink (`12.4×` std jump) and `L27` commitment across 64 real Hindi clips, quantifies baseline streaming text WER (`0.596` overall, `0.479` on `Numbers`), reveals the **short-clip PAD-prefix confound** (`decode_ratio r = -0.807`), proves `4-bit` bitsandbytes is incompatible, and measures unoptimized `RTF = 1.304` (justifying speculative decoding).
2. **What Remains Unresolved (Limitations):** Text WER is a secondary proxy (primary competition KPIs evaluate spoken English audio via Whisper + MetricX/Entity/Intent); `depformer` (`906M` params, `delta=0.0` on text) needs audio-codebook ablation; and causal patching still requires **cross-example (donor) patching** rather than self-patching (`1.000` on 5 examples in `64 clips report`).
