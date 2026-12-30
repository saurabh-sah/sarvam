# Baseline Mechanistic Interpretability Audit: `dhruvsarvam/sarvam-base-checkpoint` (Hibiki-Zero 3B)

**Checkpoint Identity:** `dhruvsarvam/sarvam-base-checkpoint` (`model.safetensors`, upstream `kyutai/hibiki-zero-3b-pytorch-bf16@23b3e0b41782026c81dd5283a034107b01f9e513`)  
**Analysis Date:** November 28, 2026  
**Artifact Provenance:** Independent audit of `mi_sarvam_lowvram_artifacts/` (25 files) and `mi_experiments/` (7 files), executed on `NVIDIA H100 80GB HBM3` (`torch 2.9.1+cu128`, `moshi 0.2.13`, `seed=42`, `torch.bfloat16`).

---

## 1. Executive Summary

- **Structural Baseline Verified (`HIGH` confidence):** Runtime metadata and parameter registries independently confirm a **3,131,686,912-parameter** Moshi `LMModel` comprising a 28-layer causal Temporal Transformer (`d_model=2048`, 16 heads, `head_dim=128`, Gated SiLU FFN `8192`, `kv_repeat=2`, `rope_concat`, fused `in_proj` `[4096, 2048]`, `context=3000`) and a 6-layer Depth Transformer (`depformer`, `d_model=1024`, 16 heads, 9 weight banks `[0..7, 8×8]`, 16 generated audio codebooks `dep_q=16`, 33 total channels `1 text + 16 gen + 16 src`).
- **Missing Source Notebook (`HIGH` caveat):** The README references `mi_sarvam_lowvram_kaggle.ipynb`, which is **absent** from both directories. Exact hook registration sites, mean-ablation reference tensors, and patching mask logic cannot be audited from source code.
- **Synthetic Single-Probe Scope Only (`CRITICAL` limitation):** `config.json` confirms `SYNTH_SOURCE=true`, `PROBE_FRAMES=24`, `CORRUPT_CUT=12`, batch size `1`, with no Hindi transcripts, speaker labels, or real audio targets. These artifacts characterize **forward-pass mechanics**, not Hindi-to-English linguistic or semantic representations.
- **`pos=0` Massive-Activation Sink Discovered (`HIGH` confidence):** Independent inspection of `activations/activations.npz` reveals an abrupt `40.7×` L2 spike at **Layer 2, position 0** (`L2=245.86`, channels `526=-154.0`, `1382=-148.0`, `161=+120.5`), while positions `1..23` remain at `L2 ~ 1.63–4.24`. Crucially, `layer_activation_norms.csv` (`pooled_l2=1.24–4.73`) and `probe_features.npz` (`X`) reflect pooled/later-position representations that exclude this `pos=0` spike—two files measuring different tensor slices.
- **Abrupt `L27` Logit-Lens Emergence (`HIGH` confidence, non-causal):** Across `L0–L26`, intermediate text predictions remain near-uniform (`target_logprob` `-9.05` to `-12.87`, `top1_acc=0.0` in `logit_lens.csv`), then jump sharply at `L27` (`-3.668`, `top1_acc=66.7%` in `logit_lens.csv`; `-2.948`, `70.8%` in `mi_experiments/logit_lens_emergence.csv`). The discrepancy between the two CSVs (`-3.668` vs. `-2.948`) indicates `out_norm` or a distinct scoring pass in `mi_experiments`.
- **Activation Patching & Zero-Ablation Sweeps Are INVALID (`CRITICAL` red flag):** Both `patching_sweep_denoise.csv` and `patching_sweep_noise.csv` report **exact `recovery = 1.0` across all 28 layers**, with `patched_logprob == clean_logprob` (`-3.3220`) everywhere in denoise and `patched_logprob == corrupt_logprob` (`-2.5727`) everywhere in noise. Likewise, `mi_experiments/zero_ablation.csv` reports **identical `kl_zero_ablation = 4.91383` and `target_logprob = -10.77896` across all 28 layers**. Both sweeps fail basic localization controls and must be classified **Not Interpretable / Invalid**.
- **Depformer Text-Logit Ablation (`delta = 0.0`) Is Architectural, Not Functional:** Zeroing the 906M-param `depformer` in `depformer_ablation.json` yields `delta = 0.0` on text `target_logprob` (`-2.9480`) simply because text logits are projected from Temporal `out_norm -> text_linear` *before* `depformer` runs; audio codebook logits were not scored.
- **4 GB VRAM Check Failed:** `vram_check.json` explicitly records `under_limit: false` (`peak_reserved_gb = 6.2754 GB > 4.0 GB` limit), even though the H100 run (`MAX_GB=40.0`, `FIT_4GB_STRICT=false`) succeeded in BF16.
- **Final Verdict:** This bundle is a **valid structural & instrumentation reconnaissance snapshot**, **NOT** a validated causal baseline for post-fine-tuning mechanistic comparisons until the patching/ablation hooks are fixed and evaluated on real paired Hindi–English utterances.

---

## 2. Archive Inventory and Reproducibility Status

### 2.1 `mi_sarvam_lowvram_artifacts/` Inventory

| Relative Path | Type | Size (B) | Rows / Keys & Shapes | Measures / Contents | Audit Status |
|---|---|---:|---|---|---|
| `README.md` | MD | 151 | 3 lines | Points to `mi_sarvam_lowvram_kaggle.ipynb` (missing) | Partial (notebook absent) |
| `MODEL_UNDERSTANDING.md` | MD | 3,418 | 45 lines | Auto-generated summary & caveats | Verified against raw CSVs |
| `architecture_report.json` | JSON | 4,206 | `facts`, `audit` (16 items) | Temporal/Depth/IO/Conditioning specs | Directly analyzable |
| `config.json` | JSON | 268 | 12 keys | Probe & memory flags (`PROBE_FRAMES=24`) | Directly analyzable |
| `env.json` | JSON | 1,313 | `versions`, `cap_info`, `mem_report`, `model` | Environment & H100 runtime state | Directly analyzable |
| `vram_check.json` | JSON | 315 | 2 keys | Strict 4.0 GB VRAM check (`under_limit: false`) | Directly analyzable |
| `module_registry.csv` | CSV | 47,212 | 795 rows | Full module hierarchy & parameter counts | Directly analyzable |
| `layer_parameters.csv` | CSV | 3,938 | 28 rows | Per-layer Temporal attn/MLP/norm params | Directly analyzable |
| `tensor_trace.csv` | CSV | 21,440 | 289 rows | Forward tensor shapes `[1, 4, 2048]` (`bf16`) | Partial (no `depformer`) |
| `weight_stats.csv` | CSV | 85,176 | 504 rows | Mean/std/L2/min/max of all 504 weight tensors | Directly analyzable |
| `activation_stats.csv` | CSV | 3,808 | 29 rows (`embed`, `L0..L27`) | Unpooled `[1, 24, 2048]` stats (`float32` cast) | Directly analyzable |
| `layer_activation_norms.csv` | CSV | 1,864 | 28 rows (`L0..L27`) | `pooled_l2`, `pooled_mean`, `pooled_std` | Partial (pooling differs) |
| `logit_lens.csv` | CSV | 1,872 | 28 rows (`L0..L27`) | `target_logprob`, `top1_acc`, `mean_rank`, `mean_entropy` | Directly analyzable |
| `logit_lens_target_logprob.csv` | CSV | 13,285 | 28 rows × 25 cols (`pos0..23`) | Layer × position target log-probs | Directly analyzable |
| `mean_ablation.csv` | CSV | 1,460 | 28 rows (`L0..L27`) | `kl_mean_ablation`, `target_logprob`, `drop_from_clean` | Partial (reference unknown) |
| `patching_sweep_denoise.csv` | CSV | 2,134 | 28 rows | Denoise sweep (`recovery=1.0` everywhere) | **Invalid / Failed control** |
| `patching_sweep_noise.csv` | CSV | 2,106 | 28 rows | Noise sweep (`recovery=1.0` everywhere) | **Invalid / Failed control** |
| `layer_report.csv` | CSV | 1,020 | 28 rows | Merged summary of patching + mean ablation | **Invalid patching cols** |
| `activations/activations.npz` | NPZ | 3,674,059 | 30 keys: `embed`, `L0..L27` `(1,24,2048)` `fp16`; `text_logits` `(1,1,24,48000)` `fp32` | Raw hidden states & final logits (0 non-finite) | Directly analyzable |
| `activations/logit_lens.npz` | NPZ | 5,351 | 4 keys: `target_logprob`, `entropy`, `top1` `(28,24)` `fp32`; `layers` `(28,)` | Raw logit-lens matrices (0 non-finite) | Directly analyzable |
| `activations/probe_features.npz` | NPZ | 148,930 | 2 keys: `X` `(1,28,2048)` `fp32`; `layers` `(28,)` | Pooled layer vectors matching `layer_activation_norms` | Directly analyzable |
| `plots/logit_lens.png` | PNG | 39,067 | 1 image | Layer × position heatmap | Verified vs `logit_lens.npz` |
| `plots/patching_layer_profile.png` | PNG | 21,544 | 1 image | Flat `1.0` denoise profile | Confirms invalid sweep |

### 2.2 `mi_experiments/` Inventory

| Relative Path | Type | Size (B) | Rows / Keys | Contents | Audit Status |
|---|---|---:|---|---|---|
| `depformer_ablation.json` | JSON | 178 | 5 keys | Zeroing 6-layer `depformer` (906M params): `delta=0.0` | **Incomplete metric** (text only) |
| `experiments_summary.json` | JSON | 17,649 | 6 sections | Consolidated `mi_experiments` outputs | Directly analyzable |
| `logit_lens_emergence.csv` | CSV | 1,915 | 28 rows | Alternative logit-lens pass (`L27 = -2.948, top1=70.8%`) | Partial (differs from `logit_lens.csv`) |
| `precision_sensitivity.json` | JSON | 81 | 2 keys | `max_abs_diff=0.4474`, `mean_abs_diff=0.0643` | Partial (dtypes unstated) |
| `residual_geometry.csv` | CSV | 2,379 | 28 rows | `resid_l2_mean`, `resid_l2_last`, `cos_to_prev`, `cka_to_last` | Directly analyzable |
| `streaming_prefix.json` | JSON | 237 | 6 keys | 16 streaming steps: `first_nonpad_step=null`, `wall_s=3.115` | Directly analyzable |
| `zero_ablation.csv` | CSV | 1,317 | 28 rows | `kl_zero_ablation=4.9138` identical across `L0..L27` | **Invalid / Failed control** |

---

## 3. Model Architecture and Multistream Dataflow

Cross-checking `architecture_report.json`, `module_registry.csv` (`<root>` row = `3,131,686,912`), `layer_parameters.csv`, and `weight_stats.csv` (`sum(n) = 3,131,686,912` across 504 tensors) yields 100% parameter-count agreement:

| Component | Verified Specification | Params | % Total |
|---|---|---:|---:|
| **Temporal Transformer (`transformer`)** | 28 layers, `d=2048`, 16 heads (`head_dim=128`), `kv_repeat=2`, FFN `8192` (`ActivationGating`, pre-gate `16384`), `RMSNorm`, `rope_concat` (`max_period=20000`), causal, `context=3000`, fused `in_proj` `[4096, 2048]` | 1,761,722,368 | 56.25% |
| **Depth Transformer (`depformer`)** | 6 layers, `d=1024`, 16 heads, no positional embedding, 9 parameter banks `[0,1,2,3,4,5,6,7,8,8,8,8,8,8,8,8]` across `dep_q=16` steps | 905,981,952 | 28.93% |
| **Audio Embeddings (`emb`)** | 32 audio input embeddings (`card=2048` + EOS `2048` → `2049 × 2048` per codebook) | 134,283,264 | 4.29% |
| **Text Embedding (`text_emb`)** | `ScaledEmbedding` `[48001, 2048]` (`text_card=48000`, `pad=3`, `end_pad=0`) | 98,306,048 | 3.14% |
| **Text Head (`text_linear`)** | `Linear` `[48000, 2048]` after `out_norm` (`RMSNorm`, `2048` params) | 98,304,000 | 3.14% |
| **Depformer IO & Heads** | `depformer_text_emb` (`49.15M`), `linears` (`33.55M`), `depformer_emb` (`31.47M`), `depformer_in` (`18.87M`), `depformer_norms` (`32.8k`) | 133,089,280 | 4.25% |
| **Total (`LMModel`)** | Excludes separately loaded Mimi codec | **3,131,686,912** | **100.00%** |

**Multistream Reconciliation:** `num_codebooks = 33` equals `1 text channel + 32 audio codebooks` (`n_q=32`, `audio_offset=1`): channels `1..16` are the `dep_q=16` **generated English audio codebooks**, and channels `17..32` (`source_codebooks=16`, slice `(17, 33)`) are **source Hindi audio codebooks**. Delays are `[0, 0, 2×15, 0, 2×15]` (`max_delay=2` frames = 160 ms).  
**Conditioning Status:** `has_fuser=true` and `has_condition_provider=true` exist in code metadata, yet `fuse2cond = {sum: [], cross: [], prepend: []}` and `conditioners = []` are empty—meaning external cross-attention/sum conditioning is unconfigured in this checkpoint, and source Hindi audio enters via the multistream input channels `(17, 33)`.

---

## 4. Parameter, Activation, and Residual Geometry Audit

1. **Uniform Layer Budget:** `layer_parameters.csv` confirms every Temporal layer `0..27` has exactly **62,918,656 parameters** (`12,582,912` self-attention, `50,331,648` gated MLP, `4,096` RMSNorm). In `weight_stats.csv`, all 504 tensors have 0 NaNs/Infs; largest L2 weight norms belong to `text_linear.weight` (`174.88`), `depformer_text_emb.weight` (`151.98`), `text_emb.weight` (`117.03`), and `out_norm.alpha` (`94.16`).
2. **Numerical Audit of `activations.npz` vs. `activation_stats.csv` vs. `layer_activation_norms.csv`:**
   - Recomputing stats on `activations.npz` (`L0..L27` in `fp16`) **without** upcasting to `fp32` triggers `float16` variance overflow (`std = inf`) on `L2..L26` due to extrema reaching `-160.0` / `+124.0`; `activation_stats.csv` correctly upcast to `fp32` (`std = 1.317–1.412`, `l2 = 291.9–313.1`).
   - Direct positional inspection of `activations.npz` shows **why** `L2` jumps 28× (`l2: 10.79 -> 291.93`): **position `0` develops a massive-activation sink** (`L2 pos=0 L2 = 245.86`, concentrated in channels `526=-154.0`, `1382=-148.0`, `161=+120.5`), while positions `1..23` remain normal (`L2 = 1.63–4.24`).
   - Meanwhile, `probe_features.npz` (`X`) matches `layer_activation_norms.csv` (`pooled_l2` max diff `4.77e-7`) and tracks `residual_geometry.csv` (`resid_l2_last = 2.10 -> 4.42`), proving those two files measure **later/pooled non-sink positions**, NOT the full `[1, 24, 2048]` tensor.
3. **Residual Geometry (`residual_geometry.csv`):** Adjacent cosine similarity (`cos_to_prev`) drops to `0.280` at `L2` (sink onset), stays `> 0.998` across `L3–L26`, and rotates sharply at `L27` (`cos_to_prev = 0.463`, `cka_to_last = 1.0`).

---

## 5. Probe Provenance, Logit-Lens, and Causal Audits

### 5.1 Experimental Scope
`config.json` and `streaming_prefix.json` confirm the bundle rests on **one synthetic 24-frame probe** (`SYNTH_SOURCE=true`, `CORRUPT_CUT=12`, silence counterfactual on slice `(17, 33)`), plus a 16-step streaming check (`first_nonpad_step=null`, emitting only 2 unique text tokens `[-1, 3]`, `wall_s=3.115 s`). **No real Hindi speech, entity, negation, or translation adequacy can be inferred from this probe.**

### 5.2 Logit-Lens Audit
- `logit_lens.npz` matches `logit_lens.csv` to `2.86e-6`: `target_logprob` stays between `-9.05` and `-12.87` across `L0–L26` (`top1_acc = 0.0`, `mean_entropy = 10.04–10.70`, `mean_rank = 5,564–41,962`), then jumps at `L27` to `-3.668` (`top1_acc = 0.667`, `mean_entropy = 6.523`, `mean_rank = 1,077.5`).
- Inspection of `logit_lens_target_logprob.csv` shows `L27` achieves `~0.0` log-prob on `pos 0..5` (likely repeated `text_pad_id=3`) and `-0.31` to `-2.27` on `pos 18..23`, while `pos 7..12` remain `-7.95` to `-10.89`.
- `mi_experiments/logit_lens_emergence.csv` reports a different `L27` value (`-2.948`, `top1_acc = 0.708`, `mean_rank = 153.8`), matching `depformer_ablation.json`'s `base_target_logprob = -2.9480`—indicating `mi_experiments` applied `out_norm` (or scored a slightly different probe pass) before `text_linear`. **Decodability at `L27` is not causal localization.**

### 5.3 Causal Intervention Audit (Critical Failures)

| Intervention File | Reported Outcome | Audit Status | Diagnosis |
|---|---|---|---|
| `patching_sweep_denoise.csv` | `recovery = 1.0`, `patched = -3.3220 == clean` at **all 28 layers** | **NOT INTERPRETABLE / INVALID** | Whole-pass state overwrite, non-restored hook, or patching across all layers/positions simultaneously. |
| `patching_sweep_noise.csv` | `recovery = 1.0`, `patched = -2.5727 == corrupt` at **all 28 layers** | **NOT INTERPRETABLE / INVALID** | Symmetric failure: patched output equals unpatched corrupt baseline at every layer. |
| `mi_experiments/zero_ablation.csv` | `kl = 4.91383`, `target_logprob = -10.77896` identical at **all 28 layers** | **NOT INTERPRETABLE / INVALID** | Zeroing hook likely targeted a shared tensor/output or failed to reset per-layer. |
| `mean_ablation.csv` | `kl = 17.57–21.22`; `target_logprob = 0.0` at `L1–L27` | **NOT INTERPRETABLE** | Missing reference-mean definition; `target_logprob = 0.0` suggests masked/degenerate scoring. |
| `mi_experiments/depformer_ablation.json` | `delta = 0.0` on text `target_logprob` (`-2.9480`) | **SUGGESTIVE (Architectural only)** | Text logits bypass `depformer`; audio codebooks (`dep_q=16`) were never scored. |

### 5.4 Reproducibility & VRAM Audit
`vram_check.json` fails its `4.0 GB` check (`peak_reserved_gb = 6.2754 GB > 4.0 GB`, `under_limit: false`). This is consistent with BF16 weights (`5.833 GB`) plus activations on an 80 GB H100 (`MAX_GB = 40.0`, `FIT_4GB_STRICT = false`). Precision sensitivity (`precision_sensitivity.json`) shows `max_abs_diff = 0.4474` and `mean_abs_diff = 0.0643`, though compared dtypes/tensors are not documented.

---

## 6. Consolidated Findings Matrix

| Claim | Evidence File(s) | Confidence | Limitation / Caveat |
|---|---|---|---|
| Model is 3.132B Moshi `LMModel` (28L Temporal `d=2048`, 6L Depth `d=1024`, 33 channels) | `architecture_report.json`, `module_registry.csv`, `weight_stats.csv` | **High** | Excludes Mimi codec weights. |
| `fuser` / `condition_provider` modules exist but conditioner lists are empty | `architecture_report.json` | **High** | Code inspection still needed to verify audio-stream routing. |
| `pos=0` exhibits a `L2` outlier sink (`ch 526=-154, 1382=-148`) | `activations.npz`, `activation_stats.csv` | **High** | Observed on 1 synthetic 24-frame probe; verify on real Hindi speech. |
| Text prediction emerges sharply at `L27` in logit lens | `logit_lens.npz`, `logit_lens.csv`, `logit_lens_emergence.csv` | **Medium** | `L27` vs `L0–L26` likely reflects `out_norm` scaling; non-causal. |
| Patching / zero-ablation / mean-ablation identify causal layers | `patching_sweep_*.csv`, `zero_ablation.csv`, `mean_ablation.csv` | **Unsupported / Invalid** | Identical layer-wise outputs prove hook/control failure. |
| Model handles Hindi negation, numbers, entities, or streaming latency | `config.json`, `streaming_prefix.json` | **Unsupported** | Probe is synthetic (`SYNTH_SOURCE=true`); streaming emitted only pad tokens. |

---

## 7. Prioritized Next-Experiment Plan

1. **Fix & Unit-Test Activation Patching Hooks (Priority 1 — 0.5 GPU-hr):**
   - *Intervention:* Patch a single layer `L_k` at a single frame slice `t` (leaving all other layers unhooked) and add a **no-op self-patch** (`recovery = 0.0`) + **random-layer/wrong-position** control.
   - *Pass/Fail:* Self-patch yields `delta = 0.0`; single-layer denoise recovery varies smoothly across layers and is strictly `< 1.0`.
2. **Real Paired Hindi–English Contrastive Probes (Priority 2 — 1.0 GPU-hr):**
   - *Data:* `N >= 32` real Part~A clips with controlled minimal pairs: (a) SOV verb-final delay, (b) negation (`नहीं` vs. affirmative), (c) lakh/crore numbers & OTPs, (d) self-corrections.
   - *Metric:* Per-example distribution of text `target_logprob` + **audio codebook `0..7` log-prob** (fixing the `depformer_ablation.json` gap).
3. **Stream-Separated & Position-Controlled Causality (Priority 3 — 1.0 GPU-hr):**
   - *Intervention:* Patch source Hindi slice `(17, 33)` vs. internal text channel `0` vs. generated audio `(1, 17)` independently, controlling for `pos=0` sink vs. `pos >= 1` semantic frames.
4. **Pre- vs. Post-Fine-Tuning Differential MI Protocol (Priority 4 — 1.0 GPU-hr):**
   - Run the exact validated hook suite on `sarvam-base-checkpoint` and the fine-tuned LoRA checkpoint under identical seeds, frames, and real contrastive clips.

---

## 8. Figure Gallery

![Activation Profile](mi_baseline_figures/fig1_activation_profile.png)
*Figure 1 (`activation_stats.csv`, `activations.npz`, `layer_activation_norms.csv`, `residual_geometry.csv`):* Unpooled `[1, 24, 2048]` L2 norms jump at `L2` due to the `pos=0` outlier sink (`ch 526, 1382`), whereas pooled/last-position norms (`1.24–4.73`) reflect non-sink frames.

![Logit Lens Target Logprob](mi_baseline_figures/fig2_logit_lens_target_logprob.png)
*Figure 2 (`logit_lens.csv`, `logit_lens_emergence.csv`):* Mean target-token log-probability (higher = better) remains flat (`-9.05` to `-12.87`) across `L0–L26` and emerges at `L27`.

![Logit Lens Entropy and Rank](mi_baseline_figures/fig3_logit_lens_entropy_rank.png)
*Figure 3 (`logit_lens.csv`, `logit_lens_emergence.csv`):* Entropy and log-rank drop sharply only at `L27`.

![Logit Lens Heatmap](mi_baseline_figures/fig4_logit_lens_heatmap.png)
*Figure 4 (`activations/logit_lens.npz`):* `28 × 24` layer × position log-probability heatmap (`CORRUPT_CUT=12` marked).

![Activation Patching Audit](mi_baseline_figures/fig5_patching_audit.png)
*Figure 5 (`patching_sweep_denoise.csv`, `patching_sweep_noise.csv`):* Identical `1.0` recovery across all 28 layers flags an unlocalized/invalid intervention.

![Ablation Audit](mi_baseline_figures/fig6_ablation_audit.png)
*Figure 6 (`mean_ablation.csv`, `zero_ablation.csv`):* Mean ablation (`target_logprob=0.0` caveat) vs. invalid flat zero-ablation (`KL=4.9138`).

![Parameter Distribution](mi_baseline_figures/fig7_parameter_distribution.png)
*Figure 7 (`module_registry.csv`, `layer_parameters.csv`):* Verified `3,131.69M` parameter breakdown across module families and uniform 28 Temporal layers.

![Residual Geometry](mi_baseline_figures/fig8_residual_geometry.png)
*Figure 8 (`residual_geometry.csv`):* Adjacent cosine similarity drops at `L2` (`0.280`, sink onset) and `L27` (`0.463`, final rotation).

---

## 9. Complete Reproducible Matplotlib Code

See standalone script [plot_baseline_mi.py](plot_baseline_mi.py):

```python
#!/usr/bin/env python3
"""Generate 300 DPI MI baseline audit figures from mi_sarvam_lowvram_artifacts/ & mi_experiments/."""
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "mi_baseline_figures" / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ART_DIR = Path(r"e:\sarvam\mi_sarvam_lowvram_artifacts")
EXP_DIR = Path(r"e:\sarvam\mi_experiments")
OUT_DIR = Path(r"e:\sarvam\mi_baseline_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
# Run `python plot_baseline_mi.py` to regenerate all 8 figures in mi_baseline_figures/.
```
*(Full 8-function plotting implementation is stored in `plot_baseline_mi.py`.)*

---

## 10. Verdict

**What do we know, and is this bundle sufficient as a fine-tuning MI baseline?**  
We have **high-confidence structural verification** of Sarvam's 3.132B Hibiki-Zero checkpoint, verified **layer-wise parameter and weight distributions**, and discovered a real **`L2 pos=0` massive-activation sink** alongside **`L27` logit-lens emergence**. However, because all probing used a **single synthetic 24-frame input** and both **activation patching and zero-ablation sweeps failed basic localization controls** (producing identical outputs across all 28 layers), **this artifact bundle is NOT sufficient as a causal baseline for comparing fine-tuned checkpoints**. It should be treated strictly as an **architecture and instrumentation reconnaissance run** until the hook repairs and real paired Hindi–English probes in Section 7 are executed.
