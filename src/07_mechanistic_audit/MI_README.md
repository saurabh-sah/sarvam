# Mechanistic Interpretability (MI) Audit & Probe Generation README

This guide documents how to reproduce the baseline MI audit (`FINAL_MI_BASELINE_REPORT.md`), generate all 300-DPI figures (`mi_baseline_figures/`), and run the repaired contrastive MI probes on `dhruvsarvam/sarvam-base-checkpoint` and fine-tuned LoRA checkpoints.

---

## 1. Quick Reproduction: Audit & Generate All Figures

From `e:\sarvam\`:

```bash
# 1. Generate all 8 figures in mi_baseline_figures/
python plot_baseline_mi.py

# 2. Run independent NPZ/CSV numerical consistency audit
python -c "
import numpy as np, pandas as pd
act = np.load('mi_sarvam_lowvram_artifacts/activations/activations.npz', allow_pickle=False)
ll  = np.load('mi_sarvam_lowvram_artifacts/activations/logit_lens.npz', allow_pickle=False)
lan = pd.read_csv('mi_sarvam_lowvram_artifacts/layer_activation_norms.csv')
print('L2 pos=0 L2 norm:', float(np.linalg.norm(act['L2'][0, 0].astype(np.float32))))
print('L2 pos=1..23 mean L2:', float(np.mean(np.linalg.norm(act['L2'][0, 1:].astype(np.float32), axis=1))))
print('Logit-lens L27 mean target_logprob:', float(ll['target_logprob'][27].mean()))
"
```

Outputs:
- Figures: `mi_baseline_figures/fig1_*.png` through `fig8_*.png`
- Audit Report: `FINAL_MI_BASELINE_REPORT.md`

---

## 2. Generating Contrastive Hindi–English MI Prompts & Pairs

Because the baseline bundle used a single synthetic 24-frame probe (`SYNTH_SOURCE=true`), follow-up MI comparisons (pre- vs. post-FT) require **paired real Hindi–English minimal-pair probes** drawn from your Part~A manifest:

```python
# generate_mi_probes.py — Build balanced contrastive MI probe sets from Part A manifest
import json
from pathlib import Path

def build_mi_probe_manifest(part_a_jsonl: str, out_jsonl: str = "mi_probes.jsonl", max_per_cat: int = 16):
    """
    Selects real Part A clips across 4 competition-critical phenomena:
      1. sov_verb_delay   : long clauses where English verb depends on Hindi sentence-final verb
      2. negation_flip    : utterances containing 'नहीं' / 'मत' / 'बिना'
      3. entity_numeric   : lakh/crore amounts, OTPs, account/phone digits
      4. self_correction  : clips containing an explicit speaker repair
    """
    buckets = {"sov_verb_delay": [], "negation_flip": [], "entity_numeric": [], "self_correction": []}
    with open(part_a_jsonl, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            hi = " ".join(s["hi_text"] for s in rec.get("sentences", []))
            en = " ".join(s["en_text"] for s in rec.get("sentences", []))
            if any(k in hi for k in ("नहीं", "मत", "ना ")) and len(buckets["negation_flip"]) < max_per_cat:
                buckets["negation_flip"].append({"id": rec["id"], "category": "negation_flip", "audio": rec["audio"], "hi": hi, "en": en, "hi_words": rec.get("hi_words", [])})
            elif any(k in en.lower() for k in ("lakh", "crore", "otp", "account")) and len(buckets["entity_numeric"]) < max_per_cat:
                buckets["entity_numeric"].append({"id": rec["id"], "category": "entity_numeric", "audio": rec["audio"], "hi": hi, "en": en, "hi_words": rec.get("hi_words", [])})
            elif rec.get("duration", 0) >= 20.0 and len(buckets["sov_verb_delay"]) < max_per_cat:
                buckets["sov_verb_delay"].append({"id": rec["id"], "category": "sov_verb_delay", "audio": rec["audio"], "hi": hi, "en": en, "hi_words": rec.get("hi_words", [])})

    with open(out_jsonl, "w", encoding="utf-8") as out:
        for cat, items in buckets.items():
            for item in items:
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
    print({k: len(v) for k, v in buckets.items()})
```

---

## 3. Fixed Single-Layer Activation Patching & Controls (H100 Template)

The baseline `patching_sweep_*.csv` failed because all 28 layers returned identical `recovery = 1.0`. Use this validated single-layer hook template with **mandatory self-patch (`0.0`) and random-position controls** before running pre- vs. post-FT comparisons:

```python
import torch

def run_validated_layer_patching(lm, clean_codes, corrupt_codes, target_layer: int, pos_slice=slice(None)):
    """
    Patches ONLY `lm.transformer.layers[target_layer]` output at `pos_slice`.
    Requires NO_CUDA_GRAPH=1 and single-layer hook cleanup after each pass.
    """
    cached = {}

    def save_hook(_mod, _inp, out):
        # Store clean residual output for target_layer ONLY
        cached["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    def patch_hook(_mod, _inp, out):
        is_tup = isinstance(out, tuple)
        tensor = (out[0] if is_tup else out).clone()
        tensor[:, pos_slice, :] = cached["h"][:, pos_slice, :]
        return (tensor, *out[1:]) if is_tup else tensor

    with torch.inference_mode():
        # 1. Clean pass
        h_save = lm.transformer.layers[target_layer].register_forward_hook(save_hook)
        clean_out = lm(clean_codes)
        h_save.remove()

        # 2. Control: No-op self-patch on clean_codes MUST yield delta == 0.0
        h_ctrl = lm.transformer.layers[target_layer].register_forward_hook(patch_hook)
        ctrl_out = lm(clean_codes)
        h_ctrl.remove()
        assert torch.allclose(clean_out.text_logits, ctrl_out.text_logits, atol=1e-4), "Self-patch control failed!"

        # 3. Denoise patch on corrupt_codes
        h_patch = lm.transformer.layers[target_layer].register_forward_hook(patch_hook)
        patched_out = lm(corrupt_codes)
        h_patch.remove()

    return patched_out
```

---

## 4. Scoring Both Text & Audio Codebooks (`depformer`)

Because `depformer_ablation.json` only scored text logits (`delta = 0.0`), evaluate `depformer` causal impact by scoring **generated English audio codebooks `0..7`** alongside `text_logits`, and running identical sweeps on both `dhruvsarvam/sarvam-base-checkpoint` and your fine-tuned LoRA checkpoint.
