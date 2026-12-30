# Hindi CTC Aligner — Code Changes & Metrics Comparison

This document records **what changed in code** from the initial aligner prototype to
the revised pushed stack, and **compares the metrics** between the two. It is a
companion to `summary.md`.

- Repository: `https://github.com/criticic/sarvam_hp`, branch `feature/hindi-aligner`
- Initial baseline: original prototype `aligner_investigation/align_core.py`
  (blank=1 pad assumption, separator counting, ratio frame scaling, edge separator
  consumption, no OOV handling, no final-word acoustic refinement)
- Revised: pushed `src/aligner/` stack (`vakyansh.py`, `blank_calibrator.py`,
  `normalization.py`, `viterbi.py`), default `boundary_mode="final_vad"`
- Model: `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` @ `e2568c3f...`
- Release status: **CONDITIONAL / NOT READY FOR FULL PRODUCTION RELEASE**

> **Read this first.** The MAE/F1 in section 2 are a **7-clip synthetic TTS
> pilot**. Section 2F adds a **5 h real-speech cross-model study** using
> independent Whisper large-v3 timestamps as a pseudo-reference. Neither is human
> accuracy — no human word-boundary gold exists. The final 10 h run is
> operational only. See `XMODEL_EVALUATION.md` for the full study.

---

## 1. Code changes (initial → revised)

| # | Area | Initial (`align_core.py`) | Revised (`src/aligner/`) | Why it matters |
|---|---|---|---|---|
| 1 | CTC blank ID | `blank` passed in; original runs used `blank=1` (pad-token assumption) | Calibrated model blank via `blank_calibrator.py`; `blank_id=0` for this checkpoint, explicit override supported | A wrong blank merges/splits frames and corrupts every word span |
| 2 | Word mapping | `words_legacy` counts `\|` separators; `words_targetmap` relies on fragile slice offsets | Target-index mapping bound to normalized word spans (`vakyansh.py`) | No drift when separators or OOV words are absent |
| 3 | Edge handling | `edge=True` prepends/appends `\|`, consuming audio at clip edges | Default `edge_mode="none"`; other modes retained | Stops silent audio consumption at leading/trailing edges |
| 4 | Frame → time | `ratio` scaling of frame indices | `frame_map_mode="stride"` (0.02 s/frame) | Exact, reproducible time mapping |
| 5 | Final-word end | Last character span, or `endsep` boundary | `final_vad`: ENDSEP internal boundaries **+ bounded RMS acoustic tail refinement for the final word only** (`_refine_final_end_acoustic`) | Fixes the large final-word offset error |
| 6 | OOV policy | All text sent to CTC; `<unk>` risk and fabricated timestamps | `normalization.py` flags OOV words/chars, preserves original indices, never feeds `<unk>`, no uniform timestamps; **OOV-adjacency leakage guard** (both sides + trailing OOV) | Prevents boundary expansion across omitted words |
| 7 | Boundary modes | `char`, `sep`, `mid`, `endsep`, `endmid` | Adds `final_vad`, `final_posterior`; default `final_vad`; `endsep` kept for human-gold ablation | Enables controlled ablation |
| 8 | F1 tolerance | Strict float compare | `TOLERANCE_EPSILON_MS = 1e-6` in `src/evaluation/metrics.py` | Exact frame boundaries (e.g. 20.000000000000018 ms) count as matches |
| 9 | Bootstrap CI | None | Returns `None` when < 2 independent speaker/session groups | Avoids fake confidence intervals |
| 10 | Memory reporting | `tracemalloc` only; `peak_vram_mb` often 0 | Real `peak_process_rss_mb` on Windows/POSIX, plus VRAM where available | Honest resource reporting |
| 11 | Viterbi fallback | `torchaudio.functional.forced_align` only | Pure-PyTorch Viterbi fallback with path/score parity | Robustness when torchaudio API changes/fails |
| 12 | Tests | Ad-hoc scripts | 20 regression tests + 30 validation-infra tests | Protects the fixes above |

**Production runner** (`tools/align_ai4bharat_h100.py`) was also patched: bounded
RMS final-word tail extension mirroring `final_vad`, strict documented OOV
rejection, and an import-path fallback. It was **not** executed in this
validation (the H100 run used the validation harness, not the production runner).

---

## 2. Metrics comparison

### 2A. Synthetic pilot, ORIGINAL vs revised default (7 TTS clips / 71 words)

This is the headline before/after comparison.

| Metric | Original | Revised (FINAL_VAD) | Change |
|---|---:|---:|---:|
| First-word onset MAE | 303.4 ms | **25.7 ms** | −277.7 ms |
| Final-word offset MAE | 197.0 ms | **8.9 ms** | −188.1 ms |
| Start MAE (all words) | 160.8 ms | **39.1 ms** | −121.7 ms |
| End MAE (all words) | 170.9 ms | **35.3 ms** | −135.6 ms |
| End P90 | — | 67 ms | — |
| F1@20 ms | — | 0.458 | — |
| F1@50 ms | 0.451 | 0.817 | +0.366 |
| F1@100 ms | 0.592 | 0.951 | +0.359 |
| F1@200 ms | 0.754 | 0.944 | +0.190 |

### 2B. Ablation by variant (First / Final / End MAE ms, F1@200)

| Variant | First | Final | End | F1@200 |
|---|---:|---:|---:|---:|
| ORIGINAL (blank=1, both edges, char, ratio) | 303.4 | 197.0 | 170.9 | 0.754 |
| BLANK_FIX | 25.7 | 205.0 | 111.6 | 0.915 |
| ENDSEP | 25.7 | 205.0 | 54.6 | 0.944 |
| TRAILING_ANCHOR | 25.7 | 119.3 | 46.1 | 0.958 |
| FINAL_POSTERIOR | 25.7 | 202.1 | 54.3 | 0.944 |
| **FINAL_VAD (default)** | **25.7** | **8.9** | **35.3** | **0.972** |

Key takeaway: blank calibration alone fixes the **first-word onset** (303.4 → 25.7 ms);
the **final-word** fix requires the `final_vad` acoustic-tail refinement
(205.0 → 8.9 ms). No single intermediate step achieves both.

### 2C. Before → after (BLANK_FIX baseline → final_vad), from `remediation_status.md`

| Metric | Before | After |
|---|---:|---:|
| First-word onset MAE | 25.7 ms | 25.7 ms |
| Final-word offset MAE | 205.0 ms | **8.9 ms** |
| End MAE / P90 | 54.6 / 145 ms | **35.3 / 67 ms** |
| F1@20 ms | 0.380 | **0.458** |
| F1@50 / 100 / 200 ms | 0.775 / 0.915 / 0.937 | 0.817 / 0.951 / **0.944** |

### 2D. ⚠ Known inconsistency in the saved pilot numbers

The published README/remediation F1 numbers do **not** fully match the saved
`validation/metrics.json`. Reconcile before quoting any historical accuracy:

| Tolerance | README / remediation | Saved `validation/metrics.json` |
|---|---:|---:|
| F1@20 ms | 0.458 (65/142) | **0.507 (72/142)** |
| F1@50 ms | 0.817 | 0.817 (116/142) |
| F1@100 ms | 0.951 | 0.951 (135/142) |
| F1@200 ms | 0.944 | **0.972 (138/142)** |

`validation/validation_report.md` explicitly lists reconciling this mismatch as an
open recommendation. Until resolved, treat the pilot F1 as **approximate**.

### 2E. Final 10 h real-speech run — operational metrics only

From the audited H100 run (`v10h_20261127_234500`). **No boundary accuracy** is
reported because there is no human gold.

| Field | Value |
|---|---:|
| Clips processed | 2,589 / 2,589 (`ok`) |
| Failures / partial | 0 / 0 |
| Audio | 10.000496 h |
| Words aligned | 87,260 / 87,260 (100% coverage) |
| OOV words | 0 |
| Invalid / zero / out-of-range / overlap timestamps | 0 / 0 / 0 / 0 |
| Wall time | 6,408.741 s (1.7802 h) |
| Throughput | 5.6176× realtime |
| P50 / P90 clip time | 1.908 / 3.647 s |
| Peak RSS / VRAM | 1,905.6 MiB / 1,522.9 MiB |
| Boundary accuracy | `not_computed` |

Per-source breakdown (all 0% failure, 100% coverage) is in
`validation_10h/source_metrics.csv`; per-speaker in `speaker_metrics.csv`.

### 2F. 5 h real-speech cross-model study (independent Whisper large-v3)

This is the substantial-data check the 7-clip pilot could not provide. It uses a
deterministic **1,294-clip / 5.000059 h** slice of the shuffled sample. Whisper
word timestamps are an independent **pseudo-reference**, not human gold. Both
variants align the same transcript, so they match the **same 32,110 words**.

| Metric (1,250 clips) | ORIGINAL | REVISED (final_vad) |
|---|---:|---:|
| Start MAE | **173.7 ms** | 184.1 ms |
| End MAE | **56.4 ms** | 65.3 ms |
| End median AE | **37.4 ms** | 60.0 ms |
| F1@50 | **0.0512** | 0.0364 |
| F1@100 | **0.2643** | 0.2452 |
| F1@200 | **0.6165** | 0.5975 |
| Final-word end MAE | **76.2 ms** | 99.1 ms |
| First start pinned in leading silence (251 clips) | 3 | **0** |

Signed bias is ~0 ms, so the MAE is per-word variance, not a constant offset.

**Honest interpretation**
- The REVISED stack **is better** on operational/structural grounds: 100% coverage,
  0 OOV, 0 failures, 5.6× realtime, and it removes pinned first-word starts in
  leading silence.
- Against an independent ASR it is **not better** on boundary precision: ~10 ms
  worse on start, ~9 ms worse on end, ~0.02 lower F1@200. The 7-clip pilot's
  final-word gain (205 → 8.9 ms) does **not** reproduce (final word 76 → 99 ms).
- A reference-independent silence check shows the aligner does **not** put edges
  in silence (0.6% first / 1.9% final), so this is genuine model disagreement,
  not an obvious bug.

**Four-way ablation (same 32,309 matched words):**

| Variant | Config | Start MAE | End MAE | F1@50 | F1@100 | F1@200 |
|---|---|---:|---:|---:|---:|---:|
| ORIGINAL | blank=1, both, char, ratio | **174.4** | 56.6 | 0.0662 | 0.3421 | **0.7979** |
| **BLANK_FIX** | **blank=0, none, char, stride** | 184.8 | **44.4** | **0.0669** | **0.3619** | 0.7768 |
| CHAR_VAD | blank=0, none, char_vad, stride | 184.8 | 45.8 | 0.0660 | 0.3570 | 0.7754 |
| FINAL_VAD | blank=0, none, final_vad, stride | 184.8 | 65.5 | 0.0470 | 0.3173 | 0.7734 |

**Change made:** default `boundary_mode` is now **`char`** (was `final_vad`),
keeping calibrated `blank=0`, `edge_mode="none"`, `frame_map_mode="stride"`.
`final_vad`/`char_vad` remain for ablation. The final-word RMS loop was
vectorized. This is a cross-model decision; human gold is still required.

---

## 3. Validation-infrastructure changes (this session)

| File | Change |
|---|---|
| `scripts/validation_10h/*.py` | New inventory, seeded sampler, resumable GPU runner, finalize, verify, live summary |
| `finalize_validation.py` | Creates a genuinely **empty** `failure_cases.jsonl` when there are 0 failures (no fabricated record) |
| `verify_artifacts.py` | Accepts an empty `failure_cases.jsonl` only when non-ok clips = 0; otherwise still an error |
| `live_progress_summary.py` | Detects completion and emits `status: complete_final` |
| `.gitignore` | Excludes 136 MB manifest cache and smoke inputs from commits |

---

## 4. Honest caveats

1. **No human word-boundary gold** exists for the sample or dataset. All MAE/F1
   above are synthetic-TTS pilot numbers, not real-speaker accuracy.
2. Dataset `hi_words` are machine-generated and were **never** used as input or
   reference.
3. The final 10 h run proves the pipeline works end-to-end on real Hindi speech
   (coverage, zero failures, throughput) — **not** boundary accuracy.
4. Release status stays **CONDITIONAL / NOT READY** until human-gold boundaries
   are annotated and evaluated.
