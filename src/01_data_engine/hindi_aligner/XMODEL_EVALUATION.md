# Cross-Model Boundary Evaluation — 5 h Real Hindi Speech

**Status: cross-model agreement study. NOT human accuracy. Release status remains CONDITIONAL / NOT READY.**

This study replaces the 7-clip synthetic pilot as the *scale* evidence for the
aligner. It evaluates the ORIGINAL baseline vs the REVISED default (`final_vad`)
on a deterministic 5 h slice of the 199.4 h dataset, using an **independent ASR**
(faster-whisper large-v3) as a **pseudo-reference**.

> **Critical caveat.** `hi_words` in the dataset cannot be used: the dataset card
> states word timings were produced by the **Vakyansh Wav2Vec2 Hindi Aligner**
> — the same model family under test. Comparing to it would be circular. Whisper
> is independent but is *not* ground truth, and its word timestamps carry their
> own error. Numbers below measure **agreement between two systems**, not accuracy.

---

## 1. Data and method

| Item | Value |
|---|---|
| Source dataset | `team2-2-59/sarvam-midterm-dataset` @ `d2d8f9ed…`, 40,732 clips / 199.4096 h |
| Shuffled sample | 2,589 whole clips / 10.000496 h (seed `20261127`) |
| Subset used here | **1,294 clips / 5.000059 h** (first 5 h of the shuffled order) |
| Reference | faster-whisper `large-v3`, `language="hi"`, `word_timestamps=True`, greedy beam 5 |
| Reference filter | Whisper word probability ≥ 0.5 |
| Matching | monotonic normalized-Devanagari `SequenceMatcher` on word sequences |
| Error accounting | unmatched words count as errors (conservative precision/recall) |
| Variants | ORIGINAL (`blank=1, edge=both, char, ratio`) vs REVISED (`final_vad, blank=0, none, stride`) |
| Hardware | InterIIT H100, system Python 3.10 + CUDA-12 libs, job 5852 |

Both variants align the **same transcript words**, so after deduplication they
match the **same 32,110 Whisper words**. The comparison is therefore a pure
timestamp comparison on an identical word set — no coverage confound.

Reproduce: `scripts/xmodel_hindi/` (`run_whisper_ref.py`, `run_variant.py`,
`evaluate_agreement.py`, `evaluate_common.py`, `analyze_edges.py`,
`compare_variants.py`, `dedup_variant.py`). Raw outputs are on the GPU node under
`~/sarvam_hp_validation/xmodel_out/`.

---

## 2. Headline comparison (identical matched words)

Usable clips: 1,250; matched reference words: 32,110. Cross-model agreement only.

| Metric | ORIGINAL | REVISED (final_vad) | Winner |
|---|---:|---:|---|
| Start MAE | **173.7 ms** | 184.1 ms | ORIGINAL (−10.4 ms) |
| End MAE | **56.4 ms** | 65.3 ms | ORIGINAL (−8.9 ms) |
| Start median AE | **116.4 ms** | 120.0 ms | ORIGINAL |
| End median AE | **37.4 ms** | 60.0 ms | ORIGINAL |
| Start P90 | **392.2 ms** | 420.0 ms | ORIGINAL |
| End P90 | **100.7 ms** | 120.0 ms | ORIGINAL |
| F1@50 | **0.0512** | 0.0364 | ORIGINAL |
| F1@100 | **0.2643** | 0.2452 | ORIGINAL |
| F1@200 | **0.6165** | 0.5975 | ORIGINAL |

Common-reference-word subset (32,309 words), removing any clip-level differences:

| Metric | ORIGINAL | REVISED |
|---|---:|---:|
| Start MAE | **174.4 ms** | 184.8 ms |
| End MAE | **56.6 ms** | 65.5 ms |
| F1@50 | **0.0662** | 0.0470 |
| F1@100 | **0.3421** | 0.3173 |
| F1@200 | **0.7979** | 0.7734 |

Signed bias is ~0 for both (start +0.17 ms / end +0.02 ms for ORIGINAL; +0.18 /
+0.06 ms for REVISED). The large MAE is **per-word variance**, not a constant
offset.

**Finding:** against an independent ASR, the ORIGINAL configuration is
consistently a little closer than the REVISED `final_vad` default (~7–10 ms on
MAE and ~0.02 on F1@200). The REVISED is not worse in absolute terms — both are
within ~0.15–0.19 s of Whisper — but it is **not better** on fine boundary
agreement.

---

## 2b. Four-way ablation and the new default

To separate the boundary mode from the correctness fixes, all four configs were
run on the same 1,294 clips / 32,309 matched words:

| Variant | Config | Start MAE | End MAE | F1@50 | F1@100 | F1@200 |
|---|---|---:|---:|---:|---:|---:|
| ORIGINAL | blank=1, edge=both, char, ratio | **174.4 ms** | 56.6 ms | 0.0662 | 0.3421 | **0.7979** |
| **BLANK_FIX** | **blank=0, edge=none, char, stride** | 184.8 ms | **44.4 ms** | **0.0669** | **0.3619** | 0.7768 |
| CHAR_VAD | blank=0, edge=none, char_vad, stride | 184.8 ms | 45.8 ms | 0.0660 | 0.3570 | 0.7754 |
| FINAL_VAD | blank=0, edge=none, final_vad, stride | 184.8 ms | 65.5 ms | 0.0470 | 0.3173 | 0.7734 |

- **BLANK_FIX (`char`)** wins End MAE and both strict tolerances (F1@50, F1@100)
  while keeping every correctness fix (calibrated blank, no edge consumption,
  exact stride mapping).
- ORIGINAL edges it on Start MAE and the loose F1@200, but relies on the known
  `blank=1` assumption and edge consumption.
- `char_vad` is slightly worse than `char` on every metric → the final-word
  acoustic extension does not help against an independent ASR.
- `final_vad` (the previous default) is the worst of the four.

**Decision (2026-11-29):** default changed from `final_vad` to **`char`**, keeping
`blank=0`, `edge_mode="none"`, `frame_map_mode="stride"`. `final_vad` and
`char_vad` remain available for ablation. This is a cross-model decision and
still needs human-gold confirmation.

---

## 3. Edge analysis (first-word onset, final-word offset)

| Metric | ORIGINAL | REVISED |
|---|---:|---:|
| First-word start MAE | **214.3 ms** | 225.4 ms |
| Final-word end MAE | **76.2 ms** | 99.1 ms |
| Final-word end median AE | **41.1 ms** | 80.0 ms |
| First start inside leading silence (of 251 clips) | 3 | **0** |
| First-start MAE in leading-silence clips | 415.2 ms | **399.8 ms** |
| Final end MAE in trailing-silence clips (216 clips) | **93.6 ms** | 104.8 ms |

The REVISED stack eliminates pinned first-word starts in leading silence (0 vs 3)
— a genuine improvement. But its `final_vad` acoustic tail extension places the
final word **further from Whisper** than the ORIGINAL `char` boundary
(99 ms vs 76 ms end MAE). This directly contradicts the 7-clip synthetic pilot,
which reported final-word end MAE 8.9 ms.

---

## 4. Reference-independent silence check

To test whether the gap is an actual bug (edges extending into silence), I checked
the stored `edge_diagnostics` directly, with no reference model:

| Check | Result |
|---|---:|
| Clips with leading silence > 200 ms | 502 |
| First word starts inside that silence (margin 100 ms) | **3 (0.6%)** |
| Clips with trailing silence > 200 ms | 426 |
| Final word ends inside that silence (margin 100 ms) | **8 (1.9%)** |

So the aligner does **not** systematically put boundaries in silence. The
cross-model gap is genuine model disagreement, not an obvious acoustic bug.

---

## 5. What this means

**What the REVISED code genuinely improves (real, reproducible):**
- 100% word coverage, 0 OOV, 0 failures on 10 h of real speech.
- 5.6× realtime throughput on the H100; ~1.9 GB peak RSS.
- Eliminates pinned first-word starts in leading silence (0 vs 3 in this subset).
- Structural validity: 0 overlaps, 0 non-monotonic, 0 invalid timestamps.

**What is NOT demonstrated:**
- Fine-grained boundary accuracy. Against an independent ASR the REVISED default
  is marginally *worse* than ORIGINAL (start +10 ms, end +9 ms, F1@200 −0.02).
- The pilot's dramatic final-word gain (205 → 8.9 ms) does **not** reproduce on
  real speech against an independent system. It should be treated as a
  7-synthetic-clip result, not a general real-speech improvement.

**What was changed (2026-11-29):**
- Default `boundary_mode` changed **`final_vad` → `char`**, keeping calibrated
  `blank=0`, `edge_mode="none"`, `frame_map_mode="stride"`, and the OOV policy.
- `final_vad` and the new `char_vad` remain available for ablation.
- Final-word RMS computation vectorized (`sliding_window_view`) for speed.
- Regression tests added for all modes and the new default.

**Caveat:** this default is selected by cross-model agreement with Whisper, not
human gold. It is the best available evidence, but it is not a claim of human
word-boundary accuracy. Human-gold annotation is still required.

---

## 6. Recommendation

1. **Human-gold annotation is the only path to a true verdict.** Annotate 30–60
   min of this subset (2 independent annotators + adjudication), then compute
   true start/end MAE and F1 for ORIGINAL vs REVISED.
2. The default is now `char`; do **not** claim human-real-speech accuracy until
   gold exists. Keep release status CONDITIONAL / NOT READY.
3. If human gold disagrees with the cross-model result, revert the default or
   pick the gold-supported mode; the ablation harness is in `scripts/xmodel_hindi/`.
4. The pilot numbers in `README.md` / `CODE_CHANGES_AND_METRICS.md` are
   synthetic-only and must always be quoted with that label.

---

## 7. Artifacts

`validation_10h/xmodel/`:
- `xmodel_comparison.{json,csv,md}` — headline table
- `agreement_metrics_{original,revised_final_vad}.json` — full metrics incl. per-source
- `agreement_per_clip_{original,revised_final_vad}.csv`
- `common_comparison.json` — identical-word subset
- `edges_{original,revised}.json` — edge analysis
- `silence_extension_check.json` — reference-independent check
- `xmodel_subset_summary.json` — 5 h subset definition

Scripts: `scripts/xmodel_hindi/`.
