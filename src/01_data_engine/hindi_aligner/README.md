# Hindi CTC Word Alignment (optimized)

Release status: **CONDITIONAL / NOT READY FOR FULL PRODUCTION RELEASE**.

This branch contains the optimized CTC forced-alignment stack for
`Harveenchadha/vakyansh-wav2vec2-hindi-him-4200`, its evaluation harness,
regression tests, and the production batch runner.

## What is fixed

- **CTC blank calibration**: model-specific blank ID (`blank_id=0` for the
  Vakyansh checkpoint), never the pad token by assumption.
- **Pure-PyTorch Viterbi fallback**: path/score parity with
  `torchaudio.functional.forced_align` on adversarial counterexamples.
- **Target-index word mapping**: no fragile separator counting.
- **OOV policy**: original transcripts and indices are preserved; English,
  digits, and rare Devanagari characters are flagged `oov` instead of being
  fed to CTC as `<unk>` or receiving fabricated uniform timestamps.
- **IEEE-754 tolerance fix**: exact frame boundaries (e.g. 20.000000000000018 ms)
  count as matches at F1@20 ms.
- **Single-speaker bootstrap CI**: returns `None` when fewer than two
  independent speaker/session groups exist.
- **Real process RSS reporting**: `peak_process_rss_mb` on Windows and POSIX,
  alongside `tracemalloc_delta_mb`.
- **Boundary mode**: default `boundary_mode="char"` (character-emission
  boundaries). A 5 h real-speech cross-model ablation selected `char` for the
  best end-boundary MAE and strict-tolerance F1 while keeping calibrated
  `blank=0`, no edge consumption, and stride mapping. `final_vad` / `char_vad`
  add bounded final-word acoustic refinement and remain available for ablation.
  The old 7-clip synthetic pilot's final-word gain (8.9 ms) did **not** reproduce
  against an independent ASR and is context only.
- **OOV boundary leakage guard**: a supported word adjacent to an omitted OOV
  word cannot expand across that word's acoustic region, including the final
  word's acoustic tail.

## Layout

| Path | Contents |
|---|---|
| `src/aligner/` | blank calibration, normalization, Viterbi CTC, Vakyansh aligner |
| `src/evaluation/` | boundary metrics and resumable benchmark runner |
| `src/preprocessing.py`, `src/schema.py` | audio loading and data contracts |
| `tests/test_aligner.py` | 20 regression tests (16 functions, 5 parametrized) |
| `scripts/run_ablation_and_validation.py` | 7-clip controlled ablation + validation artifacts |
| `scripts/build_track_a_annotation_package.py` | speaker-disjoint human-gold template builder |
| `scripts/run_track_a_ablation.py` | dev ablation / locked-test evaluation (requires filled template) |
| `scripts/run_real_audio_stress.py` | operational stress test on real volunteer audio |
| `tools/align_ai4bharat_h100.py` | patched production batch runner (H100/Colab) |
| `benchmarks/track_a_human_gold/` | Praat TextGrid template and annotation guidelines |
| `validation/` | pilot metrics and human-annotation package (no audio included) |
| `HINDI_ALIGNER_README.md` | dedicated Hindi-aligner validation notes |
| `scripts/validation_10h/` | inventory, seeded sampler, resumable GPU validation, finalize/verify |
| `validation_10h/` | live and final validation artifacts (no audio committed) |

## Quickstart

```powershell
python -m pip install -r requirements.txt
python -m pytest tests/test_aligner.py -v
python -m scripts.run_ablation_and_validation
```

The real-checkpoint tests load `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200`
from the HF cache (or download it). Tests that require the original local
7-clip ground-truth directory (`C:\Users\Deepa\AppData\Local\Temp\opencode\aligner_investigation\gt`)
are skipped when that directory is absent; all deterministic unit tests still run.

## Validation summary (7 synthetic Hindi TTS clips, 71 words)

| Metric | Original | Corrected default |
|---|---:|---:|
| First-word onset MAE | 303.4 ms | 25.7 ms |
| Final-word offset MAE | 197.0 ms | **8.9 ms** |
| Start MAE | 160.8 ms | 39.1 ms |
| End MAE / P90 | 170.9 / — ms | 35.3 / 67 ms |
| F1@20 ms | — | 0.458 |
| F1@50 / 100 / 200 ms | 0.451 / 0.592 / 0.754 | 0.817 / 0.951 / 0.944 |

Ablation variants (First MAE / Final MAE / End MAE / F1@200):

| Variant | First | Final | End | F1@200 |
|---|---:|---:|---:|---:|
| ORIGINAL (blank=1, both, char, ratio) | 303.4 | 197.0 | 170.9 | 0.754 |
| BLANK_FIX | 25.7 | 205.0 | 111.6 | 0.915 |
| ENDSEP | 25.7 | 205.0 | 54.6 | 0.944 |
| TRAILING_ANCHOR | 25.7 | 119.3 | 46.1 | 0.958 |
| FINAL_POSTERIOR | 25.7 | 202.1 | 54.3 | 0.944 |
| **FINAL_VAD (default)** | 25.7 | **8.9** | **35.3** | **0.972** |

These synthetic-TTS pilot numbers are historical context only. They are **not**
evidence of real-speaker boundary accuracy and must not be quoted as production
accuracy.

## 10 h real-speech validation (FINAL, audit passed)

A reproducible whole-clip validation was completed on the InterIIT H100 through
the pushed `VakyanshAligner`. The following values were computed directly from
the copied remote artifacts and verified by `verify_artifacts.py`. See
`summary.md` for the full report.

| Item | Value |
|---|---:|
| Dataset | `team2-2-59/sarvam-midterm-dataset` @ `d2d8f9ed6157fc824a93c227bed1e1160d3a2896` |
| Model | `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` @ `e2568c3f7868d8aa3aaabcf28fa100d10d54c170` |
| Original manifest | 40,732 clips / 199.4096 h (WAV-header duration) |
| Eligible real speech | 29,497 clips / 112.8729 h |
| Synthetic excluded before sampling | 11,230 clips / 86.4978 h (no synthetic substitution) |
| Seed | `20261127` |
| Target sample | 2,589 whole clips / 10.000496 h (overrun 1.784599 s), reproducible |
| Completed | 2,589 / 2,589 clips / 10.000496 h, status `ok`: 2,589, failed: 0 |
| Aligned words | 87,260 / 87,260 (full coverage), OOV words 0 |
| Wall time | 6,408.741 s (1.7802 h), 5.6176× realtime |
| Device | H100 CUDA, torch `2.8.0+cu128`, transformers `5.15.1` |
| Config hash | `db16ecf0211972880dfaaaedc4c7611b3fd937785c958e51f74a6ccfb64f4b6a` |
| Blank ID | `0` (calibrated, not assumed) |
| Final audit | passed, 17/17 artifacts, 0 problems |

Machine-readable evidence: `validation_10h/live_progress_summary.json` and
`validation_10h/live_progress_summary.csv`. Full per-clip and per-word files are
`validation_10h/per_clip_results.jsonl` and
`validation_10h/per_word_results.csv` locally and on the GPU node.

No independent human word-boundary timestamps exist for this sample. Dataset
`hi_words` are machine-generated and are never used as aligner input or
reference. Therefore **no start/end MAE, F1, onset/offset accuracy, or “accurate
percentage” is claimed**. `boundary_errors.csv` is header-only, and
`metrics.json` records `boundary_accuracy.status = "not_computed"`. Release
status stays **CONDITIONAL / NOT READY FOR FULL PRODUCTION RELEASE** until
human-gold boundaries are measured.

HF tokens are passed only as transient environment variables and are never
stored in the repo.

## Remaining release blockers

1. **Track A**: no human-annotated word boundaries yet. The template in
   `validation/track_a/` covers 84 real clips / 84 speakers / 45.26 min with a
   locked, speaker-disjoint 30.44 min dev and 14.82 min test split. All gold
   columns are intentionally empty. Fill them, then run
   `python -m scripts.run_track_a_ablation`.
2. **Track B**: the seeded 10 h real-speech validation is complete (2,589/2,589
   clips, audit passed) with no boundary-accuracy claim until human gold exists.
3. **Production runner**: run `tools/align_ai4bharat_h100.py` on the target
   H100/HF environment with valid read/write tokens and audit its QA artifacts.
   The validation harness on H100 is not a substitute for runner verification.

No audio files, model checkpoints, HF tokens, or local absolute-path data are
included in this repository. See `validation/remediation_status.md` for details.
