# Hindi CTC Aligner — Validation README

Release status: **CONDITIONAL / NOT READY FOR FULL PRODUCTION RELEASE**.

This file tracks the optimized Hindi CTC forced-alignment work on
`feature/hindi-aligner`. The repository root `README.md` is intentionally left
unchanged.

## Scope

- Model: `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200`
- Pushed aligner: `src/aligner/vakyansh.py` (`VakyanshAligner`)
- Validation harness: `scripts/validation_10h/`
- Infra tests: `tests/test_validation_10h_infra.py`
- Local test suite: `30 passed`

The validation harness subclasses `VakyanshAligner` only to record emission
frames. Alignment logic, blank calibration, boundary policy, transcripts,
audio, timestamps, and original dataset records are unchanged.

## 10 h real-speech validation (FINAL, audit passed)

A reproducible whole-clip validation is running on the InterIIT H100.

| Item | Value |
|---|---:|
| Dataset | `team2-2-59/sarvam-midterm-dataset` @ `d2d8f9ed6157fc824a93c227bed1e1160d3a2896` |
| Original manifest | 40,732 clips / 199.4096 h (WAV-header duration) |
| Eligible real speech | 29,497 clips / 112.8729 h |
| Synthetic excluded before sampling | 11,230 clips / 86.4978 h (no synthetic substitution) |
| Seed | `20261127` |
| Sample | 2,589 whole clips / 10.000496 h (overrun 1.784599 s), reproducible |
| Device | H100 CUDA, torch `2.8.0+cu128`, transformers `5.15.1` |
| Completed | 2,589 / 2,589 clips, 0 failures, 87,260 words aligned, audit passed |
| Wall time | 6,408.741 s (1.7802 h), 5.6176× realtime |
| Full report | `summary.md` |

## Historical synthetic pilot data (context only)

From 7 synthetic Hindi TTS clips / 71 words. This is **not** real-speaker
evidence and must not be quoted as production accuracy.

| Metric | Original | Corrected default |
|---|---:|---:|
| First-word onset MAE | 303.4 ms | 25.7 ms |
| Final-word offset MAE | 197.0 ms | 8.9 ms |
| Start MAE | 160.8 ms | 39.1 ms |
| End MAE / P90 | 170.9 / — ms | 35.3 / 67 ms |
| F1@20 ms | — | 0.458 |
| F1@50 / 100 / 200 ms | 0.451 / 0.592 / 0.754 | 0.817 / 0.951 / 0.944 |

Default is now `CHAR` (`blank=0`, `char` boundary handling) after the 5 h
cross-model ablation; `final_vad` / `char_vad` remain for comparison. The
real-speech 10 h run below does **not** reuse these numbers as references.

## No boundary-accuracy claims

No independent human word-boundary timestamps exist for this sample. Dataset
`hi_words` are machine-generated and are never used as aligner input or
reference. Therefore **no start/end MAE, F1, onset/offset accuracy, or
“accurate percentage” is claimed**. `boundary_errors.csv` is intentionally
header-only, and `metrics.json` records
`boundary_accuracy.status = "not_computed"`.

Historical synthetic-TTS pilot numbers in the root README are not evidence of
real-speaker boundary accuracy and must not be quoted as production accuracy.

## Expected artifacts under `validation_10h/`

- `dataset_inventory.csv`, `inventory_report.md`, `inventory_metadata.json`
- `sample_manifest.csv`, `sample_manifest.jsonl`, `sample_summary.json`
- `per_clip_results.jsonl`, `per_word_results.csv`, `failure_cases.jsonl`
- `metrics.json`, `source_metrics.csv`, `speaker_metrics.csv`
- `boundary_errors.csv` (header only), `worst_examples.csv`
- `run_metadata.json`, `validation_report.md`, `manual_review_queue.csv`

## Reproduction

```powershell
python -u scripts\validation_10h\select_sample.py `
  --out-dir validation_10h --run-id v10h_20261127_234500

python -u scripts\validation_10h\run_validation.py `
  --out-dir validation_10h --run-id v10h_20261127_234500 `
  --sample-manifest validation_10h\sample_manifest.csv `
  --inventory validation_10h\dataset_inventory.csv `
  --device cuda --threads 8

python -u scripts\validation_10h\finalize_validation.py `
  --out-dir validation_10h --run-id v10h_20261127_234500 `
  --sample-manifest validation_10h\sample_manifest.csv
```

`HF_TOKEN` / `HF_TOKEN_DATA` must be supplied only as transient environment
variables. Never write a token to a file or commit it.

## Remaining blockers

1. Human-gold word boundaries for 30–60 min of representative real Hindi speech,
   with two independent annotators and adjudication.
2. Human-gold boundaries before any accuracy claim; the 10 h run itself is complete and audited.
3. Audited run of `tools/align_ai4bharat_h100.py`; the validation harness on H100
   is not a substitute for production runner verification.
