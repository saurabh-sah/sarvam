# Hindi CTC Aligner — Validation Summary (FINAL)

**Release status: CONDITIONAL / NOT READY FOR FULL PRODUCTION RELEASE**

- Run ID: `v10h_20261127_234500`
- Random seed: `20261127`
- Run completed: 2026-11-27T20:54:46Z (`RUN_END` 20:54:47Z)
- Finalized and audited: 2026-11-27T21:12:20Z — **audit passed**
- Summary written: 2026-11-28
- Repository: `https://github.com/criticic/sarvam_hp`
- Branch holding all work: `feature/hindi-aligner` (HEAD at this commit)
- `main` branch: intentionally PDF-only (`2026_HighPrep_Sarvam.pdf`)
- This file is the canonical summary. Root `README.md` issues on GitHub are superseded by this file.

---

## FACTS

**Code provenance**
- Aligner under test: pushed `VakyanshAligner` (`src/aligner/vakyansh.py`) from commit `03f6ee7`.
- Validation uses `InstrumentedVakyanshAligner`, which subclasses the pushed aligner only to record emission frames. Alignment logic, blank calibration, boundary mode, transcripts, audio, timestamps, and original dataset records are unchanged.
- The production batch runner `tools/align_ai4bharat_h100.py` is **not** used for this validation.
- Frozen config: `boundary_mode=final_vad`, `edge_mode=none`, `frame_map_mode=stride`, `backend=auto`, calibrated `blank_id=0`.
- Config hash: `db16ecf0211972880dfaaaedc4c7611b3fd937785c958e51f74a6ccfb64f4b6a`.

**Dataset and inventory**
- Dataset: `team2-2-59/sarvam-midterm-dataset` @ revision `d2d8f9ed6157fc824a93c227bed1e1160d3a2896`.
- Model: `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` @ revision `e2568c3f7868d8aa3aaabcf28fa100d10d54c170`.
- Manifest records: **40,732**; WAV files found: **40,732**.
- Actual duration from WAV headers: **717,874.588498 s = 199.409608 h**.
- Manifest-declared duration: 717,874.365 s = 199.409546 h.
- Duplicate clip IDs: **0**; duplicate audio paths: **0**; non-canonical duplicate content hashes: **5**.
- Synthetic records (`source.synthetic=true`): **11,230 clips / 86.497794 h** — excluded before sampling, never substituted.

**Sample selection**
- Method: stable clip-ID sort, `random.Random(seed).shuffle()`, whole clips only, no replacement, stop at accumulated actual duration ≥ 10 h.
- Eligible real-speech pool: **29,497 clips / 112.872884 h**.
- Selected: **2,589 whole clips / 36,001.784599 s = 10.000496 h**.
- Exact overrun: **1.784599 s** past the 10 h target.
- Reproducible: `true`; manifest SHA-256 `552292414bb1e359aeee6e6a09949cd6f25157623fd4dfd94a8d49bb07bb7625`.
- Execution order is the shuffled order from the seeded manifest; resume is incremental and deduplicated.

**Execution environment**
- Host: InterIIT compute node `interiit-nodeset1-2`, Slurm job `5449`, joined with `srun --jobid=5449 --overlap`.
- Device: H100 CUDA, `torch 2.8.0+cu128`, `torchaudio 2.8.0+cu128`, `transformers 5.15.1`, `soundfile 0.14.0`, `numpy 2.2.6`, Python 3.10.12.
- Remote artifacts: `~/sarvam_hp_validation/validation_10h/`; logs: `gpu_run.log`, `gpu_finalize.log`.

---

## MEASURED RESULTS

Final values computed directly from the copied remote artifacts and verified by `verify_artifacts.py` (all 17 required artifacts present, audit passed, zero problems). Machine-readable copy: `validation_10h/live_progress_summary.json` and `.csv`.

| Field | Value |
|---|---:|
| status | **`complete_final`** |
| processed_clips | **2,589 / 2,589** |
| status_counts | `ok: 2,589`, `failed: 0`, `partial: 0` |
| processed_audio_hours | **10.000496 h** |
| aligned_words | **87,260** |
| original_words | 87,260 |
| supported_words | 87,260 |
| oov_words | 0 |
| word_coverage_full | 1.0 (all transcript words emitted) |
| blank_id | 0 (calibrated, not assumed) |
| device | `cuda` |
| boundary_accuracy | `not_computed` |

**Throughput (from `runtime_metrics.json`)**
- Wall time: **6,408.741 s = 1.7802 h** (one invocation, 2,589 clips, no skips).
- 0.40398 clips/s; **5.6176× realtime** audio processed.
- Mean clip align time 2.460744 s; p50 1.908491 s; p90 3.64723 s.
- Peak process RSS 1,905.61 MB; current RSS 1,919.0 MB; peak VRAM 1,522.88 MB.
- Mean CPU 21.57%; GPU utilization not sampled (`not_sampled_cuda_available`).

**Structural quality (from `metrics.json`)** — see `validation_10h/metrics.json` for full detail. `boundary_errors.csv` is header-only (116 bytes) and all accuracy fields are `null`.

**No boundary-accuracy result is reported.** Start/end MAE, F1, onset/offset accuracy, and "accurate percentage" are not computed because no independent human word-boundary gold exists for this sample.

---

## CROSS-MODEL AGREEMENT (5 h real speech, independent Whisper)

A deterministic **1,294-clip / 5.000059 h** slice of the shuffled sample was
compared against **faster-whisper large-v3** word timestamps — an independent
**pseudo-reference, not human gold**. Both variants align the same transcript, so
they match the **same 32,110 words** (pure timestamp comparison).

| Metric (1,250 clips) | ORIGINAL | REVISED (final_vad) |
|---|---:|---:|
| Start MAE | **173.7 ms** | 184.1 ms |
| End MAE | **56.4 ms** | 65.3 ms |
| F1@50 | **0.0512** | 0.0364 |
| F1@100 | **0.2643** | 0.2452 |
| F1@200 | **0.6165** | 0.5975 |
| Final-word end MAE | **76.2 ms** | 99.1 ms |
| First starts pinned in leading silence | 3 | **0** |

**Finding:** the revised `final_vad` stack improves operational robustness
(100% coverage, 0 OOV, 0 failures) but was **worse on boundary precision** than
the ORIGINAL configuration against an independent ASR.

**Four-way ablation (same 32,309 matched words):**

| Variant | Start MAE | End MAE | F1@50 | F1@100 | F1@200 |
|---|---:|---:|---:|---:|---:|
| ORIGINAL | **174.4 ms** | 56.6 ms | 0.0662 | 0.3421 | **0.7979** |
| **BLANK_FIX (char)** | 184.8 ms | **44.4 ms** | **0.0669** | **0.3619** | 0.7768 |
| CHAR_VAD | 184.8 ms | 45.8 ms | 0.0660 | 0.3570 | 0.7754 |
| FINAL_VAD | 184.8 ms | 65.5 ms | 0.0470 | 0.3173 | 0.7734 |

**Change made:** the default `boundary_mode` is now **`char`** (previously
`final_vad`), keeping calibrated `blank=0`, no edge consumption, and stride
mapping. `final_vad`/`char_vad` remain available. The final-word RMS loop was
vectorized. This is a cross-model decision; human gold is still required.
See `XMODEL_EVALUATION.md`.

---

## PRIOR RESULT COMPARISON

- No prior aligner outputs for these exact 2,589 clips could be located, so no paired old-vs-new boundary comparison is possible.
- Historical synthetic-TTS pilot numbers (7 clips / 71 words: final-word MAE 8.9 ms, F1@200 0.972, etc.) are **context only** and are not comparable to this real-speech run. They must not be quoted as production accuracy.

---

## HEURISTIC FLAGS

- Every one of the 40,732 records carries upstream `hi_words` timestamps. These are machine-generated pipeline predictions, flagged and **never used as aligner input or reference**.
- 11,230 records are explicitly synthetic; excluded before sampling. No synthetic TTS was substituted for real speech.
- 5 non-canonical duplicate audio content hashes were detected; one canonical record per group was retained by the pre-declared policy.
- Initial dataset inventory hit HTTP 429 errors; resolved by lowering concurrency to 16 workers with retry/backoff. All WAV headers were ultimately read.
- The H100 is shared: two other processes occupied ~25 GB and ~49 GB during the run. GPU utilization was not sampled.
- A prior real-audio stress test failed with `KeyError: 'word'` in `benchmark_runner.py:292`; it is not used as validation evidence.
- Zero failures meant `failure_cases.jsonl` was never written by the runner. Finalize now creates it as a genuinely empty file (no fabricated records), and verify accepts an empty failure file only because there are zero non-ok clips.

---

## UNVERIFIED ASSUMPTIONS

- **No independent human word-boundary gold exists** for the sample or the wider dataset. Boundary accuracy is therefore unverifiable and deliberately not claimed.
- Eligibility relies on the source `synthetic` flag and canonical-hash selection; correctness of those source fields was not independently re-derived.
- Durations come from WAV headers, trusted as actual audio length; no independent re-decoding check was performed.
- The production runner `tools/align_ai4bharat_h100.py` has not been audited on this H100/HF environment.

---

## RECOMMENDATIONS

1. Obtain human-gold word boundaries for 30–60 min of representative real Hindi speech with two independent annotators and adjudication; then compute MAE/F1 and reconsider release status.
2. Audit the production runner `tools/align_ai4bharat_h100.py` separately; the validation harness is not a substitute.
3. Keep `main` PDF-only and all Hindi-aligner work on `feature/hindi-aligner`; do not merge PRs back into `main` unless the PDF-only policy is reversed.
4. Rotate the HF dataset token: it was passed inline in shell commands during this session and may persist in shell history or tool logs, although it was never written into the repo or committed.

---

## FINAL AUDIT

- `verify_artifacts.py --out-dir validation_10h` → `passed: true`, `problems: []`.
- 17/17 required artifacts present; sample clips 2,589; selected hours 10.000496; overrun 1.784599 s.
- per-clip rows 2,589; status counts `{ok: 2589}`; word rows 87,260; failure rows 0.
- `boundary_accuracy_status: not_computed`; `audit_passed: true`.

---

## Evidence files

- `validation_10h/live_progress_summary.json` / `.csv` — machine-readable final results
- `validation_10h/metrics.json`, `source_metrics.csv`, `speaker_metrics.csv` — full measured metrics
- `validation_10h/validation_report.md`, `manual_review_queue.csv`, `worst_examples.csv` — report and review queue
- `validation_10h/dataset_inventory.csv`, `inventory_report.md`, `inventory_metadata.json` — full inventory
- `validation_10h/sample_manifest.csv`, `sample_manifest.jsonl`, `sample_summary.json` — seeded sample
- `validation_10h/per_clip_results.jsonl`, `per_word_results.csv` — raw aligner outputs
- `validation_10h/gpu_run.log`, `gpu_finalize.log`, `config_frozen.json`, `run_metadata.json`, `runtime_metrics.json` — run trace and frozen config
- `HINDI_ALIGNER_README.md` — dedicated aligner notes on `feature/hindi-aligner`

**Bottom line:** the optimized aligner was genuinely executed end-to-end on the H100 over 10.000496 h of real Hindi speech. All 2,589 clips succeeded, 87,260 words were aligned with full coverage, and the artifact audit passed. A 5 h cross-model check against independent Whisper timestamps led to a default change: `boundary_mode` is now **`char`** (previously `final_vad`), which has the lowest end MAE (44.4 ms) and best F1@50/100 while keeping calibrated blank, no edge consumption, and stride mapping. Boundary accuracy remains unmeasured because no human gold exists. Release status remains **CONDITIONAL / NOT READY**.
