# v0.7 — Part A quality gates and reproducibility

- Added Sarvam Saaras v4 verbatim ASR cross-check with 16 kHz request copy, audio/settings cache, reference-text hashes, WER/CER diagnostics, and preserved human review decisions.
- Added sentence-level English translation review queue and explicit notes for self-correction, amount, condition, and relative-time risk cases.
- Added CTC Viterbi Hindi forced alignment and a separate manual timing-review export; alignment confidence is retained in diagnostics but excluded from the official `hi_words` shape.
- Added a fail-closed synthetic candidate finalizer that checks audio/transcript/translation/ASR/alignment review gates, exact audio/transcript hashes, word coverage, and output schema. It writes a separate `part_a_synthetic_ready.jsonl`, never appending to `part_a.jsonl`.
- Fixed synthetic unique-file hour accounting: each distinct generated file counts once; real audio uses source-interval union. Partial synthetic source files without full duration metadata are flagged for manual accounting.
- Added a run-card generator that captures artifact hashes, package versions, project commit if available, and stage counts without recording credentials.
- Corrected the `synhi-0010` English translation candidate to “tomorrow evening”; it remains pending bilingual review.
- Added regression/unit tests for CTC alignment, ASR text comparison, review preservation, finalization and hour accounting.

Validation in the development workspace: 51 unit tests passed; scripts compile successfully. Live ASR and gated-model alignment have not been run in the user's environment and still require local credentials/access.
- Extended ASR audit to read real IndicVoices review CSVs (`wav_path`, `corrected_hi_text`) and reject REST requests longer than 30 seconds.
- Added context-aware Sarvam-105B English translation draft generation for fully reviewed real Hindi utterances, with cache keyed by transcript hash and a human-review output queue.
- Added generic reviewed-real Hindi CTC alignment from the transcript review CSV.
- Added real-record finalization with explicit redistribution/consent, boundary, transcript, ASR, English translation and word-timing gates.
- Added combined final Part A release builder that validates both branch manifests, rejects duplicate IDs, and enforces the 200-hour cap before writing the final combined manifest.
- Made the real source registry preserve human review decisions on a rerun only when source hashes and transcript candidates are unchanged; added an explicit source interval/parent accounting gate.
- Fixed ASR cache indexing to use the persisted `request_fingerprint` field; added regression tests so repeated audits reuse successful API results and avoid duplicate credit spend.
