# v0.8 — Alignment workflow UX fix

- Made `export_alignment_review.py` handle a missing alignment JSONL file with an actionable message and exit code 2 instead of a Python traceback.
- Improved alignment skip messages to include each review status and whether `hi_text_reviewed` is present.
- Added a clear diagnostic-only command using `--allow-pending`; final alignment still requires reviewed audio, transcript and boundaries.
- Added regression tests for missing and empty alignment input.
- This patch does not change existing audio or review sheets.
