# v0.9 — word-level timing review and TTS repair

- Added optional `tts_text_override` to support controlled pronunciation experiments without changing canonical Devanagari transcript candidates.
- Added two isolated repair candidates for the first `refund` sample.
- Added word-level alignment export with start/end times, durations, CTC confidence and review fields.
- Marked `--allow-pending` alignments as `DIAGNOSTIC_ONLY` and fixed cache reuse so diagnostic alignments are recomputed after later approval.
- Preserves existing audio/review sheets; no API calls or audio synthesis performed by this patch.
- Added regression tests for overrides, word-level exports and alignment-cache policy.
