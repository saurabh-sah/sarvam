# v0.5 changelog

- Added CLI support for excluding selected true values in IndicVoices `verification_report` through `--exclude-flags` and `--exclude-persistent-noise`.
- Added regression tests for optional quality flag filtering.
- Added a duration-cohort pilot plan (5–9.99 s vs 10–60 s) to compare self-contained short utterances against longer chunks.
- Explicitly decided not to download the large v1–v5 parent archives yet. The uploaded parent target CSV contains 23 hypothesized basenames only; none has been matched to an archive/version.
- All tests: 19 passed.

This is an audit-stage patch only. It does not approve source licensing, transcripts, translations, alignments, or final source-hour accounting.
