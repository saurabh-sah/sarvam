# v0.6

- Added a controlled Hindi synthetic text bank with paired English translation candidates and challenge tags.
- Added seed bank validator that checks IDs, sentence punctuation and policy that Hindi text contains no Latin letters or numeric digits.
- Added resumable Sarvam Bulbul v3 REST synthesis adapter with cache fingerprints, retries, WAV normalization to mono PCM-16/24 kHz, hashing and a human QA sheet.
- Pinned conservative pilot settings: hi-IN, shubh, 24 kHz, pace 1.0, temperature 0.2.
- Kept all generated artifacts in intermediate manifests; no generated records were promoted to the official Part A manifest.
- Added tests with synthetic WAV fixtures; no network request or Sarvam API key required for testing.
