# Archive size decision and next experiment — 2026-10-14

## Decision: do not download the full original-audio archives yet

The user reports that each IndicVoices original-audio release is a `.tgz`, with `v1_Hindi_train.tgz` around 13–14 GB. The current parent-target CSV has 23 records and every row is `EXPECTED_BASENAME_ONLY`; none has been matched against a local parent archive. Downloading 13–14 GB merely to resolve 23 pilot records is not justified yet, and the README says v1–v5 are incremental/non-overlapping subsets, so v1 alone may not contain every target.

Do not delete the current pilot. Treat it as evidence that selection by `decision=excellent` alone is too weak. The user listened and found significant background noise and unclear starts/ends in some clips; that evidence outranks a broad automated quality label.

## Duration decision

The competition Part A requirement sets a maximum clip duration of 60 seconds; it does not set a universal 10-second minimum. The 10–60-second range is given for evaluation sessions. Therefore this project should evaluate short, complete utterances as well as longer samples rather than enforce a hard 10-second minimum on every Part A record.

Recommended selection logic:
- 5–10 s cohort: keep only clips that are self-contained after listening; especially useful for short requests, numbers, names, negation and code-switching.
- 10–60 s cohort: prioritize coherent longer utterances and session-like speech.
- Reject or repair clips whose speech is cut at either boundary, or whose words are obscured by noise.
- Do not join already-cropped clips to pretend they are a continuous original recording. Only reconstruct from parent audio if/when an affordable, verifiable parent retrieval route is found.

## Why not download all five archives?

The metadata profile's naive estimate implies the train split may have more than 200 hours of 10+ second audio before quality filtering. This extrapolation is not a census, but it means there is no current evidence that scarcity of long clips requires a 13–14 GB archive download. First compare a quality-filtered HF chunk pilot across two duration cohorts. If clean chunks still have systematically clipped boundaries, investigate selective parent retrieval or consider another corpus.

## Next controlled experiment

Run two separate five-minute pilots with identical quality filters and seed, differing only in duration:

1. `pilot_strict_5_10`: 5 to 9.99 seconds.
2. `pilot_strict_10_60`: 10 to 60 seconds.

Exclude `noise_persistent`, `echo_present`, `chatter_persistent`, `mispronunciation`, and `long_pauses`, in addition to the always-rejected flags `wrong_language`, `unclear_audio`, `low_volume`, `skipping_words`, and `off_topic`.

Review each pilot blind to duration group if possible, recording:
- boundary complete? (yes / uncertain / no)
- intelligibility (clean / mild noise / moderate noise / heavily masked)
- transcript faithful? (yes / correction needed / uncertain)
- self-contained meaning? (yes / no)

Do not auto-reject based on RMS or energy at first/last 300 ms alone. Those statistics can flag a record for listening, but speech can legitimately start immediately or end with a low-energy consonant.

Keep source-hour accounting honest: the parent-target CSV provides only hypothesized basenames, not verified parent matches or source offsets. For now, maintain the exact HF chunk asset hash/path as provenance and do not claim parent-level interval accounting is resolved. Before final submission, verify that this interpretation satisfies competition audit expectations; if not, recover source intervals from parent JSON.
