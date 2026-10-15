# Decision log

## D-001 — Build the validator before the data pipeline

**Decision:** implement manifest and WAV contract checks before adding ASR, alignment, translation or TTS integrations.

**Reason:** malformed metadata and invalid audio are deterministic failures; they should be caught cheaply and automatically rather than in the mid-term audit.

**Alternatives considered:** assemble a large dataset first and write validators later; start directly with model/API integrations.

**Trade-off:** this does not prove semantic correctness, but makes all later stages safer and easier to debug.

## D-002 — Begin with a small pilot

**Decision:** start with about 20–30 minutes across multiple speakers and source conditions, not the full 200-hour limit.

**Reason:** reveals source metadata, transcript, alignment and licensing problems before scaling compute and manual review costs.

**Alternatives considered:** use the full permitted allowance immediately; start with only one clip.

**Trade-off:** the pilot is not enough for useful model training; it is a pipeline-validation set.

## D-003 — Source approval is explicit

**Decision:** all candidate rows begin as `PENDING` review; no source is automatically approved from a public licence label alone.

**Reason:** the problem statement assigns redistribution and consent compliance to the team, and some dataset cards describe access conditions or underlying source material.

## D-004 — Keep raw audio out of Git

**Decision:** `.gitignore` excludes raw, interim, and final audio.

**Reason:** audio may be large, gated, private, or subject to redistribution conditions. Track manifests/code in Git; store audio in appropriately controlled storage and a private dataset repository as allowed by the rules.

## D-005 — Profile duration distribution before selecting pilot records

**Decision:** profile metadata from a shuffled bounded stream before extracting audio. Export only clips in the requested duration range, with a per-speaker cap and an affirmative dataset QA decision.

**Reason:** the initial three-row inspection showed that the stream contains both useful-length audio and sub-2-second chunks, including neighbouring chunk names from the same speaker. Blindly choosing the first rows would make a poor pilot.

**Alternatives considered:** export the first N records; download the complete Hindi split; assume `normalized` is a verbatim transcript.

**Trade-off:** the small shuffled pilot is not representative of the entire dataset and does not itself resolve overlap provenance; use it only to validate the pipeline.

## D-006 — Keep extracted records outside the final manifest until reviewed

**Decision:** write pilot candidates and a transcript-review CSV separately from `manifests/part_a.jsonl`.

**Reason:** the candidate lacks the mandatory English translation and word-level Hindi alignment, and its transcript field may contain spelling/normalization errors. Rights review remains pending.

**Alternatives considered:** create partially filled final records or silently promote the `normalized` field.

**Trade-off:** requires an explicit human review step but prevents unverified data from appearing submission-ready.
