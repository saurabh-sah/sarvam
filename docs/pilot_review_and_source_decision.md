# Part A pilot review and source decision — 2026-10-14

## Decision

Do **not** scale the current chunk-only extraction policy unchanged. Keep IndicVoices as a primary candidate source, but test reconstruction from its full-length parent recordings plus source JSON annotations before investing in another corpus. The current 23 clips are a QA pilot, not approved training data.

## What was measured

### Metadata sample
The 3,000-row shuffled metadata sample reported:
- 777 rows with duration 10–30 seconds (3.0566 hours of audio).
- 74.1% of sampled rows were shorter than 10 seconds.
- The Hindi train split reports 445,160 rows in the attached dataset README.

A naive scale-up of the 10+ second sample is `3.0566 h × 445,160 / 3,000 ≈ 454 h`. This is only a rough planning estimate: it assumes the sample represents the full split and ignores overlaps, duplicated content, quality rejection, transcript audit and source-hour accounting. It is a strong reason to investigate quality before hunting for more hours; it is not a claim that 454 eligible hours are available.

### Exported 23-record pilot
- 5.147 minutes across 23 records.
- All output WAVs are mono, 24 kHz.
- 8/23 records (34.8%) carry the source `noise_persistent` flag.
- All 23 transcript reviews are still `PENDING`.
- All 23 transcript candidates lack sentence-final punctuation.
- Six candidates have a clear text-based warning that the end may be incomplete; one may begin mid-thought; two contain obvious transcript uncertainty/garbling. These are **triage flags**, not automatic rejects.

The user also listened to all 23 and found audible background noise and unclear starts/ends in some clips. That human audit has higher priority than simple waveform energy measurements.

## Do short (<10 s) records belong?

The competition statement makes Part A clips at most 60 seconds; it does not impose a 10-second minimum on every training record. The 10–60 second range describes evaluation sessions.

Therefore:
- Keep short, **complete, self-contained** commands or utterances where they add coverage (particularly numbers, names, negation and code-switching).
- Do not train on an isolated short word if it is just a cut fragment of a longer sentence.
- Build the main training distribution around coherent source intervals similar to 10–60 second evaluation sessions, with a sensible mixture of shorter complete utterances.
- Do not concatenate already-cropped HF chunks by adding artificial silence and then claim they are original source intervals. Recover the parent audio and its timestamps, or leave the chunks as supplementary candidates with honest provenance.

## Why parent recordings are the next experiment

The attached official IndicVoices README says its Hugging Face records are curated/chunked and that the separately distributed full-length recordings have matching JSON metadata and annotations. The upstream preparation code uses each original JSON's `verbatim` and `normalized` segment lists with `start` / `end` offsets to cut chunk WAVs. The current HF schema omits those offsets and `full_audio_filepath`.

Parent recordings should let us:
1. Recover the actual source interval and avoid incorrect source-hour accounting.
2. Retain natural pauses and speech context around clipped chunk boundaries.
3. Combine successive annotated segments only when they belong to the same speaker and a coherent 10–60 second source interval.
4. correct the transcript against the actual parent audio.
5. reject or selectively retain persistently noisy recordings based on listening, not a single `excellent` decision alone.

## Source selection plan

1. **First: IndicVoices parent-recording experiment.** Extract the original parent names from `manifests/pilot_candidates.jsonl`; match them against one already-downloaded archive at a time. The full audio is distributed in v1–v5 incremental, non-overlapping archives according to the dataset card, so do not blindly download every archive without checking space and match rates.
2. **Build 10–15 minutes from parents** before scaling: aim for natural, coherent single-speaker sessions; 10–45 seconds preferred for the pilot, hard maximum 60 seconds; keep the original source time interval in metadata.
3. **Transcript audit every pilot clip.** Verbatim spoken content, fillers/repetitions and meaningful self-corrections retained; no clipped words; English words written in Devanagari as spoken; final punctuation.
4. **Noise policy:** reject unintelligible or heavily masked speech; keep clean and mildly/moderately noisy speech; reserve heavily noisy speech for deliberate robustness coverage only after manual confirmation that words remain recoverable. Never use waveform RMS alone as a rejection rule.
5. **Second-source fallback:** profile a small sample from AI4Bharat Shrutilipi if parent reconstruction does not give enough usable coverage. Its official card describes speech mined from All India Radio news bulletins and lists CC BY 4.0. This is a candidate for clearer, well-articulated speech and named entities, not a replacement for spontaneous conversational diversity. Sample and review first; do not download its full, very large corpus.
6. **Do not expand to 200 hours yet.** Freeze decisions only after the next 10–15 minute parent-source audit passes.

## Immediate commands

After unpacking the v0.4 patch over the project root:

```powershell
python scripts/map_indicvoices_parent_sources.py `
    --candidates manifests/pilot_candidates.jsonl `
    --output manifests/indicvoices_parent_targets.csv
```

Then, after extracting any one original Hindi archive into a local directory:

```powershell
python scripts/index_indicvoices_parent_archive.py `
    --source-root "D:\data\IndicVoices" `
    --targets manifests/indicvoices_parent_targets.csv `
    --output manifests/indicvoices_parent_matches.csv
```

Start with one archive/version and check match coverage before downloading further versions. If a parent is not found in the current root, that does not mean it is absent from the other archive versions.

## Reproducibility and license

The official IndicVoices README states CC BY 4.0 and asks users to cite the dataset. Keep the README/version, access terms, attribution and source hashes with the data card. The final Part A manifest must contain valid source-file references and source start/end seconds. This pilot's existing manifest treats HF chunks as individual audio sources with 0..duration intervals; do **not** call that final source-hour accounting until parent mapping has been resolved.
