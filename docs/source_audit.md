# Part A source audit — initial shortlist

**Status: shortlist only; no source is pre-approved by this file.** The competition requires real recordings to come from datasets whose licence allows redistribution. The team is responsible for licence and consent compliance. Record the exact version, access terms, attribution requirements and file-level provenance before accepting any audio.

## Candidate 1 — IndicVoices (Hindi)

- Official card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- The current Hugging Face card labels the dataset CC BY 4.0 and describes natural/spontaneous Indian-language speech. It also says that access requires agreeing to share contact information and that full-length source recordings are distributed in separate archives.
- Why investigate: natural, extempore and conversational speech is relevant to call-like, code-mixed use.
- Before use: access the card and its terms, confirm the available Hindi subset/version and exact attribution obligations, retain source-file identifiers and hashes, and confirm that the audio files selected can be redistributed to the competition organizer under the applicable terms.

## Candidate 2 — Kathbath / IndicSUPERB (Hindi)

- Official card: https://huggingface.co/datasets/ai4bharat/Kathbath
- The current Hugging Face page shows a CC BY 4.0 licence label, but its description also discusses underlying text provenance and the packaging/licensing of the dataset. Access is gated.
- Why investigate: labelled speech can be useful for a clean transcription/alignment pilot.
- Caution: do not treat a repository-level label as proof that every underlying text/audio item is independently cleared for redistribution. Resolve the source/text provenance and terms before including any records. Exclude uncertain records.

## Candidate 3 — BhasaAnuvaad (translation-oriented data)

- Official repository: https://github.com/AI4Bharat/BhasaAnuvaad
- The repository states CC BY 4.0 for its release and describes a speech-translation dataset.
- Why investigate: it may provide translation-aligned examples or a useful source for studying translation conventions.
- Before use: inspect the actual download manifests, languages/directions, audio provenance and any terms of linked corpora. Do not assume every linked data item has the same licence or is eligible for redistribution.

## Approval checklist (one decision per source version)

- [ ] Official source card/repository and exact version recorded.
- [ ] Licence text and attribution requirements saved in the project notes.
- [ ] Access agreement/usage conditions reviewed.
- [ ] Audio redistribution to Sarvam is permitted.
- [ ] Any consent, privacy, or use restrictions are understood.
- [ ] Source files can be identified and hashed.
- [ ] Data-card attribution/citation recorded.
- [ ] A responsible team member marked the source `APPROVED`.

If any item remains unresolved, set the source status to `HOLD` and do not use its audio.
