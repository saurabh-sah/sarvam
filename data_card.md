# Sarvam Part A Data Card (`data_card.md`)

**Team VaniStream — Inter-IIT Tech Meet 15.0 (Cross-Language Communication: Real-Time Hindi → English S2ST)**

A `199.41 h` (`40,732`-clip) Hindi–English speech translation corpus compliant with the Sarvam Problem Statement §3 Part A and §5.2 schema (`0.59 h` below the `200 h` cap).

> **Training recipe:** See [`TRAINING.md`](TRAINING.md). **Model results:** See [`model_card.md`](model_card.md). **Licences & IP:** See [`LICENSE`](LICENSE).

---

## 1. Dataset Summary

| Property | Value |
| --- | --- |
| **Dataset Repository (private)** | `<private-hf-org>/sarvam-midterm-dataset` |
| **Revision** | `485ed9e95b5ed505bbe2025e92a0b49e6c2a390d` *(note: Final Report Table XXI cites `d2d8f9ed`; see Section 8)* |
| **Total Clips** | **`40,732`** (`29,502` real / `11,230` synthetic) |
| **Total Hours** | **`199.41 h`** (`0.59 h` below `200 h` cap) |
| **Real vs. Synthetic** | **`112.91 h` real (56.6%)** / **`86.50 h` synthetic (43.4%)** |
| **Audio Format** | Mono, 16-bit PCM WAV (`pcm_s16le`), **`24 kHz`** |
| **Clip Duration** | `10–60 s` (max `60.0 s`; `0` clips over `60 s`), single speaker per clip |
| **Hindi Transcripts** | IndicVoices Level 1 verbatim Devanagari (disfluencies/fillers preserved, numbers as words, English in Devanagari, sentence-final punctuation) |
| **Word-Level Alignments** | `1,673,771` `hi_words` entries; initial Part A via Vakyansh CTC, **realigned in Part B via `HindiAlignNew`** |
| **Distinct `speaker_id` Values** | `3,440` (includes generic `Male`/`Female` and `fleurs_hindi:unknown` where upstream provides none) |
| **Sentences / Translations** | `40,732` records; faithful `en_text` on every record; `en_alt` metadata present for `29,451` records *(Part B selected `en_alt` on `11,449` records / `28%` and `en_text` on `29,283`)* |
| **Translation Methods** | `nmt` (`22,249`) · `indictrans2` (`7,267`) · `nmt+llm` (`11,216`) |
| **Manifest Schema** | §5.2 JSONL (`manifest.jsonl`, SHA-256 `19a6b524faa467551722a57e6dcbc9283e450a0e5e3e0ded681b1e08f26ae852`) |

---

## 2. Corpus Composition (All 12 Sources)

| Group | Corpus | Type | Clips | Hours | Share | Upstream Licence |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Public | `indicvoices_r_hindi` | Real | 9,971 | 39.53 | 19.8% | CC-BY-4.0 |
| Synthetic | `llm-written` *(natural)* | Synthetic | 6,435 | 47.38 | 23.8% | CC-BY-NC *(OmniVoice weights)* |
| Public | `mucs_hinglish` | Real | 5,867 | 21.90 | 11.0% | CC-BY-4.0 |
| Public | `rasa_hindi` | Real | 4,906 | 17.85 | 9.0% | CC-BY-4.0 |
| Public | `shrutilipi_hindi` | Real | 3,090 | 10.65 | 5.3% | CC-BY-4.0 |
| Public | `indicvoices_hindi` | Real | 2,874 | 11.15 | 5.6% | CC-BY-4.0 |
| Synthetic | `friend:youtube-transcripts` | Synthetic | 2,410 | 18.51 | 9.3% | CC-BY-NC *(OmniVoice weights)* |
| Synthetic | `fallback:curated-rules` *(template)* | Synthetic | 2,385 | 20.61 | 10.3% | CC-BY-NC *(OmniVoice weights)* |
| Public | `kathbath_hindi` | Real | 991 | 3.11 | 1.6% | CC-BY-4.0 |
| Public | `fleurs_hindi` | Real | 892 | 3.41 | 1.7% | CC-BY-4.0 |
| Public | `lahaja_hindi` | Real | 599 | 2.33 | 1.2% | MIT |
| Team | `manual_volunteer_collection_v1` | Real | 312 | 2.98 | 1.5% | Team volunteer consent *(PII CSV excluded)* |
| **Subtotal** | **Public (8 corpora)** | **Real** | **29,190** | **109.93** | **55.1%** | — |
| **Subtotal** | **Volunteer (99 speakers)** | **Real** | **312** | **2.98** | **1.5%** | — |
| **Subtotal** | **Voice-cloned (220 voices)** | **Synthetic** | **11,230** | **86.50** | **43.4%** | — |
| **Total** | **12 sources** | **Mixed** | **40,732** | **199.41** | **100.0%** | — |

### Why These Three Source Families?

- **Public corpora (`29,190` clips, `109.93 h`, mean `13.6 s`):** Broad domain/style coverage (`12` domains, `5` speech styles, `54.6%` female, partly model-estimated). Specialisations: Shrutilipi news (74% entity-dense), MUCS Hinglish (90% code-mixed), Rasa & Shrutilipi (negations), IndicVoices-R (conditions). `10.02 h` (`2,805` clips) of `120.02 h` scraped were pruned for composition.
- **Volunteer recordings (`312` clips, `2.98 h`, mean `34.4 s`, median `33.5 s`):** `99` speakers (`77.5` effective speakers, entropy `6.28 bits`, Gini `0.380`), `14` finance-first prompt categories across a category × emotion × mode grid from a `1,355`-prompt bank, collected with explicit consent.
- **Voice-cloned synthetic dialogues (`11,230` clips, `86.50 h`, mean `27.7 s`, `0.452 s/word`):** Generated with **`k2-fsa/OmniVoice`** (selected over IndicF5 on `120` paired clips across entity acc. `0.957` vs `0.882`, UTMOS `3.46` vs `2.84`, speaker sim. `0.951` vs `0.922`, RTF `0.44` vs `2.61`). `220` base voices (`392` raw variants) across `19` Indian L1 accents/states. Fills real-data gaps: PNRs, OTPs, PIN codes, account numbers, calibrated 7-tier `lakh`/`crore` amounts (`₹350–₹45,00,000`), and **`1,834` explicit self-repairs**.

![Part A Data Engine Pipeline](assets/architecture/part_a_data_engine.png)

![Synthetic Voice-Cloning TTS Pipeline](assets/architecture/synthetic_tts_pipeline.png)

---

## 3. Group-Disjoint 92/3/5 Splits

Real (`29,502` clips, `112.91 h`) and synthetic (`11,230` clips, `86.50 h`) pools are split independently across **`9,361` disjoint groups** so no speaker, source recording, or base cloned voice crosses splits:

- **By speaker ID:** Volunteer (`99`), Kathbath (`42`), Lahaja (`70`), MUCS Hinglish (`497`), IndicVoices (`880`), IndicVoices-R (`368`).
- **By source recording:** FLEURS (`speaker_id` unknown), Rasa (`Male`/`Female`), Shrutilipi (recording-level IDs).
- **By base cloned voice:** `392` raw variants collapsed onto `220` base voices.

| Split | Clips | Hours | Share | Part B Target (`en_text` / `en_alt`) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Train** | `37,515` | `183.46` | 92.0% | `26,961` / `10,554` | `33,587` planned / `33,421` cached (`172.55 h`) |
| **Val** | `1,219` | `5.98` | 3.0% | `857` / `362` | `1,095` planned / `1,090` cached (`5.73 h`) |
| **Test (held out)** | `1,998` | `9.97` | 5.0% | `1,465` / `533` | `1,408` real (`5.64 h`) + `590` synthetic (`4.32 h`); hash `2910825e` |
| **Total** | **`40,732`** | **`199.41`** | **100.0%** | **`29,283` / `11,449`** | Zero clip or WAV duplication |

---

## 4. Manifest Schema (§5.2 JSONL)

One JSON object per line in `manifest.jsonl` (no empty `source` fields permitted):

```json
{
  "id": "rec-000123",
  "audio": "source_audio/public/<corpus>/<file>.wav",
  "duration": 41.36,
  "speaker_id": "spk-0042",
  "source": {
    "corpus": "indicvoices_r_hindi",
    "source_file": "...",
    "start": 132.48,
    "end": 173.84,
    "synthetic": false
  },
  "sentences": [
    {
      "hi_text": "<verbatim Hindi Level 1>",
      "hi_start": 0.42,
      "hi_end": 4.10,
      "en_text": "<faithful English translation>",
      "en_alt": ["<monotonic English candidate>"]
    }
  ],
  "hi_words": [
    {"w": "मैंने", "start": 0.42, "end": 0.71}
  ],
  "translation_method": "nmt+llm"
}
```

For synthetic records (`source.synthetic = true`), `source` additionally declares `model` and `voice`, with `start = 0` and `end = duration`. All `hi_words` and `sentences` timestamps are in seconds from clip start, ordered, non-negative, and bounded within `[0, duration]`.

---

## 5. Processing Pipeline Summary

Source code: `src/01_data_engine/` (`data_pipeline/`, `notebooks/`, `voice_generation/`, `tts_corpus_builder/`, `hindi_aligner/`).

1. **Public row-level filtering:** Metadata-only acquisition (`10–60 s`, non-empty text), normalization (raw transcripts never edited), conditional punctuation, deterministic text metrics, audio quality gates, and `Qwen2.5-7B-Instruct` annotation (10 entity types, 12 domains, negation, condition, self-correction, repetition) yielding a 0–5 richness ranking score (ranks only, never a hard gate).
2. **Audio preprocessing:** Decoding, phase-safe stereo downmix (drop inverted channel), `24 kHz` mono PCM-16 conversion, gain-normalized analysis copy (`−26 dBFS`, max `+24 dB`), **Silero VAD** pause-aware splitting (`10–59.5 s` snapped to exact sample boundaries preserving `source.start`/`source.end`).
3. **ASR & punctuation:** **`Indic-Transcribe-Core`** with silence-aware chunking `≤ 30 s` where trusted reference transcripts are absent; **`Cadence`** punctuation restoration (accepted only if word sequence is preserved identically).
4. **Word-level Hindi forced alignment:**
   - *Part A initial:* `vakyansh-wav2vec2-hindi-him-4200` character-CTC aligner (MIT, `123.2×` real time; selected after eliminating 14 of 16 candidates; `IndicWav2Vec` used for audit spot-checks).
   - *Part B rebuild (`HindiAlignNew`):* Fixed six boundary defects; realigned all **`40,732` clips (`199.41 h`)** with zero failures/mismatches. Proxy voiced-frame F1 on `510` held-out clips (`2.54 h`) rose from `0.776` (original CTC) and `0.825` (MFA IndicMFA) to **`0.936`**.
5. **Monotonic English translation:** **`IndicTrans2`** NMT draft → **`DeepSeek-v4.1-flash`** (`LLM-1`) noun/role/entity correction → **`SimAlign`** word linking → **`DeepSeek-v4.1-flash`** (`LLM-2`) generating up to 3 monotonic `en_alt` candidates ranked by `AL_norm` and normalized Kendall's `τ_norm` with a **90% content coverage guard**.
6. **Closed-loop synthetic QC:** Clause chunking `≤ 10 s`, stereo-phase guard, `−45 dBFS` silence gate, RMS tail trim, loopback ASR (`Indic-Transcribe-Core`), **WavLM** speaker similarity `≥ 0.72`, speaking-rate ratio `[0.5, 1.8]`, up to `4` seeded retries (`3.3%` regenerated).

---

## 6. Quality Gates Summary

| Gate | Requirement / Check |
| --- | --- |
| Audio & Duration | `24 kHz`, mono, PCM-16 WAV; `10–60 s`; single speaker; union real + distinct synthetic hours `< 200 h` (`199.41 h`) |
| Transcripts | Unicode NFC (precomposed nuktas), numbers as Devanagari words, English in Devanagari (no bracketed Latin), sentence-final punctuation |
| Word Alignments | Every word timed (grapheme CTC / `HindiAlignNew`, zero OOV), monotonic, non-negative, bounded inside `[0, duration]` |
| Translations | Non-empty `en_text`; preserves entities, numbers, `lakh`/`crore` units (never converted), negation, semantic roles, self-corrections; `en_alt` ≥ 90% coverage |
| Synthetic TTS | All key spans found or CER `≤ 0.20`, WavLM similarity `≥ 0.72`, tempo ratio `0.5–1.8`, phase & silence checks |
| §5.2 Validator | Re-reads WAV headers, rejects empty `source` or extra fields, verifies timestamp ordering and `< 200 h` cap |

---

## 7. Known Limitations

- No human gold word-boundary timestamps exist on this corpus; `HindiAlignNew` F1 (`0.936`) is an audio-energy proxy partially favorable by construction because the aligner snaps boundaries to energy.
- Upstream speaker IDs are unavailable for FLEURS (`unknown`) and coarse for Rasa (`Male`/`Female`); those corpora are grouped by source recording instead.
- `86.50 h` (`43.4%`) is synthetic voice-cloned speech from `OmniVoice`, and the held-out test split's `590` synthetic clips come from the same generator as training.
- Closed/paid APIs declared for data construction only (never used at inference): `DeepSeek-v4.1-flash` (translation refinement/alternatives), `bulbul:v3` (`shubh`, `en-IN` Part B English targets, **not redistributed**).

---

## 8. Revision & Discrepancy Notes

1. **Part A HF revision mismatch:** Submission metadata pins `<private-hf-org>/sarvam-midterm-dataset` at **`485ed9e95b5ed505bbe2025e92a0b49e6c2a390d`** ("audio-verified Part A manifest revision used for training"), while Final Report Table XXI cites short hash **`d2d8f9ed`** for the same repo. Both are recorded here transparently.
2. **Corpus table rounding:** `rasa_hindi` is `17.85 h` (matching Mid-Term Report Table I so public corpora sum exactly to `109.93 h` and total to `199.41 h`). An earlier draft of `model_card.md` rounded this to `17.86 h`.
3. **`en_alt` counts:** The Part A manifest carries `en_alt` entries for `29,451` records; Part B training-pair construction selected `en_alt` on **`11,449` records (28%)** and `en_text` on **`29,283` records** (Final Report Table IV).

---

## 9. Licences & Responsible Use

- **Public real corpora:** Retain upstream licences — CC-BY-4.0 (`indicvoices_r_hindi`, `mucs_hinglish`, `rasa_hindi`, `shrutilipi_hindi`, `indicvoices_hindi`, `kathbath_hindi`, `fleurs_hindi`) and MIT (`lahaja_hindi`).
- **Volunteer recordings (`manual_volunteer_collection_v1`):** Team-collected with explicit informed consent; consent CSV containing PII is strictly excluded from the repository.
- **Synthetic Hindi audio (`llm-written`, `friend:youtube-transcripts`, `fallback:curated-rules`):** Generated using `k2-fsa/OmniVoice` (CC-BY-NC weights) and labeled `source.synthetic = true`.
- **Bulbul v3 English target audio (Part B only):** Generated under Sarvam competition API credits; per **Problem Statement §10.3**, **must NOT be published or redistributed**.
- **Metadata & IP:** See [`LICENSE`](LICENSE) for full Problem Statement §10.3–§10.5 terms.
