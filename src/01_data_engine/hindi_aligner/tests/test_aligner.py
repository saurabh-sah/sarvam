from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import torchaudio.functional as TAF

from src.aligner.normalization import normalize_for_alignment
from src.aligner.vakyansh import VakyanshAligner
from src.aligner.viterbi import ctc_forced_align, merge_tokens
from src.evaluation.benchmark_runner import run_benchmark
from src.evaluation.metrics import ClipEvaluationInput, ReferenceWord, evaluate_alignments
from src.preprocessing import AudioLoadError, load_audio
from src.schema import Alignment, Transcript, WordSpan

VOCAB_PATH = Path(
    r"C:\Users\Deepa\AppData\Local\Temp\opencode\aligner_investigation\model_files\vocab.json"
)
GT_DIR = Path(r"C:\Users\Deepa\AppData\Local\Temp\opencode\aligner_investigation\gt")


def _load_vocab() -> dict[str, int]:
    if VOCAB_PATH.is_file():
        return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    # Minimal fallback vocab for pure-unit environments
    return {
        "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "|": 4,
        "न": 39, "म": 44, "स": 51, "्": 66, "त": 35, "े": 61,
        "द": 37, "ु": 57, "ि": 55, "य": 45, "ा": 54,
        "क": 20, "़": 53, "श": 49, "र": 46, "ी": 56, "ष": 50,
    }


def _make_synthetic_emission(
    frame_tokens: list[int],
    vocab_size: int = 67,
    high_logit: float = 10.0,
    low_logit: float = -10.0,
) -> torch.Tensor:
    T = len(frame_tokens)
    logits = torch.full((1, T, vocab_size), low_logit, dtype=torch.float32)
    for t, tok in enumerate(frame_tokens):
        logits[0, t, tok] = high_logit
    return torch.nn.functional.log_softmax(logits, dim=-1)


# =====================================================================
# 1. CTC Viterbi Mathematical Correctness & TorchAudio Cross-Check
# =====================================================================


def test_viterbi_matches_torchaudio_deterministic() -> None:
    torch.manual_seed(42)
    T, C = 40, 20
    logits = torch.randn(1, T, C)
    lp = torch.nn.functional.log_softmax(logits, dim=-1)
    targets = torch.tensor([[5, 6, 6, 4, 7, 8]], dtype=torch.int32)
    il = torch.tensor([T], dtype=torch.int32)
    tl = torch.tensor([targets.shape[1]], dtype=torch.int32)

    ta_tok, ta_sc = TAF.forced_align(lp, targets, input_lengths=il, target_lengths=tl, blank=0)
    vi_tok, vi_sc = ctc_forced_align(lp, targets, input_lengths=il, target_lengths=tl, blank=0)

    assert torch.equal(ta_tok.cpu(), vi_tok.cpu())
    assert torch.allclose(ta_sc.cpu(), vi_sc.cpu(), atol=1e-5)

    ta_spans = TAF.merge_tokens(ta_tok[0], ta_sc[0], blank=0)
    vi_spans = merge_tokens(vi_tok[0], vi_sc[0], blank=0)
    assert len(ta_spans) == len(vi_spans) == targets.shape[1]
    for a, b in zip(ta_spans, vi_spans):
        assert int(a.token) == b.token
        assert int(a.start) == b.start
        assert int(a.end) == b.end


def test_viterbi_wrong_vs_correct_blank_on_silence_edges() -> None:
    # 10 leading silence (blank=0), word1 [20, 21], sep [4], word2 [22, 22], 10 trailing silence (blank=0)
    frames = [0] * 10 + [20, 20, 21, 0, 4, 0, 22, 0, 22] + [0] * 10
    lp = _make_synthetic_emission(frames)
    targets = torch.tensor([[20, 21, 4, 22, 22]], dtype=torch.int32)

    tok_ok, sc_ok = ctc_forced_align(lp, targets, blank=0)
    spans_ok = merge_tokens(tok_ok[0], sc_ok[0], blank=0)
    assert len(spans_ok) == 5
    # First token starts at frame 10 (after 10 frames of leading silence), NOT frame 0
    assert spans_ok[0].start == 10
    # Last token ends at frame 19 (before 10 frames of trailing silence), NOT frame 29
    assert spans_ok[-1].end == 19
    # Repeated label [22, 22] remains two distinct spans
    assert spans_ok[3].token == 22 and spans_ok[4].token == 22
    assert spans_ok[3].end <= spans_ok[4].start

    # With wrong blank=1, score collapses catastrophically
    _, sc_bad = ctc_forced_align(lp, targets, blank=1)
    assert float(sc_ok.sum()) > -1.0
    assert float(sc_bad.sum()) < -100.0


def test_viterbi_impossible_path_raises() -> None:
    lp = _make_synthetic_emission([0, 0, 0])
    targets = torch.tensor([[20, 20, 20]], dtype=torch.int32)  # needs >= 5 frames
    with pytest.raises(RuntimeError):
        ctc_forced_align(lp, targets, blank=0)


# =====================================================================
# 2. Tokenization, Normalization & OOV Policy
# =====================================================================


def test_normalization_preserves_original_and_handles_unicode() -> None:
    vocab = _load_vocab()
    # Includes: precomposed nukta (क़), ZWJ, ZWNJ, Devanagari danda, comma, English, digits, rare letter ऩ
    text = "नमस्ते, क़िला क्\u200dष क्\u200cष very 2024 ऩया ।"
    norm = normalize_for_alignment(text, vocab=vocab, unk_token_id=3)

    assert norm.original_text == text
    assert [w.original_word for w in norm.words] == text.split()

    # Word 0: "नमस्ते," -> punctuation stripped -> ok
    assert norm.words[0].status == "ok"
    assert norm.words[0].alignment_word == "नमस्ते"

    # Word 1: "क़िला" -> NFC decomposes क़ -> क + ़ -> ok
    assert norm.words[1].status == "ok"

    # Words 2,3: ZWJ/ZWNJ stripped -> ok
    assert norm.words[2].status == "ok"
    assert norm.words[3].status == "ok"

    # Word 4: English "very" -> oov (never <unk> aligned!)
    assert norm.words[4].status == "oov"
    assert norm.words[4].oov_chars == ["v", "e", "r", "y"]

    # Word 5: Digits "2024" -> oov
    assert norm.words[5].status == "oov"
    assert norm.words[5].oov_chars == ["2", "0", "2", "4"]

    # Word 6: Rare "ऩया" -> oov on 'ऩ'
    assert norm.words[6].status == "oov"
    assert norm.words[6].oov_chars == ["ऩ"]

    # Word 7: "।" -> punctuation_only (not treated as spoken word)
    assert norm.words[7].status == "punctuation_only"


# =====================================================================
# 3. Audio Preprocessing (Stereo, Resampling, Corrupted)
# =====================================================================


def test_preprocessing_stereo_resample_and_corrupted(tmp_path: Path) -> None:
    # Stereo at 44100 Hz -> mono 16000 Hz
    sr_in = 44_100
    t = np.linspace(0, 0.5, int(sr_in * 0.5), endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 440 * t)], axis=1)
    p_stereo = tmp_path / "stereo.wav"
    sf.write(str(p_stereo), stereo, sr_in)

    audio = load_audio(p_stereo, target_sr=16_000)
    assert audio.ndim == 1
    assert abs(audio.shape[0] - 8000) <= 5

    # Corrupted file
    p_bad = tmp_path / "bad.wav"
    p_bad.write_bytes(b"NOT_A_WAV_FILE")
    with pytest.raises(AudioLoadError):
        load_audio(p_bad, 16_000)

    # Empty file
    p_empty = tmp_path / "empty.wav"
    sf.write(str(p_empty), np.zeros((0,), dtype=np.float32), 16_000)
    with pytest.raises(AudioLoadError):
        load_audio(p_empty, 16_000)

    # Missing file
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "missing.wav", 16_000)


# =====================================================================
# 4. Evaluation Metrics & Benchmark Runner
# =====================================================================


def test_identity_aware_metrics_no_cross_word_matching() -> None:
    # Neighboring word cannot count as a correct match even if timestamps overlap
    al = Alignment(
        start=0.5,
        end=1.5,
        words=[
            WordSpan(word="दूसरा", start=0.5, end=1.0, original_index=0),
        ],
    )
    ref = [ReferenceWord(word="पहला", start=0.5, end=1.0, original_index=0)]
    report = evaluate_alignments(
        [ClipEvaluationInput(clip_id="c1", speaker_id="s1", session_id="ses1", duration=2.0, alignment=al, reference_words=ref)]
    )
    assert report.operational.missing_words == 1
    assert report.operational.extra_words == 1
    assert report.tolerance_f1[50.0].f1 == 0.0


def test_benchmark_runner_resumable_and_deterministic(tmp_path: Path) -> None:
    # Dummy aligner for fast deterministic runner test
    class DummyAligner:
        def load(self, device: str) -> None:
            pass

        def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
            words = transcript.text.split()
            if not words:
                return Alignment(start=0.0, end=0.0, words=[], status="failed", reason="empty")
            return Alignment(
                start=0.1,
                end=0.5,
                words=[WordSpan(word=w, start=0.1 + 0.1 * i, end=0.2 + 0.1 * i, original_index=i) for i, w in enumerate(words)],
                status="ok",
                total_words=len(words),
                supported_words=len(words),
            )

    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    sf.write(str(wav_a), np.zeros(16000, dtype=np.float32), 16000)
    sf.write(str(wav_b), np.zeros(16000, dtype=np.float32), 16000)

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"clip_id": "a", "audio_path": "a.wav", "transcript": "नमस्ते", "speaker_id": "s1", "duration": 1.0}),
                json.dumps({"clip_id": "b", "audio_path": "b.wav", "transcript": "", "speaker_id": "s2", "duration": 1.0}),
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "val"
    m1 = run_benchmark(DummyAligner(), manifest, out_dir, seed=20261127, resume=False)  # type: ignore[arg-type]
    # Resume run must not duplicate clips
    m2 = run_benchmark(DummyAligner(), manifest, out_dir, seed=20261127, resume=True)  # type: ignore[arg-type]
    assert m1["operational"]["total_clips"] == 2
    assert m2["operational"]["total_clips"] == 2
    assert len((out_dir / "per_clip_results.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert len((out_dir / "failure_cases.jsonl").read_text(encoding="utf-8").splitlines()) == 1


# =====================================================================
# 5. Real Vakyansh Checkpoint Integration Tests
# =====================================================================


@pytest.fixture(scope="module")
def vakyansh_aligner() -> VakyanshAligner:
    aligner = VakyanshAligner()
    aligner.load("cpu")
    return aligner


def test_real_checkpoint_blank_calibration_and_geometry(vakyansh_aligner: VakyanshAligner) -> None:
    assert vakyansh_aligner.blank_id == 0
    assert vakyansh_aligner.calibration is not None
    assert vakyansh_aligner.calibration.margin_logprob > 0.5
    assert math.isclose(vakyansh_aligner.frame_stride_sec, 0.02, abs_tol=1e-9)


def test_real_checkpoint_clean_clip_and_determinism(vakyansh_aligner: VakyanshAligner) -> None:
    clip_json = GT_DIR / "A_clean.json"
    if not clip_json.is_file():
        pytest.skip("Pilot GT clip not present")
    meta = json.loads(clip_json.read_text(encoding="utf-8"))
    wav_path = GT_DIR.parent / meta["path"]
    text = " ".join(meta["words"])

    al1 = vakyansh_aligner.align(wav_path, Transcript(text=text))
    al2 = vakyansh_aligner.align(wav_path, Transcript(text=text))

    assert al1.status == "ok"
    assert len(al1.words) == len(meta["words"])
    assert al1.words[0].start > 0.2  # NOT pinned to 0.00s
    assert al1.words[-1].end < meta["duration"] - 0.2  # NOT pinned to clip end
    for i, w in enumerate(al1.words):
        assert w.end > w.start
        assert w.score is not None
        if i > 0:
            assert w.start >= al1.words[i - 1].end
    # Determinism
    assert [(w.start, w.end) for w in al1.words] == [(w.start, w.end) for w in al2.words]


def test_real_checkpoint_no_uniform_fallback_on_oov_or_empty(vakyansh_aligner: VakyanshAligner) -> None:
    clip_json = GT_DIR / "A_clean.json"
    if not clip_json.is_file():
        pytest.skip("Pilot GT clip not present")
    meta = json.loads(clip_json.read_text(encoding="utf-8"))
    wav_path = GT_DIR.parent / meta["path"]

    # Empty transcript
    al_empty = vakyansh_aligner.align(wav_path, Transcript(text="   "))
    assert al_empty.status == "failed"
    assert al_empty.words == []
    assert al_empty.reason == "empty_transcript"

    # All OOV (long English) -> must fail explicitly, NEVER return uniform timestamps
    al_oov = vakyansh_aligner.align(wav_path, Transcript(text="hello world 2024 test"))
    assert al_oov.status == "failed"
    assert al_oov.words == []
    assert al_oov.reason == "all_words_oov"

    # Partial OOV (Hindi + English + digits) -> partial alignment, OOV words excluded & recorded
    al_partial = vakyansh_aligner.align(wav_path, Transcript(text="नमस्ते 2024 मेरा very नाम"))
    assert al_partial.status == "partial"
    assert [w.word for w in al_partial.words] == ["नमस्ते", "मेरा", "नाम"]
    assert al_partial.oov_words == [1, 3]
    assert al_partial.oov_chars == {1: ["2", "0", "2", "4"], 3: ["v", "e", "r", "y"]}


def test_oov_boundary_no_leakage_into_omitted_word_region() -> None:
    """Word before an omitted OOV word must NOT expand across the OOV word's acoustic region."""
    # Synthetic emission:
    # frames 0..5: blank (0)
    # frames 5..10: "न म" (39, 44) -> word 0 ("नम")
    # frames 10..15: blank (0)
    # frames 15..16: sep "|" (4)
    # frames 16..35: blank (0) -- represents omitted OOV word "2024" acoustic region!
    # frames 35..40: "म न" (44, 39) -> word 2 ("मन")
    frames = [0] * 5 + [39, 39, 44, 44, 44] + [0] * 5 + [4] + [0] * 19 + [44, 44, 39, 39, 39] + [0] * 5
    lp = _make_synthetic_emission(frames)

    al = VakyanshAligner(blank_id=0, boundary_mode="endsep")
    al._frame_stride_sec = 0.02
    vocab = _load_vocab()
    from src.aligner.normalization import normalize_for_alignment

    # OOV in middle ("नम 2024 मन")
    norm = normalize_for_alignment("नम 2024 मन", vocab=vocab, unk_token_id=3)
    words, _ = al._align_supported_words(
        emission=lp,
        supported_words=norm.supported_words,
        oov_indices_set={w.original_index for w in norm.oov_words},
        total_original_words=norm.total_words,
        vocab=vocab,
        blank_id=0,
        frame_sec=0.02,
        audio_duration=len(frames) * 0.02,
        audio=torch.zeros(len(frames) * 320, dtype=torch.float32),
    )
    assert len(words) == 2
    # Word 0 ("नम") must end at char_end (frame 10 * 0.02 = 0.20s), NOT at sep frame 15 (0.30s)!
    assert math.isclose(words[0].start, 0.10, abs_tol=1e-4)
    assert math.isclose(words[0].end, 0.20, abs_tol=1e-4)
    assert math.isclose(words[1].start, 0.70, abs_tol=1e-4)


def test_oov_positions_beginning_end_consecutive_and_punct() -> None:
    vocab = _load_vocab()
    from src.aligner.normalization import normalize_for_alignment

    # Beginning OOV
    n1 = normalize_for_alignment("2024 नमस्ते", vocab=vocab, unk_token_id=3)
    assert [w.original_index for w in n1.oov_words] == [0]
    assert [w.original_index for w in n1.supported_words] == [1]

    # End OOV
    n2 = normalize_for_alignment("नमस्ते 2024", vocab=vocab, unk_token_id=3)
    assert [w.original_index for w in n2.oov_words] == [1]
    assert [w.original_index for w in n2.supported_words] == [0]

    # Consecutive OOV + punctuation-only token
    n3 = normalize_for_alignment("नमस्ते , 2024 very दुनिया", vocab=vocab, unk_token_id=3)
    assert [w.original_index for w in n3.oov_words] == [2, 3]
    assert [w.original_index for w in n3.supported_words] == [0, 4]
    assert n3.words[1].status == "punctuation_only"


@pytest.mark.parametrize("tau_ms", [20.0, 50.0, 100.0, 150.0, 200.0])
def test_tolerance_f1_ieee754_exact_and_boundary(tau_ms: float) -> None:
    """Exact tau_ms (including IEEE-754 0.50 - 0.48 = 20.000000000000018 ms) must count as match."""
    tau_s = tau_ms / 1000.0
    # Construct exact boundary difference using 0.48 -> 0.48 + tau_s
    ref_s = 0.48
    pred_s = round(ref_s + tau_s, 4)
    ref_e = 1.00
    pred_e = round(ref_e - tau_s, 4)

    al_exact = Alignment(start=pred_s, end=pred_e, words=[WordSpan(word="नमस्ते", start=pred_s, end=pred_e, original_index=0)])
    ref = [ReferenceWord(word="नमस्ते", start=ref_s, end=ref_e, original_index=0)]
    rep_exact = evaluate_alignments(
        [ClipEvaluationInput(clip_id="c1", speaker_id="s1", session_id="ses1", duration=2.0, alignment=al_exact, reference_words=ref)]
    )
    assert rep_exact.tolerance_f1[tau_ms].f1 == 1.0
    # Single speaker -> bootstrap CI must be None (not estimable)
    assert rep_exact.bootstrap_cis == []

    # Just above threshold (+0.5 ms) -> must miss
    al_miss = Alignment(
        start=pred_s + 0.0005,
        end=pred_e - 0.0005,
        words=[WordSpan(word="नमस्ते", start=pred_s + 0.0005, end=pred_e - 0.0005, original_index=0)],
    )
    rep_miss = evaluate_alignments(
        [ClipEvaluationInput(clip_id="c1", speaker_id="s1", session_id="ses1", duration=2.0, alignment=al_miss, reference_words=ref)]
    )
    assert rep_miss.tolerance_f1[tau_ms].f1 == 0.0


def test_one_word_utterance_and_no_trailing_silence() -> None:
    # One-word utterance with no trailing silence: frames 5..10
    frames = [0] * 5 + [39, 39, 44, 44, 44]
    lp = _make_synthetic_emission(frames)
    al = VakyanshAligner(blank_id=0, boundary_mode="endsep")
    al._frame_stride_sec = 0.02
    vocab = _load_vocab()
    from src.aligner.normalization import normalize_for_alignment

    norm = normalize_for_alignment("नम", vocab=vocab, unk_token_id=3)
    words, _ = al._align_supported_words(
        emission=lp,
        supported_words=norm.supported_words,
        oov_indices_set=set(),
        total_original_words=1,
        vocab=vocab,
        blank_id=0,
        frame_sec=0.02,
        audio_duration=len(frames) * 0.02,
        audio=torch.zeros(len(frames) * 320, dtype=torch.float32),
    )
    assert len(words) == 1
    assert math.isclose(words[0].start, 0.10, abs_tol=1e-4)
    assert math.isclose(words[0].end, 0.20, abs_tol=1e-4)


def test_default_boundary_mode_uses_final_word_acoustic_refinement() -> None:
    """Default must not be the truncated char-end ENDSEP final word."""
    assert VakyanshAligner()._boundary_mode == "final_vad"


def test_final_vad_does_not_extend_across_trailing_oov() -> None:
    """Acoustic tail refinement must not absorb an omitted trailing OOV word."""
    # Word "नम" ends at frame 10 (0.20s); frames 10..29 are the OOV region.
    frames = [0] * 5 + [39, 39, 44, 44, 44] + [0] * 20
    lp = _make_synthetic_emission(frames)
    frame_sec = 0.02
    duration = len(frames) * frame_sec

    # Loud voiced tail over the omitted OOV region would tempt refinement.
    t = np.arange(int(duration * 16000), dtype=np.float32) / 16000.0
    audio = torch.from_numpy(
        (0.2 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
    )

    al = VakyanshAligner(blank_id=0, boundary_mode="final_vad")
    al._frame_stride_sec = frame_sec
    vocab = _load_vocab()
    from src.aligner.normalization import normalize_for_alignment

    norm = normalize_for_alignment("नम 2024", vocab=vocab, unk_token_id=3)
    words, _ = al._align_supported_words(
        emission=lp,
        supported_words=norm.supported_words,
        oov_indices_set={w.original_index for w in norm.oov_words},
        total_original_words=norm.total_words,
        vocab=vocab,
        blank_id=0,
        frame_sec=frame_sec,
        audio_duration=duration,
        audio=audio,
    )
    assert len(words) == 1
    assert math.isclose(words[0].end, 0.20, abs_tol=1e-4)


def test_all_boundary_modes_accepted() -> None:
    """Every documented boundary mode must construct without error."""
    for mode in (
        "char", "char_vad", "endsep", "endmid", "sep", "mid",
        "final_vad", "final_posterior",
    ):
        aligner = VakyanshAligner(boundary_mode=mode)  # type: ignore[arg-type]
        assert aligner is not None


def test_default_boundary_mode_is_char() -> None:
    """The cross-model ablation selected character boundaries as default."""
    assert VakyanshAligner().boundary_mode == "char"
