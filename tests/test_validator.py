from __future__ import annotations

import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sarvam_parta.validator import RecordValidationError, validate_manifest, validate_record_shape, validate_wav  # noqa: E402


def write_silence_wav(path: Path, duration: float = 1.0, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = int(duration * sample_rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frame_count)


def valid_record() -> dict:
    return {
        "id": "rec-000001",
        "audio": "data/final/audio/rec-000001.wav",
        "duration": 1.0,
        "speaker_id": "spk-0001",
        "source": {"corpus": "test-fixture", "source_file": "fixture.wav", "start": 0.0, "end": 1.0, "synthetic": False},
        "sentences": [{"hi_text": "नमस्ते।", "hi_start": 0.0, "hi_end": 0.9, "en_text": "Hello."}],
        "hi_words": [{"w": "नमस्ते।", "start": 0.0, "end": 0.9}],
        "translation_method": "unit-test-fixture"
    }


class ValidatorTests(unittest.TestCase):
    def test_valid_record_shape(self):
        self.assertEqual(validate_record_shape(valid_record())["id"], "rec-000001")

    def test_synthetic_requires_model_and_voice(self):
        record = valid_record()
        record["source"]["synthetic"] = True
        with self.assertRaises(RecordValidationError):
            validate_record_shape(record)

    def test_valid_wav(self):
        with tempfile.TemporaryDirectory() as temp:
            wav_path = Path(temp) / "audio.wav"
            write_silence_wav(wav_path)
            self.assertEqual(validate_wav(wav_path, 1.0), [])

    def test_manifest_with_wav_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record = valid_record()
            write_silence_wav(root / record["audio"])
            manifest = root / "part_a.jsonl"
            manifest.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            count, errors = validate_manifest(manifest, root)
            self.assertEqual(count, 1)
            self.assertEqual(errors, [])

    def test_path_escape_is_rejected(self):
        with self.assertRaises(RecordValidationError):
            from sarvam_parta.validator import resolve_audio_path
            resolve_audio_path("../outside.wav", Path("/tmp/dataset"))


if __name__ == "__main__":
    unittest.main()
