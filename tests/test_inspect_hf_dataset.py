from __future__ import annotations
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from inspect_hf_dataset import disable_audio_decoding, summarize_value  # noqa: E402


class FakeStreamingDataset:
    def __init__(self, decode_enabled: bool = True):
        self.decode_enabled = decode_enabled

    def decode(self, enabled: bool = True):
        return FakeStreamingDataset(decode_enabled=enabled)


class InspectHFDatasetTests(unittest.TestCase):
    def test_streaming_audio_decoding_is_disabled(self):
        fixed = disable_audio_decoding(FakeStreamingDataset())
        self.assertFalse(fixed.decode_enabled)

    def test_audio_bytes_are_summarized_not_printed(self):
        summary = summarize_value(
            "audio_filepath",
            {"path": None, "bytes": b"fake-audio-payload"},
        )
        self.assertEqual(summary["bytes_size"], len(b"fake-audio-payload"))
        self.assertTrue(summary["bytes_present"])
        self.assertNotIn("bytes", summary)

    def test_text_is_preserved(self):
        self.assertEqual(summarize_value("text", "नमस्ते।"), "नमस्ते।")


if __name__ == "__main__":
    unittest.main()
