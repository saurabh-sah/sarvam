from __future__ import annotations
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from profile_hf_dataset import disable_audio_decoding  # noqa: E402


class FakeStreamingDataset:
    def __init__(self, decode_enabled=True, events=None):
        self.decode_enabled = decode_enabled
        self.events = events if events is not None else []
        self.column_names = ["audio_filepath", "duration", "verbatim"]
        self.features = {}

    def decode(self, enabled=True):
        self.events.append(("decode", enabled))
        return FakeStreamingDataset(enabled, self.events)

    def remove_columns(self, names):
        self.events.append(("remove_columns", tuple(names)))
        self.column_names = [name for name in self.column_names if name not in names]
        return self


class ProfileHFDatasetTests(unittest.TestCase):
    def test_disables_audio_decoding(self):
        dataset = FakeStreamingDataset()
        result = disable_audio_decoding(dataset)
        self.assertFalse(result.decode_enabled)

    def test_required_order_is_decode_off_before_audio_column_removal(self):
        dataset = FakeStreamingDataset()
        dataset = disable_audio_decoding(dataset)
        dataset = dataset.remove_columns(["audio_filepath"])
        self.assertEqual(dataset.events[0], ("decode", False))
        self.assertEqual(dataset.events[1], ("remove_columns", ("audio_filepath",)))


if __name__ == "__main__":
    unittest.main()
