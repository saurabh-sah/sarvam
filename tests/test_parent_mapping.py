import importlib.util
import sys
import tempfile
import unittest
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "map_indicvoices_parent_sources.py"
spec = importlib.util.spec_from_file_location("map_indicvoices_parent_sources", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

class ParentMappingTests(unittest.TestCase):
    def test_chunk_path_to_parent(self):
        self.assertEqual(mod.parent_details("hindi/train/abc123_chunk_7.flac"), ("abc123", 7, ".flac"))

    def test_non_chunk_name(self):
        self.assertEqual(mod.parent_details("parent_recording.wav"), ("parent_recording", None, ".wav"))

    def test_mapper_groups_parent_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            inp = d / "candidates.jsonl"
            out = d / "targets.csv"
            inp.write_text(
                '{"id":"a","source":{"original_hf_audio_path":"abc_chunk_1.flac","source_sha256":"x"}}\n'
                '{"id":"b","source":{"original_hf_audio_path":"abc_chunk_2.flac","source_sha256":"y"}}\n',
                encoding="utf-8"
            )
            n_records, n_parents = mod.build_targets(inp, out)
            self.assertEqual((n_records, n_parents), (2, 1))
            with out.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["parent_stem"], "abc")
            self.assertEqual(rows[0]["chunk_count"], "2")
            self.assertEqual(rows[0]["chunk_indices"], "1;2")

if __name__ == "__main__":
    unittest.main()
