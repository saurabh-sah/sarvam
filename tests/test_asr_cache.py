import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_sarvam_asr_audit import build_asr_cache


class ASRCacheTests(unittest.TestCase):
    def test_cache_uses_request_fingerprint_written_by_asr_records(self):
        record = {
            "id": "synhi-0001",
            "request_fingerprint": "fp-123",
            "transcript_asr": "मेरा नंबर नौ है।",
        }
        cache = build_asr_cache([record])
        self.assertIn(("synhi-0001", "fp-123"), cache)
        self.assertIs(cache[("synhi-0001", "fp-123")], record)

    def test_incomplete_asr_records_are_not_cached(self):
        records = [
            {"id": "a", "request_fingerprint": "fp-a"},
            {"id": "b", "request_fingerprint": "fp-b", "transcript_asr": "ok"},
        ]
        cache = build_asr_cache(records)
        self.assertEqual(set(cache), {("b", "fp-b")})


if __name__ == "__main__":
    unittest.main()
