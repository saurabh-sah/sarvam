import json, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sarvam_parta.synthetic_tts import utterance_text, seed_validation_errors

class TestTtsTextOverride(unittest.TestCase):
    def test_override_is_exact_tts_input_but_canonical_transcript_stays_devanagari(self):
        row = {
            "id":"test-repair",
            "domain":"payments",
            "challenge_tags":["refund"],
            "tts_text_override":"कृपया बताइए कि refund कब आएगा।",
            "sentences":[{"hi_text":"कृपया बताइए कि रिफंड कब आएगा।","en_text":"Please tell me when the refund will arrive."}]
        }
        self.assertEqual(utterance_text(row), "कृपया बताइए कि refund कब आएगा।")
        self.assertEqual(seed_validation_errors(row), [])

    def test_empty_override_is_rejected(self):
        row = {"id":"x","tts_text_override":"  ","sentences":[{"hi_text":"नमस्ते।","en_text":"Hello."}]}
        with self.assertRaises(ValueError):
            utterance_text(row)

if __name__ == "__main__":
    unittest.main()
