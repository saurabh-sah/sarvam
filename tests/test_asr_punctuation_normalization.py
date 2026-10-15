import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sarvam_parta.asr_qa import compare_transcripts

class TestASRPunctuationNormalization(unittest.TestCase):
    def test_missing_punctuation_does_not_increase_wer_or_cer(self):
        result=compare_transcripts("मेरा खाता बंद है।", "मेरा खाता बंद है")
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["wer"],0.0)
        self.assertEqual(result["cer"],0.0)
    def test_real_word_omission_is_not_erased_by_punctuation_normalization(self):
        result=compare_transcripts("रिफंड कब आएगा।", "फंड कब आएगा")
        self.assertFalse(result["exact_match"])
        self.assertGreater(result["wer"],0.0)

if __name__=="__main__": unittest.main()
