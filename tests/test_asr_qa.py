import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sarvam_parta.asr_qa import normalize_asr_text, compare_transcripts, edit_distance

class ASRQATests(unittest.TestCase):
 def test_punctuation_and_spacing_do_not_count_as_errors(self):
  m=compare_transcripts('नमस्ते, आप कैसे हैं?','नमस्ते आप कैसे हैं')
  self.assertEqual(m['cer'],0.0); self.assertEqual(m['wer'],0.0); self.assertTrue(m['exact_match'])
 def test_number_words_are_not_silently_normalized_to_digits(self):
  m=compare_transcripts('मेरा नंबर नौ आठ है।','मेरा नंबर 98 है।')
  self.assertGreater(m['cer'],0.0); self.assertFalse(m['exact_match'])
 def test_levenshtein(self):
  self.assertEqual(edit_distance('kitten','sitting'),3)
 def test_nfc_and_whitespace(self):
  self.assertEqual(normalize_asr_text('  नमस्ते।  '), normalize_asr_text('नमस्ते'))

if __name__=='__main__': unittest.main()
