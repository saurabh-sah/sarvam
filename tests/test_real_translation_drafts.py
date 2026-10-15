import importlib.util, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('draft_real_english_translations',ROOT/'scripts/draft_real_english_translations.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

class RealTranslationDraftTests(unittest.TestCase):
    def test_sentence_split_adds_final_punctuation(self):
        self.assertEqual(mod.split_sentences('पहला वाक्य। दूसरा वाक्य'),['पहला वाक्य।','दूसरा वाक्य।'])
    def test_requires_exact_ordered_json_sentence_count(self):
        body={'choices':[{'message':{'content':'{"translations":[{"sentence_index":1,"en_text":"Hello."}]}'}}]}
        self.assertEqual(mod.parse_response(body,1),['Hello.'])
        with self.assertRaises(ValueError): mod.parse_response(body,2)
    def test_hash_is_whitespace_stable(self):
        self.assertEqual(mod.sha_text('एक  वाक्य।'),mod.sha_text('एक वाक्य।'))
    def test_risk_flags(self):
        self.assertIn('CHECK_NEGATION_OR_CONDITION',mod.risk_flags('condition','अगर सही नहीं है, मत भेजिए।'))

if __name__=='__main__':unittest.main()
