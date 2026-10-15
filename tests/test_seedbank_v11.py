import json, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class SeedBankV11Tests(unittest.TestCase):
 def setUp(self): self.rows={json.loads(x)['id']:json.loads(x) for x in (ROOT/'data/synthetic/hindi_seed_bank_v1_1.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()}
 def test_translation_candidate_fixed_for_future_upload(self):
  s=self.rows['synhi-0010']['sentences'][1]['en_text'].lower()
  self.assertIn('tomorrow evening',s); self.assertNotIn('yesterday evening',s)
 def test_hindi_tts_text_is_unchanged_in_revision(self):
  old={json.loads(x)['id']:json.loads(x) for x in (ROOT/'data/synthetic/hindi_seed_bank.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()}
  for rid,r in self.rows.items(): self.assertEqual([s['hi_text'] for s in r['sentences']],[s['hi_text'] for s in old[rid]['sentences']])
 def test_seed_revision_preserves_36_rows(self): self.assertEqual(len(self.rows),36)
if __name__=='__main__': unittest.main()
