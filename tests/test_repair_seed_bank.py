import json, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sarvam_parta.synthetic_tts import seed_validation_errors, utterance_text

class TestRepairSeedBank(unittest.TestCase):
    def test_two_repair_candidates_are_valid_and_unique(self):
        p=ROOT/"data/synthetic/hindi_repair_seed_bank_v1.jsonl"
        rows=[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual(len(rows),2)
        self.assertEqual(len({r["id"] for r in rows}),2)
        for row in rows:
            self.assertEqual(seed_validation_errors(row),[])
            self.assertTrue(utterance_text(row))
    def test_latin_tts_override_does_not_change_canonical_hindi_sentence(self):
        rows=[json.loads(x) for x in (ROOT/"data/synthetic/hindi_repair_seed_bank_v1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        row=next(r for r in rows if r["id"]=="synhi-0001-r1")
        self.assertIn("refund",utterance_text(row))
        self.assertIn("रिफंड",row["sentences"][-1]["hi_text"])
        self.assertEqual(seed_validation_errors(row),[])

if __name__=="__main__": unittest.main()
