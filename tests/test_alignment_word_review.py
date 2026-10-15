import importlib.util, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_alignment_word_review", ROOT / "scripts" / "export_alignment_word_review.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

class TestAlignmentWordReview(unittest.TestCase):
    def test_exports_actual_word_times_and_low_confidence(self):
        rec = {
            "id":"x", "audio_path":"a.wav", "transcript":"नौ आठ।", "transcript_sha256":"abc",
            "aligner_model":"example", "alignment_status":"DIAGNOSTIC_ONLY", "diagnostic_only":True,
            "alignment_issues":["low CTC posterior for नौ"],
            "hi_words":[{"w":"नौ","start":0.1,"end":0.3},{"w":"आठ","start":0.35,"end":0.6}],
            "word_alignment_details":[
                {"w":"नौ","start":0.1,"end":0.3,"alignment_confidence":0.01},
                {"w":"आठ","start":0.35,"end":0.6,"alignment_confidence":0.5}
            ]
        }
        rows=module.build_word_rows([rec],{}, {})
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["start_seconds"],0.1)
        self.assertEqual(rows[0]["end_seconds"],0.3)
        self.assertEqual(rows[0]["qa_flags"],"LOW_CTC_POSTERIOR")
        self.assertEqual(rows[0]["diagnostic_only"],"true")
        self.assertEqual(rows[1]["qa_flags"],"")

    def test_preserves_word_review_status_and_notes(self):
        rec={"id":"x","audio_path":"a.wav","transcript":"नमस्ते।","transcript_sha256":"h","hi_words":[{"w":"नमस्ते","start":0,"end":0.4}]}
        prior={("x","h","1","नमस्ते"):{"timing_review_status":"PASS","reviewer_notes":"audited"}}
        rows=module.build_word_rows([rec],prior,{})
        self.assertEqual(rows[0]["timing_review_status"],"PASS")
        self.assertEqual(rows[0]["reviewer_notes"],"audited")

if __name__=="__main__":
    unittest.main()
