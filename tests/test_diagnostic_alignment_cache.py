import importlib.util, sys, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
spec=importlib.util.spec_from_file_location("align_hindi_words",ROOT/"scripts"/"align_hindi_words.py")
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)

class TestDiagnosticAlignmentCache(unittest.TestCase):
    def setUp(self):
        self.approved={"PASS","APPROVED","PASS_HUMAN"}

    def test_pending_diagnostic_must_be_recomputed_for_final_run(self):
        cached={"diagnostic_only":True,"audio_review_status":"PENDING","transcript_review_status":"PENDING"}
        self.assertFalse(module.cached_alignment_is_reusable(cached,False,self.approved))

    def test_even_old_cache_without_flag_pending_is_not_reused(self):
        cached={"audio_review_status":"PENDING","transcript_review_status":"PENDING"}
        self.assertFalse(module.cached_alignment_is_reusable(cached,False,self.approved))

    def test_approved_non_diagnostic_cache_is_reusable(self):
        cached={"diagnostic_only":False,"audio_review_status":"PASS","transcript_review_status":"PASS"}
        self.assertTrue(module.cached_alignment_is_reusable(cached,False,self.approved))

    def test_pending_diagnostic_can_be_reused_during_diagnostic_run(self):
        cached={"diagnostic_only":True,"audio_review_status":"PENDING","transcript_review_status":"PENDING"}
        self.assertTrue(module.cached_alignment_is_reusable(cached,True,self.approved))

if __name__=="__main__":
    unittest.main()
