import importlib.util, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("run_sarvam_asr_audit_cache",ROOT/"scripts"/"run_sarvam_asr_audit.py")
module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)

class TestASRCacheKey(unittest.TestCase):
    def test_cache_uses_persisted_request_fingerprint(self):
        row={"id":"synhi-0001","request_fingerprint":"abc123","transcript_asr":"मेरा खाता बंद है"}
        cache=module.build_asr_cache([row])
        self.assertIs(cache.get(("synhi-0001","abc123")),row)
    def test_ignores_rows_without_successful_transcript_or_fingerprint(self):
        rows=[
            {"id":"a","request_fingerprint":"x","transcript_asr":None},
            {"id":"b","transcript_asr":"hello"},
        ]
        self.assertEqual(module.build_asr_cache(rows),{})

if __name__=="__main__": unittest.main()
