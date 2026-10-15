import csv, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("run_sarvam_asr_audit", ROOT/"scripts"/"run_sarvam_asr_audit.py")
module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)

class TestASRReferencePriority(unittest.TestCase):
    def test_canonical_hindi_candidate_preferred_over_tts_override(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"review.csv"
            with p.open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=["id","audio_path","hi_text_candidate","tts_input_text"])
                w.writeheader(); w.writerow({"id":"x","audio_path":"x.wav","hi_text_candidate":"रिफंड कब आएगा।","tts_input_text":"refund कब आएगा।"})
            rows=module.load_rows(p,Path(td)/"missing.jsonl")
            self.assertEqual(rows[0]["reference_text"],"रिफंड कब आएगा।")
            self.assertEqual(rows[0]["text_source"],"hi_text_candidate")

if __name__=="__main__": unittest.main()
