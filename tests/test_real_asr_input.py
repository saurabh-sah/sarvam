import csv, importlib.util, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('run_sarvam_asr_audit',ROOT/'scripts/run_sarvam_asr_audit.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

class RealASRInputTests(unittest.TestCase):
    def test_pilot_review_wav_path_and_corrected_text_are_supported(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'real_review.csv'
            with p.open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['id','wav_path','corrected_hi_text','transcript_review_status']);w.writeheader();w.writerow({'id':'ivhi-test','wav_path':'data/x.wav','corrected_hi_text':'नमस्ते।','transcript_review_status':'PASS'})
            rows=mod.load_rows(p,Path(td)/'no_manifest.jsonl')
            self.assertEqual(rows[0]['audio_path'],'data/x.wav')
            self.assertEqual(rows[0]['reference_text'],'नमस्ते।')
            self.assertEqual(rows[0]['text_source'],'corrected_hi_text')

if __name__=='__main__':unittest.main()
