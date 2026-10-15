import csv, importlib.util, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('synthesize_hindi_seed_audio',ROOT/'scripts/synthesize_hindi_seed_audio.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
class ReviewPreservationTests(unittest.TestCase):
 def test_tts_resume_does_not_erase_human_review(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'review.csv'
   fields=['id','audio_path','duration_seconds','domain','challenge_tags','tts_input_text','hi_text_reviewed','audio_review_status','transcript_fidelity_status','boundary_status','translation_review_status','reviewer_notes','request_fingerprint','audio_sha256']
   with p.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerow({'id':'synhi-0001','hi_text_reviewed':'समीक्षित पाठ।','audio_review_status':'PASS','transcript_fidelity_status':'PASS','boundary_status':'PASS','translation_review_status':'PENDING','reviewer_notes':'checked manually'})
   rec={'id':'synhi-0001','audio_path':'data/audio.wav','duration_seconds':10.0,'tts_input_text':'पाठ।','request_fingerprint':'abc','audio_sha256':'def'}
   module.make_review_csv(p,{'synhi-0001':{'domain':'test','challenge_tags':[],'translation_review_status':'pending_bilingual_review'}},[rec])
   with p.open('r',encoding='utf-8-sig',newline='') as f: row=next(csv.DictReader(f))
   self.assertEqual(row['hi_text_reviewed'],'समीक्षित पाठ।');self.assertEqual(row['audio_review_status'],'PASS');self.assertEqual(row['reviewer_notes'],'checked manually')
if __name__=='__main__': unittest.main()
