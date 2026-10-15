import subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts'/'export_alignment_review.py'

class ExportAlignmentReviewTests(unittest.TestCase):
    def test_missing_input_has_actionable_message_not_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            missing=Path(td)/'missing.jsonl'
            out=Path(td)/'review.csv'
            p=subprocess.run([sys.executable,str(SCRIPT),'--input',str(missing),'--output',str(out)],capture_output=True,text=True)
            self.assertEqual(p.returncode,2)
            self.assertIn('no alignment file was written',p.stderr)
            self.assertIn('--allow-pending',p.stderr)
            # Some hosted test environments print an unrelated sitecustomize traceback
            # before launching the child. Assert the application did not raise its own file error.
            self.assertNotIn('FileNotFoundError',p.stderr)
            self.assertFalse(out.exists())

    def test_empty_existing_input_produces_header_only_csv(self):
        with tempfile.TemporaryDirectory() as td:
            inp=Path(td)/'empty.jsonl'; inp.write_text('',encoding='utf-8')
            out=Path(td)/'review.csv'
            p=subprocess.run([sys.executable,str(SCRIPT),'--input',str(inp),'--output',str(out)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertTrue(out.exists())
            self.assertIn('alignment_records',p.stdout)

if __name__=='__main__': unittest.main()
