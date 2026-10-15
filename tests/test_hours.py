import json, tempfile, unittest
from pathlib import Path
from sarvam_parta.hours import audit_hours

class HoursAuditTests(unittest.TestCase):
    def test_real_interval_union_and_synthetic_distinct_file_duration(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'data.jsonl'
            rows=[
                {'duration':5,'source':{'corpus':'real','source_file':'real/a.wav','start':0,'end':5,'synthetic':False}},
                {'duration':6,'source':{'corpus':'real','source_file':'real/a.wav','start':4,'end':10,'synthetic':False}},
                {'duration':3,'source':{'corpus':'real','source_file':'real/b.wav','start':0,'end':3,'synthetic':False}},
                {'duration':8,'source':{'corpus':'tts','source_file':'gen/a.wav','start':0,'end':8,'synthetic':True,'model':'bulbul:v3','voice':'shubh','source_file_duration':12}},
                {'duration':6,'source':{'corpus':'tts','source_file':'gen/a.wav','start':6,'end':12,'synthetic':True,'model':'bulbul:v3','voice':'shubh','source_file_duration':12}},
            ]
            p.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            out=audit_hours(p)
            self.assertAlmostEqual(out['real_union_hours'],13/3600)
            self.assertAlmostEqual(out['synthetic_union_hours_estimate'],12/3600)
            self.assertAlmostEqual(out['combined_hours_estimate'],25/3600)
            self.assertEqual(out['unique_synthetic_source_files'],1)

    def test_partial_synthetic_source_without_full_duration_is_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'data.jsonl'
            row={'duration':5,'source':{'corpus':'tts','source_file':'gen/a.wav','start':3,'end':8,'synthetic':True,'model':'bulbul:v3','voice':'shubh'}}
            p.write_text(json.dumps(row)+'\n',encoding='utf-8')
            out=audit_hours(p)
            self.assertEqual(len(out['synthetic_partial_source_files_manual_review']),1)

if __name__=='__main__': unittest.main()
