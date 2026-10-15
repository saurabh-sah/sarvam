import csv, hashlib, json, subprocess, sys, tempfile, wave
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]

def write_jsonl(path, rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8')
def write_csv(path, rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 fields=list(rows[0].keys()) if rows else ['id']
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def wav_bytes(path):
 with wave.open(str(path),'wb') as w:
  w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(b'\x00\x00'*24000)
 return hashlib.sha256(path.read_bytes()).hexdigest()
class PartAFinalizerTests(unittest.TestCase):
 def test_full_reviewed_candidate_builds_separate_valid_manifest(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td); audio=root/'data/audio/test.wav'; audio.parent.mkdir(parents=True); ah=wav_bytes(audio)
   rec={'id':'test-001','audio':'data/audio/test.wav','duration':1.0,'speaker_id':'synthetic:bulbul:v3:shubh','source':{'corpus':'test_seed','source_file':'data/audio/test.wav','start':0.0,'end':1.0,'synthetic':True,'model':'bulbul:v3','voice':'shubh'},'sentences':[{'hi_text':'नमस्ते।','en_text':'Hello.','en_alt':[]}],'hi_words':[{'w':'नमस्ते','start':0.1,'end':0.5}],'translation_method':'human-reviewed test'}
   generated={'id':'test-001','audio_path':'data/audio/test.wav','duration_seconds':1.0,'audio_sha256':ah,'tts_input_text':'नमस्ते।','sentences':[{'hi_text':'नमस्ते।','en_text':'Hello.','en_alt':[]}],'source':{'corpus':'test_seed','source_file':'data/audio/test.wav','start':0.0,'end':1.0,'synthetic':True,'model':'bulbul:v3','voice':'shubh'}}
   transcript='नमस्ते।'; th=hashlib.sha256(transcript.encode()).hexdigest()
   inputs={
    'generated':root/'data/generated.jsonl','asr':root/'data/asr.jsonl','alignment':root/'data/alignment.jsonl',
    'audio_review':root/'manifests/audio_review.csv','translation_review':root/'manifests/trans_review.csv','asr_review':root/'reports/asr_review.csv','alignment_review':root/'manifests/alignment_review.csv',
    'output':root/'manifests/ready.jsonl','report':root/'reports/readiness.json'
   }
   write_jsonl(inputs['generated'],[generated])
   write_jsonl(inputs['asr'],[{'id':'test-001','audio_sha256':ah,'reference_text_sha256':th,'transcript_asr':transcript}])
   write_jsonl(inputs['alignment'],[{'id':'test-001','audio_path':'data/audio/test.wav','audio_sha256':ah,'transcript':transcript,'transcript_sha256':th,'aligner_model':'fixture','sentence_texts':['नमस्ते।'],'sentence_word_counts':[1],'alignment_issues':[],'hi_words':[{'w':'नमस्ते','start':0.1,'end':0.5}]}])
   write_csv(inputs['audio_review'],[{'id':'test-001','hi_text_reviewed':transcript,'audio_review_status':'PASS','transcript_fidelity_status':'PASS','boundary_status':'PASS'}])
   write_csv(inputs['translation_review'],[{'record_id':'test-001','sentence_index':'1','hi_text_candidate':transcript,'hi_text_reviewed':transcript,'en_text_candidate':'Hello.','en_text_reviewed':'Hello.','translation_review_status':'PASS'}])
   write_csv(inputs['asr_review'],[{'id':'test-001','audio_sha256':ah,'reference_text_sha256':th,'human_decision':'PASS'}])
   write_csv(inputs['alignment_review'],[{'id':'test-001','timing_review_status':'PASS'}])
   args=[sys.executable,str(ROOT/'scripts/build_part_a_synthetic_ready.py'),'--root',str(root),'--generated-manifest',str(inputs['generated']),'--asr-jsonl',str(inputs['asr']),'--alignment-jsonl',str(inputs['alignment']),'--audio-review',str(inputs['audio_review']),'--translation-review',str(inputs['translation_review']),'--asr-review-csv',str(inputs['asr_review']),'--alignment-review',str(inputs['alignment_review']),'--output',str(inputs['output']),'--report',str(inputs['report'])]
   proc=subprocess.run(args,text=True,capture_output=True)
   self.assertEqual(proc.returncode,0,msg=proc.stdout+'\n'+proc.stderr)
   final=[json.loads(x) for x in inputs['output'].read_text(encoding='utf-8').splitlines() if x.strip()]
   self.assertEqual(len(final),1);self.assertEqual(final[0]['sentences'][0]['hi_start'],0.1);self.assertEqual(final[0]['hi_words'][0]['w'],'नमस्ते')

if __name__=='__main__': unittest.main()
