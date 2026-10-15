import csv, hashlib, json, subprocess, sys, tempfile, wave, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def write_jsonl(p, rows):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
def write_csv(p, rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wav(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(b'\x00\x00'*24000)
    return hashlib.sha256(path.read_bytes()).hexdigest()
def shat(s):return hashlib.sha256(' '.join(s.split()).encode()).hexdigest()

class RealFinalizerTests(unittest.TestCase):
    def test_fully_reviewed_real_candidate_builds_valid_separate_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); audio=root/'data/audio/test.wav'; ah=wav(audio)
            source=root/'data/raw/parent.flac';source.parent.mkdir(parents=True);source.write_bytes(b'pretend-source-bytes'); ssh=hashlib.sha256(source.read_bytes()).hexdigest()
            rid='ivhi-test'; transcript='नमस्ते।'; th=shat(transcript)
            cand=root/'manifests/candidates.jsonl'; write_jsonl(cand,[{'id':rid,'audio':'data/audio/test.wav','duration':1.0,'speaker_id':'spk-1','source':{'corpus':'IndicVoices','source_file':'data/raw/parent.flac','original_hf_audio_path':'parent_chunk_1.flac','source_sha256':ssh,'start':0.0,'end':1.0,'synthetic':False}}])
            tr=root/'manifests/transcript.csv'; write_csv(tr,[{'id':rid,'corrected_hi_text':transcript,'transcript_review_status':'PASS','boundary_complete':'YES','transcript_faithful':'YES','self_contained_meaning':'YES','intelligibility':'CLEAN'}])
            sr=root/'manifests/source.csv'; write_csv(sr,[{'source_id':rid,'corpus':'IndicVoices','local_source_file':'data/raw/parent.flac','source_file_sha256':ssh,'source_start_seconds':0.0,'source_end_seconds':1.0,'redistribution_review':'APPROVED','consent_review':'APPROVED','source_interval_review':'APPROVED'}])
            asr=root/'data/asr.jsonl';write_jsonl(asr,[{'id':rid,'audio_sha256':ah,'reference_text_sha256':th,'transcript_asr':transcript}])
            asrr=root/'reports/asr.csv';write_csv(asrr,[{'id':rid,'audio_sha256':ah,'reference_text_sha256':th,'human_decision':'PASS'}])
            trans=root/'manifests/translations.csv';write_csv(trans,[{'record_id':rid,'sentence_index':'1','hi_text_candidate':transcript,'hi_text_reviewed':transcript,'en_text_candidate':'Hello.','en_text_reviewed':'Hello.','translation_review_status':'PASS','translation_model':'test-model'}])
            align=root/'data/alignment.jsonl';write_jsonl(align,[{'id':rid,'audio_sha256':ah,'transcript_sha256':th,'sentence_word_counts':[1],'hi_words':[{'w':'नमस्ते','start':0.1,'end':0.5}]}])
            alr=root/'manifests/alignment.csv';write_csv(alr,[{'id':rid,'timing_review_status':'PASS'}])
            out=root/'manifests/real_ready.jsonl'; report=root/'reports/readiness.json'
            cmd=[sys.executable,str(ROOT/'scripts/build_part_a_real_ready.py'),'--root',str(root),'--candidate-manifest',str(cand),'--transcript-review',str(tr),'--translation-review',str(trans),'--source-registry',str(sr),'--asr-jsonl',str(asr),'--asr-review',str(asrr),'--alignment-jsonl',str(align),'--alignment-review',str(alr),'--output',str(out),'--report',str(report)]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+'\n'+p.stderr)
            rows=[json.loads(x) for x in out.read_text(encoding='utf-8').splitlines() if x.strip()]
            self.assertEqual(len(rows),1);self.assertFalse(rows[0]['source']['synthetic']);self.assertEqual(rows[0]['sentences'][0]['en_text'],'Hello.')

if __name__=='__main__':unittest.main()
