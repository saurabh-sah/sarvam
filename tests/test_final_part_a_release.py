import json, subprocess, sys, tempfile, wave, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def write_wav(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(b'\x00\x00'*24000)
def write_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')

class FinalPartAReleaseTests(unittest.TestCase):
    def test_combines_valid_branches_under_hour_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);write_wav(root/'data/audio/real.wav');write_wav(root/'data/audio/syn.wav')
            real={'id':'real-1','audio':'data/audio/real.wav','duration':1.0,'speaker_id':'spk-1','source':{'corpus':'IndicVoices','source_file':'data/raw/real.flac','start':0.0,'end':1.0,'synthetic':False},'sentences':[{'hi_text':'नमस्ते।','hi_start':0.1,'hi_end':0.5,'en_text':'Hello.','en_alt':[]}],'hi_words':[{'w':'नमस्ते','start':0.1,'end':0.5}],'translation_method':'human reviewed'}
            syn={'id':'syn-1','audio':'data/audio/syn.wav','duration':1.0,'speaker_id':'synthetic:bulbul:v3:shubh','source':{'corpus':'seed','source_file':'data/audio/syn.wav','start':0.0,'end':1.0,'synthetic':True,'model':'bulbul:v3','voice':'shubh','source_file_duration':1.0},'sentences':[{'hi_text':'नमस्ते।','hi_start':0.1,'hi_end':0.5,'en_text':'Hello.','en_alt':[]}],'hi_words':[{'w':'नमस्ते','start':0.1,'end':0.5}],'translation_method':'human reviewed'}
            realp=root/'manifests/real.jsonl';synp=root/'manifests/synthetic.jsonl';write_jsonl(realp,[real]);write_jsonl(synp,[syn])
            output=root/'manifests/part_a.jsonl';report=root/'reports/release.json'
            cmd=[sys.executable,str(ROOT/'scripts/build_final_part_a.py'),'--root',str(root),'--synthetic-ready',str(synp),'--real-ready',str(realp),'--output',str(output),'--report',str(report)]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+'\n'+p.stderr)
            final=[json.loads(x) for x in output.read_text(encoding='utf-8').splitlines() if x.strip()]
            self.assertEqual({r['id'] for r in final},{'real-1','syn-1'})
            self.assertLess(json.loads(report.read_text(encoding='utf-8'))['hour_audit']['combined_hours_estimate'],200)

if __name__=='__main__':unittest.main()
