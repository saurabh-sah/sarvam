from __future__ import annotations
import base64, io, json, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sarvam_parta.synthetic_tts import (decode_sarvam_response, normalize_wav_bytes,
 request_fingerprint, request_payload, seed_validation_errors, utterance_text, load_jsonl)

class SyntheticTTSTests(unittest.TestCase):
 def test_seed_bank_has_36_unique_rows_and_no_validation_errors(self):
  rows=load_jsonl(ROOT/"data/synthetic/hindi_seed_bank.jsonl")
  self.assertEqual(len(rows),36)
  self.assertEqual(len({r['id'] for r in rows}),len(rows))
  self.assertTrue(all(not seed_validation_errors(r) for r in rows))
 def test_self_correction_targets_do_not_state_abandoned_value_as_fact(self):
  rows={r["id"]:r for r in load_jsonl(ROOT/"data/synthetic/hindi_seed_bank.jsonl")}
  self.assertIn("zero",rows["synhi-0004"]["sentences"][0]["en_text"].lower())
  self.assertNotIn("nine.",rows["synhi-0004"]["sentences"][0]["en_text"].lower())
  self.assertIn("twenty-first",rows["synhi-0012"]["sentences"][0]["en_text"].lower())
  self.assertNotIn("twentieth",rows["synhi-0012"]["sentences"][0]["en_text"].lower())
  self.assertIn("Kanpur",rows["synhi-0019"]["sentences"][0]["en_text"])
  self.assertNotIn("Lucknow",rows["synhi-0019"]["sentences"][0]["en_text"])
 def test_utterance_joins_sentences_without_changing_text(self):
  row={"id":"x","sentences":[{"hi_text":"पहला वाक्य।"},{"hi_text":"दूसरा वाक्य।"}]}
  self.assertEqual(utterance_text(row),"पहला वाक्य। दूसरा वाक्य।")
 def test_text_validator_rejects_latin_and_digits(self):
  row={"id":"x","domain":"banking","challenge_tags":["digits"],"sentences":[{"hi_text":"मेरा OTP 1234 है।","en_text":"My OTP is one two three four."}]}
  self.assertTrue(any("Latin letters or numeric digits" in e for e in seed_validation_errors(row)))
 def test_request_payload_is_fixed_to_competition_pilot_settings(self):
  cfg=json.loads((ROOT/"configs/synthetic_tts.json").read_text(encoding="utf-8"))
  p=request_payload("नमस्ते।",cfg)
  self.assertEqual(p["model"],"bulbul:v3"); self.assertEqual(p["language_code"],"hi-IN"); self.assertEqual(p["speech_sample_rate"],24000)
 def test_fingerprint_changes_if_pace_changes(self):
  cfg=json.loads((ROOT/"configs/synthetic_tts.json").read_text(encoding="utf-8")); p=request_payload("नमस्ते।",cfg)
  fp=request_fingerprint("x",p); p2=dict(p,pace=1.1)
  self.assertNotEqual(fp,request_fingerprint("x",p2))
 def test_decode_sarvam_response(self):
  wav=b"RIFFxxxxWAVEfmt "
  raw,rid=decode_sarvam_response({"audios":[base64.b64encode(wav).decode()],"request_id":"req123"})
  self.assertEqual(raw,wav); self.assertEqual(rid,"req123")
 def test_audio_normalizer_outputs_24k_mono_pcm16(self):
  import numpy as np, soundfile as sf, wave
  b=io.BytesIO(); sf.write(b,np.zeros((16000,2),dtype=np.float32),16000,format="WAV",subtype="PCM_16")
  result,meta=normalize_wav_bytes(b.getvalue())
  with wave.open(io.BytesIO(result),"rb") as wf:
   self.assertEqual(wf.getframerate(),24000); self.assertEqual(wf.getnchannels(),1); self.assertEqual(wf.getsampwidth(),2)
  self.assertEqual(meta["duration_seconds"],1.0)

if __name__=="__main__": unittest.main()
