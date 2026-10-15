import sys, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from sarvam_parta.ctc_alignment import viterbi_ctc_forced_align

class CTCAlignmentTests(unittest.TestCase):
 def test_known_path_for_two_tokens(self):
  # Vocabulary: blank=0, A=1, B=2. Best path is blank, A, A, blank, B, blank.
  lp=np.full((6,3),-9.0,dtype=np.float32)
  for t,k in enumerate([0,1,1,0,2,0]): lp[t,k]=0.0
  out=viterbi_ctc_forced_align(lp,[1,2],blank_id=0)
  self.assertEqual([(x['start_frame'],x['end_frame_exclusive']) for x in out],[(1,3),(4,5)])
 def test_repeated_labels_require_separation(self):
  lp=np.full((4,2),-8.0,dtype=np.float32)
  for t,k in enumerate([0,1,0,1]): lp[t,k]=0
  out=viterbi_ctc_forced_align(lp,[1,1],blank_id=0)
  self.assertEqual(len(out),2)
  self.assertLess(out[0]['end_frame_exclusive'],out[1]['end_frame_exclusive'])
 def test_fails_for_too_many_target_tokens(self):
  with self.assertRaises(ValueError): viterbi_ctc_forced_align(np.zeros((2,3)),[1,2,1],0)
 def test_rejects_blank_inside_target(self):
  with self.assertRaises(ValueError): viterbi_ctc_forced_align(np.zeros((3,3)),[1,0],0)

if __name__=='__main__': unittest.main()
