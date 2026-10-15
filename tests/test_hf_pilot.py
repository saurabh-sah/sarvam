from __future__ import annotations
import io
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sarvam_parta.hf_pilot import (  # noqa: E402
    audio_bytes_to_mono_24k,
    candidate_transcript,
    parse_verification_report,
    row_quality_eligible,
)


class HFPilotTests(unittest.TestCase):
    def test_parse_verification_report(self):
        parsed = parse_verification_report("{'decision': 'excellent', 'noise_persistent': True}")
        self.assertEqual(parsed['decision'], 'excellent')
        self.assertTrue(parsed['noise_persistent'])

    def test_quality_gate_keeps_noise_but_rejects_unclear_audio(self):
        okay = {'verification_report': "{'decision': 'excellent', 'noise_persistent': True}"}
        allowed, _, _ = row_quality_eligible(okay, {'excellent', 'good'})
        self.assertTrue(allowed)
        bad = {'verification_report': "{'decision': 'excellent', 'unclear_audio': True}"}
        allowed, reason, _ = row_quality_eligible(bad, {'excellent', 'good'})
        self.assertFalse(allowed)
        self.assertEqual(reason, 'quality_flag_unclear_audio')

    def test_optional_excluded_flag_rejects_persistent_noise(self):
        row = {'verification_report': "{'decision': 'excellent', 'noise_persistent': True}"}
        allowed, reason, _ = row_quality_eligible(row, {'excellent', 'good'}, {'noise_persistent'})
        self.assertFalse(allowed)
        self.assertEqual(reason, 'quality_flag_noise_persistent')

    def test_optional_excluded_flag_does_not_reject_when_false(self):
        row = {'verification_report': "{'decision': 'excellent', 'noise_persistent': False}"}
        allowed, reason, _ = row_quality_eligible(row, {'excellent', 'good'}, {'noise_persistent'})
        self.assertTrue(allowed)
        self.assertEqual(reason, 'eligible')

    def test_candidate_transcript_prefers_unsanitized_verbatim(self):
        row = {'unsanitized_verbatim': '<umm> नमस्ते', 'verbatim': 'नमस्ते'}
        self.assertEqual(candidate_transcript(row), '<umm> नमस्ते')

    def test_decode_and_resample_flac_or_wav_payload(self):
        import numpy as np
        import soundfile as sf
        original = np.sin(np.linspace(0, 2 * np.pi * 10, 16000, dtype=np.float32)) * 0.2
        encoded = io.BytesIO()
        sf.write(encoded, original, 16000, format='WAV', subtype='PCM_16')
        samples, source_rate = audio_bytes_to_mono_24k(encoded.getvalue())
        self.assertEqual(source_rate, 16000)
        self.assertEqual(len(samples), 24000)
        self.assertTrue(np.isfinite(samples).all())


if __name__ == '__main__':
    unittest.main()
