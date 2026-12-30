from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as F


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be read or is empty/corrupted."""


def load_audio(wav_path: Path, target_sr: int = 16_000) -> torch.Tensor:
    """Load an audio file as a 1D float32 mono tensor at ``target_sr``.

    Args:
        wav_path: Path to the audio file.
        target_sr: Expected output sample rate in Hz.

    Returns:
        1D ``torch.float32`` tensor of mono audio samples.

    Raises:
        AudioLoadError: If the file is missing, corrupted, or empty.
    """
    path = Path(wav_path)
    if not path.is_file():
        raise AudioLoadError(f"Audio file not found: {path}")

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:
        raise AudioLoadError(f"Failed to decode audio {path}: {exc}") from exc

    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0:
        raise AudioLoadError(f"Audio file is empty: {path}")

    if arr.ndim > 1:
        # Average channels to mono
        arr = arr.mean(axis=1, dtype=np.float32)

    if not np.all(np.isfinite(arr)):
        raise AudioLoadError(f"Audio contains NaN or Inf values: {path}")

    tensor = torch.from_numpy(np.ascontiguousarray(arr))
    if sr != target_sr:
        tensor = F.resample(tensor, orig_freq=sr, new_freq=target_sr)

    return tensor
