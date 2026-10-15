"""Reproducible helpers for controlled Hindi synthetic speech generation."""
from __future__ import annotations
import base64, hashlib, io, json, math, time, wave
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows=[]
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle,1):
            if not line.strip(): continue
            try: row=json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row,dict): raise ValueError(f"{path}:{line_no}: each line must be an object")
            rows.append(row)
    return rows


def utterance_text(row: dict[str, Any]) -> str:
    """Return the exact text sent to TTS.

    Optional ``tts_text_override`` is intended for controlled pronunciation repair
    experiments only. The canonical transcript/translation sentence pairs remain
    in ``sentences`` and must still be reviewed against the resulting audio.
    """
    override = row.get("tts_text_override")
    if override is not None:
        if not isinstance(override, str) or not override.strip():
            raise ValueError(f"{row.get('id','<unknown>')}: tts_text_override must be a non-empty string")
        return override.strip()
    sentences=row.get("sentences")
    if not isinstance(sentences,list) or not sentences:
        raise ValueError(f"{row.get('id','<unknown>')}: sentences must be a non-empty list")
    parts=[]
    for i,sentence in enumerate(sentences):
        if not isinstance(sentence,dict): raise ValueError(f"{row.get('id')}: sentence {i} must be an object")
        text=sentence.get("hi_text")
        if not isinstance(text,str) or not text.strip(): raise ValueError(f"{row.get('id')}: sentence {i} has empty hi_text")
        parts.append(text.strip())
    return " ".join(parts)


def request_payload(text: str, config: dict[str, Any]) -> dict[str, Any]:
    return {
        "text": text,
        "model": config["model"],
        "language_code": config["language_code"],
        "speaker": config["speaker"],
        "speech_sample_rate": int(config["speech_sample_rate"]),
        "output_audio_codec": config["output_audio_codec"],
        "pace": float(config["pace"]),
        "temperature": float(config["temperature"]),
    }


def request_fingerprint(record_id: str, payload: dict[str, Any]) -> str:
    # API outputs may be stochastic; this key describes the exact request and lets us cache archived outputs.
    return sha256_bytes(canonical_json({"record_id":record_id,"request":payload}).encode("utf-8"))


def normalize_wav_bytes(raw: bytes, target_rate: int = 24000) -> tuple[bytes, dict[str, Any]]:
    """Decode TTS WAV, convert to mono PCM-16 target rate without loudness changes."""
    if not raw: raise ValueError("empty TTS audio response")
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError("Install requirements-synthetic.txt (numpy, scipy, soundfile, requests)") from exc
    try:
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as exc:
        raise ValueError(f"TTS response is not a decodable WAV payload: {exc}") from exc
    if audio.size == 0 or sr <= 0: raise ValueError("TTS audio is empty or has invalid sample rate")
    if not np.isfinite(audio).all(): raise ValueError("TTS audio contains NaN or infinity")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    original_sr=int(sr)
    if sr != target_rate:
        from math import gcd
        g=gcd(int(sr),int(target_rate))
        mono=resample_poly(mono,target_rate//g,int(sr)//g).astype(np.float32,copy=False)
    peak=float(np.max(np.abs(mono))) if mono.size else 0.0
    if not math.isfinite(peak) or peak > 1.05: raise ValueError(f"audio peak outside expected range: {peak}")
    out=io.BytesIO()
    sf.write(out, np.clip(mono,-1.0,1.0), target_rate, format="WAV", subtype="PCM_16")
    result=out.getvalue()
    with wave.open(io.BytesIO(result),"rb") as wf:
        meta={"sample_rate_hz":wf.getframerate(),"channels":wf.getnchannels(),"sample_width_bytes":wf.getsampwidth(),"frame_count":wf.getnframes(),"duration_seconds":wf.getnframes()/wf.getframerate(),"source_sample_rate_hz":original_sr,"peak_abs":peak}
    if meta["sample_rate_hz"] != target_rate or meta["channels"] != 1 or meta["sample_width_bytes"] != 2:
        raise ValueError(f"normalization did not meet WAV contract: {meta}")
    return result,meta


def decode_sarvam_response(body: dict[str, Any]) -> tuple[bytes,str|None]:
    audios=body.get("audios")
    if not isinstance(audios,list) or not audios or not isinstance(audios[0],str):
        raise ValueError(f"Sarvam TTS response has no audios[0]; response keys={sorted(body.keys())}")
    try: raw=base64.b64decode(audios[0],validate=True)
    except Exception as exc: raise ValueError("could not base64-decode audios[0]") from exc
    request_id=body.get("request_id")
    return raw, str(request_id) if request_id is not None else None


def seed_validation_errors(row: dict[str, Any]) -> list[str]:
    errors=[]
    rid=row.get("id")
    if not isinstance(rid,str) or not rid.strip(): errors.append("id must be nonempty string")
    if not isinstance(row.get("domain"),str) or not row["domain"].strip(): errors.append("domain must be nonempty")
    if not isinstance(row.get("challenge_tags"),list) or not row["challenge_tags"]: errors.append("challenge_tags must be a nonempty list")
    try: sentences=row.get("sentences"); utterance_text(row)
    except (ValueError,TypeError) as exc: errors.append(str(exc)); sentences=[]
    if not isinstance(sentences,list) or not sentences: errors.append("sentences must be nonempty list")
    else:
        for i,s in enumerate(sentences):
            hi=s.get("hi_text","") if isinstance(s,dict) else ""
            en=s.get("en_text","") if isinstance(s,dict) else ""
            if not isinstance(en,str) or not en.strip(): errors.append(f"sentence {i}: en_text is empty")
            elif en.strip()[-1] not in ".!?。！？": errors.append(f"sentence {i}: en_text should end with punctuation")
            if isinstance(hi,str) and hi.strip():
                if hi.strip()[-1] not in ".!?।॥！？": errors.append(f"sentence {i}: hi_text should end with sentence-final punctuation")
                if any(("A" <= c <= "Z") or ("a" <= c <= "z") or c.isdigit() for c in hi):
                    errors.append(f"sentence {i}: hi_text contains Latin letters or numeric digits; write English words and numbers as spoken in Devanagari")
    return errors
