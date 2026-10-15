#!/usr/bin/env python3
"""Inspect a tiny streaming sample from a Hugging Face speech dataset.

This prints metadata and audio shape/sample rate only; it does not save audio.
It requires the optional `datasets` package and an authorized Hugging Face session
for gated repositories. Do not paste access tokens into this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def summarize_value(key: str, value: Any) -> Any:
    """Convert a dataset value to printable metadata without exposing audio bytes."""
    if isinstance(value, dict) and ("array" in value or "bytes" in value or "path" in value):
        # HF Audio(decode=False) returns {"path": ..., "bytes": ...}.
        # Never print the actual byte payload: it may be a complete audio file.
        if "array" not in value:
            payload = value.get("bytes")
            return {
                "path": value.get("path"),
                "bytes_present": payload is not None,
                "bytes_size": len(payload) if isinstance(payload, (bytes, bytearray)) else None,
            }
        array = value.get("array")
        summary = {
            "path": value.get("path"),
            "sampling_rate": value.get("sampling_rate"),
            "num_samples": len(array) if array is not None and hasattr(array, "__len__") else None,
        }
        if summary["num_samples"] is not None and summary["sampling_rate"]:
            summary["duration_seconds"] = summary["num_samples"] / summary["sampling_rate"]
        return summary
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str) and len(value) > 500:
            return value[:500] + "…[truncated]"
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{type(value).__name__}: {len(value)} bytes>"
    if isinstance(value, dict):
        return {str(k): summarize_value(str(k), v) for k, v in value.items() if k != "array"}
    return f"<{type(value).__name__}>"


def disable_audio_decoding(dataset: Any) -> Any:
    """Disable HF's automatic Audio decoding while inspecting metadata.

    This avoids loading TorchCodec/FFmpeg DLLs just to inspect transcript and
    speaker fields. Actual audio decoding is a separate pipeline stage.
    """
    # Current Hugging Face streaming IterableDataset API supports decode(False).
    decode = getattr(dataset, "decode", None)
    if callable(decode):
        try:
            return decode(False)
        except (TypeError, AttributeError, NotImplementedError):
            # Older `datasets` versions may need Audio(decode=False) per column.
            pass

    features = getattr(dataset, "features", None)
    cast_column = getattr(dataset, "cast_column", None)
    if features and callable(cast_column):
        try:
            from datasets import Audio  # type: ignore[import-not-found]
            for name, feature in features.items():
                if feature.__class__.__name__ == "Audio":
                    dataset = dataset.cast_column(name, Audio(decode=False))
            return dataset
        except (ImportError, TypeError, AttributeError, ValueError):
            pass
    raise RuntimeError(
        "Could not disable automatic audio decoding. Upgrade Hugging Face datasets with "
        "`python -m pip install -U datasets` and retry. This metadata inspector does not "
        "need TorchCodec or FFmpeg audio decoding."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a few metadata/audio fields without downloading the full dataset.")
    parser.add_argument("--dataset", default="ai4bharat/IndicVoices")
    parser.add_argument("--config", default="hindi", help="Hugging Face dataset configuration, usually a language name")
    parser.add_argument("--split", default="train")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    if args.samples < 1 or args.samples > 20:
        parser.error("--samples must be between 1 and 20 for this inspection helper")
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        print("Missing optional dependency. Install it with: python -m pip install datasets", file=sys.stderr)
        return 2

    print(f"Dataset: {args.dataset}\nConfig: {args.config}\nSplit: {args.split}\nStreaming: True")
    try:
        dataset = load_dataset(args.dataset, args.config, split=args.split, streaming=True, token=True)
        print("Feature schema:")
        print(dataset.features)
        # This script only inspects metadata. Decoding Audio objects invokes TorchCodec,
        # which can fail on Windows if its native DLLs/FFmpeg dependencies are absent or
        # incompatible. Explicitly disable decoding before requesting any rows.
        dataset = disable_audio_decoding(dataset)
        print("Audio decoding: disabled (metadata-only inspection)")
        found = 0
        for index, row in enumerate(dataset):
            if found >= args.samples:
                break
            safe_row = {str(k): summarize_value(str(k), v) for k, v in row.items()}
            print(f"\n--- sample {found + 1} (stream index {index}) ---")
            print(json.dumps(safe_row, ensure_ascii=False, indent=2, default=str))
            found += 1
        print(f"\nSamples inspected: {found}")
        if found == 0:
            print("No rows returned. Check configuration and split names in the current dataset card.", file=sys.stderr)
            return 1
    except Exception as exc:  # surface common gated-access/configuration issues clearly
        print(f"Could not inspect dataset: {type(exc).__name__}: {exc}", file=sys.stderr)
        message = str(exc).lower()
        if "server disconnected" in message or "connection" in message or "timeout" in message:
            print("The Hugging Face request may have been interrupted. Retry once; if it persists, check network/proxy access and repository permissions.", file=sys.stderr)
        print("Also confirm that you accepted the dataset's access conditions, authenticated with `hf auth login`, and selected a valid config/split.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
