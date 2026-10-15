#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sarvam_parta.validator import validate_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Part A JSONL records and their WAV files.")
    parser.add_argument("manifest", nargs="?", default="manifests/part_a.jsonl")
    parser.add_argument("--root", default=".", help="Dataset root for resolving manifest audio paths (default: current directory)")
    parser.add_argument("--allow-empty", action="store_true", help="Allow a zero-record manifest during initial setup")
    args = parser.parse_args()

    manifest = Path(args.manifest).resolve()
    root = Path(args.root).resolve()
    if not manifest.is_file():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 2
    count, errors = validate_manifest(manifest, root, allow_empty=args.allow_empty)
    print(f"Records inspected: {count}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"FAILED: {len(errors)} error(s)", file=sys.stderr)
        return 1
    print("PASS: manifest structure and referenced WAV files satisfy the implemented checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
