#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from sarvam_parta.hours import audit_hours  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate unique source hours represented in Part A JSONL.")
    parser.add_argument("manifest", nargs="?", default="manifests/part_a.jsonl")
    args = parser.parse_args()
    manifest = Path(args.manifest).resolve()
    if not manifest.is_file():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 2
    try:
        report = audit_hours(manifest)
    except Exception as exc:  # Keep CLI errors readable; detailed trace can be run directly in Python.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["combined_hours_estimate"] > 200:
        print("WARNING: estimated hours exceed the 200-hour cap", file=sys.stderr)
        return 1
    if report["synthetic_partial_source_files_manual_review"]:
        print("WARNING: partial synthetic sources need manual full-file hour accounting", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
