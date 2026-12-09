#!/usr/bin/env python3
"""Generates samples/sintetico.gguf — the minimal synthetic GGUF used in tests.

Usage: python3 make_sample.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tests"))

from synthetic import build_synthetic_gguf  # noqa: E402

if __name__ == "__main__":
    out = build_synthetic_gguf(HERE / "samples" / "sintetico.gguf")
    print(f"Generated: {out} ({out.stat().st_size} bytes)")
