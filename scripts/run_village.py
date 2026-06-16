#!/usr/bin/env python3
"""Run boundary correction pipeline on a village bundle."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bhume import load, score  # noqa: E402
from src.pipeline import run_village  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        village_dir = ROOT / "data/34855_vadnerbhairav_chandavad_nashik"
    else:
        village_dir = Path(sys.argv[1])
    max_correct = int(sys.argv[2]) if len(sys.argv) > 2 else None

    out = run_village(village_dir, max_correct=max_correct)
    print(f"Wrote {out}")

    village = load(village_dir)
    if village.example_truths is not None:
        print()
        print(score(out, village))


if __name__ == "__main__":
    main()
