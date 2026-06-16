#!/usr/bin/env python3
"""Explore sample patches across both villages."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bhume import load, patch_for_plot  # noqa: E402
from bhume.geo import open_imagery  # noqa: E402

OUT = ROOT / "debug_output" / "explore"


def explore(village_dir: Path, n: int = 10) -> None:
    village = load(village_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    indices = rng.choice(list(village.plots.index), size=min(n, len(village.plots)), replace=False)

    with open_imagery(village.imagery_path) as src:
        for pn in indices:
            patch = patch_for_plot(src, village.plot(str(pn)), pad_m=40)
            img = Image.fromarray(patch.image)
            safe_pn = str(pn).replace("/", "_")
            img.save(OUT / f"{village.slug}_{safe_pn}.png")
    print(f"Saved {len(indices)} patches to {OUT}")


def main() -> None:
    for slug in [
        "data/34855_vadnerbhairav_chandavad_nashik",
        "data/12429_malatavadi_chandgad_kolhapur",
    ]:
        explore(ROOT / slug, n=10)


if __name__ == "__main__":
    main()
