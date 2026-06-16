#!/usr/bin/env python3
"""Save debug overlays for selected plots (official edges + imagery)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bhume import load, patch_for_plot  # noqa: E402
from bhume.geo import open_imagery  # noqa: E402
from src.edges import (  # noqa: E402
    fused_edge_map,
    polygon_boundary_band,
    rasterize_polygon,
    read_boundaries_window,
)

OUT = ROOT / "debug_output"


def save_plot(village_dir: Path, plot_number: str) -> Path:
    village = load(village_dir)
    geom = village.plot(plot_number)
    OUT.mkdir(exist_ok=True)

    with open_imagery(village.imagery_path) as img_src:
        patch = patch_for_plot(img_src, geom, pad_m=40)
        h, w = patch.image.shape[:2]
        bnd = None
        if village.boundaries_path:
            with rasterio.open(village.boundaries_path) as bsrc:
                bnd = read_boundaries_window(bsrc, patch.bounds, (h, w))
        edge_map = fused_edge_map(patch.image, bnd)
        mask = rasterize_polygon(geom, patch.transform, (h, w), patch.crs)
        band = polygon_boundary_band(mask, band_px=3)

    rgb = patch.image.copy()
    rgb[band > 0] = [255, 64, 64]
    edge_rgb = np.stack([edge_map * 255] * 3, axis=-1).astype(np.uint8)

    panel = np.concatenate([patch.image, edge_rgb, rgb], axis=1)
    safe_pn = str(plot_number).replace("/", "_")
    out = OUT / f"{village.slug}_{safe_pn}.png"
    Image.fromarray(panel).save(out)
    return out


def main() -> None:
    village_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/34855_vadnerbhairav_chandavad_nashik"
    plots = sys.argv[2:] if len(sys.argv) > 2 else ["1", "1145", "100", "500"]
    for pn in plots:
        path = save_plot(village_dir, pn)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
