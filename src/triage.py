"""Plot triage: skip, flag, or process."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import rasterio

from bhume.geo import open_imagery, patch_for_plot
from bhume.io import Village
from src.edges import (
    boundary_coverage_score,
    fused_edge_map,
    polygon_boundary_band,
    rasterize_polygon,
    read_boundaries_window,
)


class TriageAction(str, Enum):
    SKIP = "skip"
    FLAG = "flag"
    PROCESS = "process"


@dataclass
class TriageResult:
    action: TriageAction
    reason: str
    area_ratio: float | None = None
    placement_score: float | None = None
    weak_signal: bool = False


def recorded_total_sqm(row) -> float | None:
    recorded = row.get("recorded_area_sqm")
    pot_ha = row.get("pot_kharaba_ha")
    if recorded is None and (pot_ha is None or pot_ha == 0):
        return None
    total = float(recorded or 0)
    if pot_ha is not None:
        total += float(pot_ha) * 10_000
    return total if total > 0 else None


def area_ratio(row) -> float | None:
    total = recorded_total_sqm(row)
    if total is None:
        return None
    return float(row["map_area_sqm"]) / total


def village_params(slug: str) -> dict:
    if "malatavadi" in slug:
        return {"pad_m": 30.0, "already_placed_threshold": 0.55, "area_lo": 0.72, "area_hi": 1.38}
    return {"pad_m": 50.0, "already_placed_threshold": 0.50, "area_lo": 0.75, "area_hi": 1.35}


def measure_placement(
    village: Village,
    geom,
    *,
    pad_m: float,
    imagery_src,
    boundaries_src,
) -> tuple[float, float]:
    """Return (placement_score, weak_signal_fraction)."""
    patch = patch_for_plot(imagery_src, geom, pad_m=pad_m)
    rgb = patch.image
    h, w = rgb.shape[:2]
    # Downsample for fast triage on large villages
    max_dim = 96
    if max(h, w) > max_dim:
        step = max(1, max(h, w) // max_dim)
        rgb = rgb[::step, ::step]
        h, w = rgb.shape[:2]
    bnd = None
    if boundaries_src is not None:
        bnd_full = read_boundaries_window(boundaries_src, patch.bounds, (patch.image.shape[0], patch.image.shape[1]))
        bnd = bnd_full[:: max(1, bnd_full.shape[0] // h), :: max(1, bnd_full.shape[1] // w)][:h, :w]
    edge_map = fused_edge_map(rgb, bnd)
    mask_full = rasterize_polygon(geom, patch.transform, (patch.image.shape[0], patch.image.shape[1]), patch.crs)
    mask = mask_full[:: max(1, mask_full.shape[0] // h), :: max(1, mask_full.shape[1] // w)][:h, :w]
    band = polygon_boundary_band(mask, band_px=2)
    score = boundary_coverage_score(band, edge_map)
    weak = float(edge_map.mean() < 0.06)
    return score, weak


def triage_plot(
    village: Village,
    plot_number: str,
    row,
    *,
    imagery_src,
    boundaries_src,
    params: dict | None = None,
) -> TriageResult:
    params = params or village_params(village.slug)
    geom = row.geometry

    ar = area_ratio(row)
    if ar is not None and (ar < params["area_lo"] or ar > params["area_hi"]):
        return TriageResult(TriageAction.FLAG, f"area_ratio={ar:.2f}", area_ratio=ar)

    placement, weak = measure_placement(
        village, geom, pad_m=params["pad_m"], imagery_src=imagery_src, boundaries_src=boundaries_src
    )
    if placement >= params["already_placed_threshold"]:
        return TriageResult(
            TriageAction.SKIP,
            f"already_placed score={placement:.2f}",
            area_ratio=ar,
            placement_score=placement,
        )

    if weak > 0.5:
        return TriageResult(
            TriageAction.FLAG,
            "weak_boundary_signal",
            area_ratio=ar,
            placement_score=placement,
            weak_signal=True,
        )

    return TriageResult(
        TriageAction.PROCESS,
        "candidate",
        area_ratio=ar,
        placement_score=placement,
    )


def triage_village(village: Village, plot_numbers: list[str] | None = None) -> dict[str, TriageResult]:
    params = village_params(village.slug)
    results: dict[str, TriageResult] = {}
    pns = plot_numbers or list(village.plots.index)

    with open_imagery(village.imagery_path) as img_src:
        bnd_ctx = rasterio.open(village.boundaries_path) if village.boundaries_path else None
        try:
            for pn in pns:
                row = village.plots.loc[pn]
                results[pn] = triage_plot(
                    village,
                    pn,
                    row,
                    imagery_src=img_src,
                    boundaries_src=bnd_ctx,
                    params=params,
                )
        finally:
            if bnd_ctx is not None:
                bnd_ctx.close()
    return results
