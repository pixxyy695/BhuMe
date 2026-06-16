"""Per-plot local refinement after global shift."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
from shapely.affinity import translate

from bhume.geo import patch_for_plot
from bhume.io import Village
from src.edges import (
    edge_overlap_score,
    fused_edge_map,
    polygon_boundary_band,
    rasterize_polygon,
    read_boundaries_window,
)
from src.global_align import GlobalShift, _pixel_size_m, _roll_to_meters, _search_shift_roll
from src.utm import utm_epsg


@dataclass
class AlignResult:
    geometry_4326: object
    dx_m: float
    dy_m: float
    total_dx_m: float
    total_dy_m: float
    peak_corr: float
    edge_score: float
    edge_improvement: float
    accepted: bool
    method_note: str


def align_plot(
    village: Village,
    geom_4326,
    global_shift: GlobalShift,
    imagery_src,
    boundaries_src,
) -> AlignResult | None:
    if "malatavadi" in village.slug:
        pad_m, search_m, step_m = 30.0, 15.0, 2.0
    else:
        pad_m, search_m, step_m = 50.0, 22.0, 3.0

    utm = utm_epsg(geom_4326)
    patch = patch_for_plot(imagery_src, geom_4326, pad_m=pad_m)
    px = _pixel_size_m(patch.transform)
    h, w = patch.image.shape[:2]
    bnd = read_boundaries_window(boundaries_src, patch.bounds, (h, w)) if boundaries_src else None
    edge_map = fused_edge_map(patch.image, bnd)

    mask = rasterize_polygon(geom_4326, patch.transform, (h, w), patch.crs)
    band = polygon_boundary_band(mask, band_px=3)
    official_score = edge_overlap_score(band, edge_map)

    # Roll-search around global shift: pre-shift band by global offset in pixel space
    g_dx_px = int(round(global_shift.dx_m / px))
    g_dy_px = int(round(-global_shift.dy_m / px))
    band_global = np.roll(np.roll(band.astype(np.float32), g_dy_px, 0), g_dx_px, 1)

    ldx, ldy, local_peak = _search_shift_roll(band_global, edge_map, px, search_m, step_m)
    total_dx = global_shift.dx_m + ldx
    total_dy = global_shift.dy_m + ldy
    best_score = local_peak

    geom_u = gpd.GeoSeries([geom_4326], crs="EPSG:4326").to_crs(utm).iloc[0]
    final_u = translate(geom_u, xoff=total_dx, yoff=total_dy)
    final_4326 = gpd.GeoSeries([final_u], crs=utm).to_crs("EPSG:4326").iloc[0]

    improvement = best_score - official_score
    min_improve = 0.012 if "malatavadi" in village.slug else 0.015
    accepted = improvement >= min_improve and best_score >= 0.10

    note = (
        f"shift dx={total_dx:.1f}m dy={total_dy:.1f}m "
        f"edge={best_score:.2f} imp={improvement:.2f}"
    )
    return AlignResult(
        geometry_4326=final_4326,
        dx_m=ldx,
        dy_m=ldy,
        total_dx_m=total_dx,
        total_dy_m=total_dy,
        peak_corr=best_score,
        edge_score=best_score,
        edge_improvement=improvement,
        accepted=accepted,
        method_note=note,
    )
