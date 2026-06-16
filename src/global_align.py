"""Village-wide drift estimation from boundaries + imagery (no truth leakage)."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
from shapely.affinity import translate
from shapely.geometry.base import BaseGeometry

from bhume.geo import open_imagery, patch_for_plot
from bhume.io import Village
from src.edges import (
    edge_overlap_score,
    fused_edge_map,
    polygon_boundary_band,
    rasterize_polygon,
    read_boundaries_window,
)
from src.utm import utm_epsg


@dataclass
class GlobalShift:
    dx_m: float
    dy_m: float
    n_samples: int
    median_peak: float


def _stratified_sample(plots: gpd.GeoDataFrame, n: int, seed: int = 42) -> list[str]:
    gdf = plots.copy()
    utm = utm_epsg(gdf.geometry.iloc[0])
    gdf = gdf.to_crs(utm)
    minx, miny, maxx, maxy = gdf.total_bounds
    cols, rows = 8, 8
    xstep = (maxx - minx) / cols or 1
    ystep = (maxy - miny) / rows or 1
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for i in range(cols):
        for j in range(rows):
            cell = gdf[
                (gdf.geometry.centroid.x >= minx + i * xstep)
                & (gdf.geometry.centroid.x < minx + (i + 1) * xstep)
                & (gdf.geometry.centroid.y >= miny + j * ystep)
                & (gdf.geometry.centroid.y < miny + (j + 1) * ystep)
            ]
            if len(cell):
                picked.append(str(rng.choice(cell.index.to_numpy())))
    if len(picked) < n:
        rest = [p for p in plots.index if p not in picked]
        extra = rng.choice(rest, size=min(n - len(picked), len(rest)), replace=False)
        picked.extend(str(x) for x in extra)
    return picked[:n]


def _pixel_size_m(transform) -> float:
    return abs(transform.a)


def _roll_to_meters(dx_px: int, dy_px: int, px: float) -> tuple[float, float]:
    """Map image-roll offsets to UTM metre translation."""
    return dx_px * px, -dy_px * px


def _search_shift_roll(
    band: np.ndarray,
    edge_map: np.ndarray,
    px: float,
    search_m: float,
    step_m: float,
) -> tuple[float, float, float]:
    max_px = int(search_m / px)
    step_px = max(1, int(step_m / px))
    offsets = range(-max_px, max_px + 1, step_px)
    base = edge_overlap_score(band.astype(np.uint8), edge_map)
    best_score, best_dx, best_dy = base, 0.0, 0.0
    band_f = band.astype(np.float32)

    for dy_px in offsets:
        for dx_px in offsets:
            shifted = np.roll(np.roll(band_f, dy_px, axis=0), dx_px, axis=1)
            score = edge_overlap_score(shifted.astype(np.uint8), edge_map)
            if score > best_score:
                dx_m, dy_m = _roll_to_meters(dx_px, dy_px, px)
                best_score, best_dx, best_dy = score, dx_m, dy_m

    return best_dx, best_dy, best_score


def estimate_shift_for_plot(
    geom_4326: BaseGeometry,
    village: Village,
    imagery_src,
    boundaries_src,
    *,
    pad_m: float,
    search_m: float,
    step_m: float,
) -> tuple[float, float, float] | None:
    patch = patch_for_plot(imagery_src, geom_4326, pad_m=pad_m)
    px = _pixel_size_m(patch.transform)
    if px <= 0:
        return None

    h, w = patch.image.shape[:2]
    bnd = read_boundaries_window(boundaries_src, patch.bounds, (h, w)) if boundaries_src else None
    edge_map = fused_edge_map(patch.image, bnd)
    if edge_map.mean() < 0.05:
        return None

    mask = rasterize_polygon(geom_4326, patch.transform, (h, w), patch.crs)
    band = polygon_boundary_band(mask, band_px=3)
    if band.sum() < 5:
        return None

    dx, dy, peak = _search_shift_roll(band, edge_map, px, search_m, step_m)
    if peak < 0.12:
        return None
    return dx, dy, peak


def estimate_global_shift(village: Village, n_samples: int = 120) -> GlobalShift:
    plots = village.plots
    sample = _stratified_sample(plots, n_samples)

    if "malatavadi" in village.slug:
        pad_m, search_m, step_m = 30.0, 40.0, 4.0
    else:
        pad_m, search_m, step_m = 50.0, 60.0, 5.0

    dxs, dys, peaks = [], [], []
    with open_imagery(village.imagery_path) as img_src:
        bnd_ctx = rasterio.open(village.boundaries_path) if village.boundaries_path else None
        try:
            for pn in sample:
                geom_4326 = plots.loc[pn, "geometry"]
                if geom_4326.is_empty:
                    continue
                res = estimate_shift_for_plot(
                    geom_4326,
                    village,
                    img_src,
                    bnd_ctx,
                    pad_m=pad_m,
                    search_m=search_m,
                    step_m=step_m,
                )
                if res is None:
                    continue
                dx, dy, peak = res
                dxs.append(dx)
                dys.append(dy)
                peaks.append(peak)
        finally:
            if bnd_ctx is not None:
                bnd_ctx.close()

    if not dxs:
        return GlobalShift(0.0, 0.0, 0, 0.0)

    arr_dx, arr_dy, arr_p = np.array(dxs), np.array(dys), np.array(peaks)
    cutoff = np.percentile(arr_p, 35)
    good = arr_p >= cutoff
    return GlobalShift(
        float(np.median(arr_dx[good])),
        float(np.median(arr_dy[good])),
        int(good.sum()),
        float(np.median(arr_p[good])),
    )


def apply_shift(geom_utm: BaseGeometry, shift: GlobalShift) -> BaseGeometry:
    return translate(geom_utm, xoff=shift.dx_m, yoff=shift.dy_m)
