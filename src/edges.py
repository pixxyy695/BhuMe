"""Fuse boundaries.tif hints with imagery edges."""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shp_transform

from bhume.geo import _to_imagery_crs


def _sobel_edges(gray: np.ndarray) -> np.ndarray:
    gx = ndimage.sobel(gray.astype(np.float32), axis=1)
    gy = ndimage.sobel(gray.astype(np.float32), axis=0)
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = mag / mag.max()
    return (mag > 0.25).astype(np.uint8)


def geom_to_imagery(geom_4326: BaseGeometry, imagery_crs) -> BaseGeometry:
    tf = _to_imagery_crs(type("Src", (), {"crs": imagery_crs})())
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)


def read_boundaries_window(
    src_bnd,
    bounds: tuple[float, float, float, float],
    out_shape: tuple[int, int],
) -> np.ndarray:
    left, bottom, right, top = bounds
    window = from_bounds(left, bottom, right, top, transform=src_bnd.transform)
    band = src_bnd.read(
        1, window=window, out_shape=out_shape, resampling=rasterio.enums.Resampling.bilinear
    )
    return (band > 0).astype(np.uint8)


def fused_edge_map(
    rgb: np.ndarray,
    boundaries: np.ndarray | None,
    *,
    boundary_weight: float = 0.6,
) -> np.ndarray:
    green = rgb[:, :, 1].astype(np.float32)
    img_edges = _sobel_edges(green)
    if boundaries is not None and boundaries.shape == img_edges.shape:
        fused = boundary_weight * boundaries.astype(np.float32) + (1 - boundary_weight) * img_edges
        return np.clip(fused, 0, 1)
    return img_edges.astype(np.float32)


def rasterize_polygon(
    geom_4326: BaseGeometry,
    transform,
    shape: tuple[int, int],
    imagery_crs,
) -> np.ndarray:
    g = geom_to_imagery(geom_4326, imagery_crs)
    return ~geometry_mask([g.__geo_interface__], out_shape=shape, transform=transform, invert=False)


def polygon_boundary_band(mask: np.ndarray, band_px: int = 3) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, iterations=1)
    boundary = mask & ~eroded
    if band_px > 1:
        boundary = ndimage.binary_dilation(boundary, iterations=band_px)
    return boundary.astype(np.uint8)


def boundary_coverage_score(boundary_band: np.ndarray, edge_map: np.ndarray, threshold: float = 0.2) -> float:
    if boundary_band.sum() == 0:
        return 0.0
    hits = (boundary_band > 0) & (edge_map >= threshold)
    return float(hits.sum() / boundary_band.sum())


def edge_overlap_score(boundary_band: np.ndarray, edge_map: np.ndarray, threshold: float = 0.2) -> float:
    """IoU-like overlap between dilated polygon boundary and strong edges."""
    strong = edge_map >= threshold
    if boundary_band.sum() == 0:
        return 0.0
    inter = (boundary_band > 0) & strong
    union = (boundary_band > 0) | strong
    return float(inter.sum() / union.sum()) if union.sum() > 0 else 0.0
