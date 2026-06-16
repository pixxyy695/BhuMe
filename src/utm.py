"""UTM projection helpers."""

from __future__ import annotations

from shapely.geometry.base import BaseGeometry


def utm_epsg(geom: BaseGeometry) -> str:
    lon = geom.centroid.x
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{32600 + zone}"
