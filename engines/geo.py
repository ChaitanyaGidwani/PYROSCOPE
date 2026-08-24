"""Geometry primitives shared by the three engines.

Deliberately dependency-free (numpy only). The production stack does this in
PostGIS; keeping the primitives in one module is what makes that swap a
configuration change rather than a rewrite -- same reasoning as keeping all
spatial SQL in one place.

All distances are metres, all coordinates are (lon, lat) in EPSG:4326.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

EARTH_R_M = 6371008.8
M_PER_DEG_LAT = 110540.0

Point = Tuple[float, float]


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R_M * math.asin(math.sqrt(min(1.0, a)))


def haversine_m_vec(lon: float, lat: float,
                    lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """One point against many. Used in the ST-DBSCAN neighbour scan."""
    p1 = math.radians(lat)
    p2 = np.radians(lats)
    a = (np.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * np.cos(p2) * np.sin(np.radians(lons - lon) / 2) ** 2)
    return 2 * EARTH_R_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def local_xy(lons, lats, lon0: float, lat0: float):
    """Equirectangular projection about a local origin.

    Valid to well under a metre over the tens of kilometres these engines ever
    span, and it keeps hull / polygon maths in a flat metric space.
    """
    k = 111320.0 * math.cos(math.radians(lat0))
    return (np.asarray(lons, dtype=float) - lon0) * k, \
           (np.asarray(lats, dtype=float) - lat0) * M_PER_DEG_LAT


def centroid(points: Sequence[Point]) -> Point:
    arr = np.asarray(points, dtype=float)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def convex_hull(points: Sequence[Point]) -> List[Point]:
    """Andrew's monotone chain, computed in local metres, returned as lon/lat.

    Returns a closed ring (first point repeated). Degenerate inputs (< 3 unique
    points) come back as the unique points themselves, unclosed -- callers must
    handle 1- and 2-point 'hulls', which is normal for a young cluster.
    """
    uniq = sorted({(round(float(x), 7), round(float(y), 7)) for x, y in points})
    if len(uniq) < 3:
        return [tuple(p) for p in uniq]

    lon0, lat0 = centroid(uniq)
    k = 111320.0 * math.cos(math.radians(lat0))
    proj = [((p[0] - lon0) * k, (p[1] - lat0) * M_PER_DEG_LAT) for p in uniq]
    order = sorted(range(len(proj)), key=lambda i: proj[i])

    def cross(o, a, b):
        return ((proj[a][0] - proj[o][0]) * (proj[b][1] - proj[o][1])
                - (proj[a][1] - proj[o][1]) * (proj[b][0] - proj[o][0]))

    lower: List[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(i)
    upper: List[int] = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(i)

    ring_idx = lower[:-1] + upper[:-1]
    if len(ring_idx) < 3:
        return [uniq[i] for i in dict.fromkeys(ring_idx)]
    ring = [uniq[i] for i in ring_idx]
    ring.append(ring[0])
    return ring


def _point_in_ring(x: float, y: float, xs: np.ndarray, ys: np.ndarray) -> bool:
    """Ray casting. `xs`/`ys` are the projected ring, closure optional."""
    inside = False
    n = len(xs)
    j = n - 1
    for i in range(n):
        if (ys[i] > y) != (ys[j] > y):
            xint = (xs[j] - xs[i]) * (y - ys[i]) / (ys[j] - ys[i] + 1e-12) + xs[i]
            if x < xint:
                inside = not inside
        j = i
    return inside


def _seg_dist(px, py, ax, ay, bx, by) -> float:
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 <= 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def distance_to_ring_m(lon: float, lat: float, ring: Sequence[Point]) -> float:
    """Distance from a point to a polygon ring. Zero if the point is inside.

    A 1-point ring degenerates to point distance, a 2-point ring to segment
    distance -- both are real cases for a cluster that has only just formed.
    """
    if not ring:
        return float("inf")
    pts = [tuple(p) for p in ring]
    if len(pts) == 1:
        return haversine_m(lon, lat, pts[0][0], pts[0][1])

    lon0, lat0 = centroid(pts)
    k = 111320.0 * math.cos(math.radians(lat0))
    xs = np.array([(p[0] - lon0) * k for p in pts])
    ys = np.array([(p[1] - lat0) * M_PER_DEG_LAT for p in pts])
    px, py = (lon - lon0) * k, (lat - lat0) * M_PER_DEG_LAT

    if len(pts) == 2:
        return _seg_dist(px, py, xs[0], ys[0], xs[1], ys[1])
    if _point_in_ring(px, py, xs, ys):
        return 0.0
    return min(_seg_dist(px, py, xs[i], ys[i], xs[i - 1], ys[i - 1])
               for i in range(len(pts)))


def distance_to_geojson_m(lon: float, lat: float, geom: Optional[dict]) -> float:
    """Distance to a GeoJSON Point or Polygon (outer ring only)."""
    if not geom:
        return float("inf")
    t = geom.get("type")
    if t == "Point":
        c = geom["coordinates"]
        return haversine_m(lon, lat, c[0], c[1])
    if t == "Polygon":
        return distance_to_ring_m(lon, lat, geom["coordinates"][0])
    if t == "MultiPolygon":
        return min(distance_to_ring_m(lon, lat, poly[0]) for poly in geom["coordinates"])
    return float("inf")


def ring_max_radius_m(ring: Sequence[Point], lon0: float, lat0: float) -> float:
    if not ring:
        return 0.0
    return max(haversine_m(lon0, lat0, p[0], p[1]) for p in ring)
