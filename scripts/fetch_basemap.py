#!/usr/bin/env python3
"""Build the offline dark basemap from Natural Earth.

Why not raster tiles: every public tile server worth using (OSM standard,
Carto, Stadia) prohibits or rate-limits bulk downloading, and caching a few
hundred of their tiles to ship in a repo is not something their terms allow.
Natural Earth is public domain (CC0), so clipping it and vendoring the result
is unambiguously fine -- and a vector basemap restyles to the dark operational
palette without fighting a baked-in raster.

Follows the ingest contract from CLAUDE.md: fetch once, cache to disk, replay
from cache thereafter. After the first run this works with no network.

Writes web/public/basemap/*.geojson, clipped to the study area plus a margin.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "naturalearth"
OUT = ROOT / "web" / "public" / "basemap"

BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"

# Study area (85.0-86.5E, 22.0-23.2N) plus room to pan.
BBOX = (84.3, 21.3, 87.2, 23.9)

LAYERS = {
    "admin1_lines": "ne_10m_admin_1_states_provinces_lines.geojson",
    "admin0_lines": "ne_10m_admin_0_boundary_lines_land.geojson",
    "rivers": "ne_10m_rivers_lake_centerlines.geojson",
    "lakes": "ne_10m_lakes.geojson",
    "urban": "ne_10m_urban_areas.geojson",
    "places": "ne_10m_populated_places_simple.geojson",
    "roads": "ne_10m_roads.geojson",
}

# Keep the payload small: only the properties the map actually renders.
KEEP_PROPS = ("name", "NAME", "name_en", "featurecla", "scalerank", "type",
              "adm0name", "pop_max", "adm1name")


def fetch(filename: str) -> Optional[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    local = CACHE / filename
    if local.exists():
        print("  cached  %s (%.1f MB)" % (filename, local.stat().st_size / 1e6))
        return json.loads(local.read_text())
    url = BASE + filename
    print("  fetching %s ..." % filename, end="", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            raw = r.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(" FAILED (%s)" % exc)
        return None
    local.write_bytes(raw)
    print(" %.1f MB" % (len(raw) / 1e6))
    return json.loads(raw)


def in_bbox(lon: float, lat: float, b=BBOX) -> bool:
    return b[0] <= lon <= b[2] and b[1] <= lat <= b[3]


def clip_line(coords: List[List[float]], b=BBOX) -> List[List[List[float]]]:
    """Split a line into the runs that fall inside the box.

    One vertex of slack is kept on each side of a crossing so segments reach
    the edge instead of stopping short of it.
    """
    runs, cur = [], []
    for i, pt in enumerate(coords):
        inside = in_bbox(pt[0], pt[1], b)
        neighbour_inside = (
            (i > 0 and in_bbox(coords[i - 1][0], coords[i - 1][1], b))
            or (i + 1 < len(coords) and in_bbox(coords[i + 1][0], coords[i + 1][1], b)))
        if inside or neighbour_inside:
            cur.append([round(pt[0], 5), round(pt[1], 5)])
        elif cur:
            if len(cur) > 1:
                runs.append(cur)
            cur = []
    if len(cur) > 1:
        runs.append(cur)
    return runs


def ring_intersects(ring: List[List[float]], b=BBOX) -> bool:
    lons = [p[0] for p in ring]
    lats = [p[1] for p in ring]
    return not (max(lons) < b[0] or min(lons) > b[2]
                or max(lats) < b[1] or min(lats) > b[3])


def slim(props: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k in KEEP_PROPS:
        if k in props and props[k] not in (None, ""):
            out[k.lower()] = props[k]
    return out


def clip_feature(feat: dict) -> List[dict]:
    g = feat.get("geometry") or {}
    t, c = g.get("type"), g.get("coordinates")
    if not t or c is None:
        return []
    props = slim(feat.get("properties") or {})

    if t == "Point":
        return [{"type": "Feature", "properties": props,
                 "geometry": {"type": "Point",
                              "coordinates": [round(c[0], 5), round(c[1], 5)]}}] \
            if in_bbox(c[0], c[1]) else []

    if t in ("LineString", "MultiLineString"):
        lines = [c] if t == "LineString" else c
        runs = [r for line in lines for r in clip_line(line)]
        return [{"type": "Feature", "properties": props,
                 "geometry": {"type": "MultiLineString", "coordinates": runs}}] if runs else []

    if t in ("Polygon", "MultiPolygon"):
        polys = [c] if t == "Polygon" else c
        keep = [p for p in polys if p and ring_intersects(p[0])]
        if not keep:
            return []
        keep = [[[[round(x, 5), round(y, 5)] for x, y in ring] for ring in poly]
                for poly in keep]
        return [{"type": "Feature", "properties": props,
                 "geometry": {"type": "MultiPolygon", "coordinates": keep}}]
    return []


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Building offline basemap from Natural Earth (public domain, CC0)")
    print("Clip box: %.1fE %.1fN -> %.1fE %.1fN\n" % BBOX)

    summary, failed = [], []
    for name, filename in LAYERS.items():
        fc = fetch(filename)
        if fc is None:
            failed.append(name)
            continue
        feats = [f2 for f in fc.get("features", []) for f2 in clip_feature(f)]
        path = OUT / ("%s.geojson" % name)
        path.write_text(json.dumps(
            {"type": "FeatureCollection",
             "attribution": "Natural Earth, public domain (naturalearthdata.com)",
             "features": feats}, separators=(",", ":")))
        summary.append((name, len(fc.get("features", [])), len(feats),
                        path.stat().st_size / 1024))

    (OUT / "ATTRIBUTION.txt").write_text(
        "Basemap vector data: Natural Earth (naturalearthdata.com).\n"
        "Public domain (CC0). Clipped to the PYROSCOPE study area by\n"
        "scripts/fetch_basemap.py. No tile server is contacted at runtime.\n")

    print("\n%-14s %10s %10s %10s" % ("layer", "source", "clipped", "KB"))
    print("-" * 48)
    for name, src, kept, kb in summary:
        print("%-14s %10d %10d %10.1f" % (name, src, kept, kb))
    print("-" * 48)
    print("total %.1f KB -> %s" % (sum(s[3] for s in summary), OUT))
    if failed:
        print("\nFAILED (map will fall back to graticule only): %s" % ", ".join(failed),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
