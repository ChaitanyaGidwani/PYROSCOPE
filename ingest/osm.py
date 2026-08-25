"""OpenStreetMap adapter — the real industrial site registry.

Runs the Overpass queries the team specified and turns them into the same
SiteRecord shape Engine A produces, so a real site and a discovered one are
interchangeable everywhere downstream.

Contract, as elsewhere in this package: fetch once, cache to
``data/cache/osm/``, replay from cache thereafter. No key required.

Tag -> PYROSCOPE class mapping is deliberately explicit rather than clever.
OSM tagging in this region is uneven: a brick kiln may be `man_made=chimney`,
`industrial=brickyard`, or an unnamed `landuse=industrial` polygon, and
pretending otherwise would silently drop half the registry.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "osm"
ENDPOINTS = ("https://overpass-api.de/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter")

# The queries from Queries_for_OSM_data.docx, plus the class each maps to.
QUERIES: Tuple[Tuple[str, str, str], ...] = (
    ("man_made", "flare", "flare"),
    ("landuse", "quarry", "mine"),
    ("man_made", "chimney", "kiln"),
    ("power", "plant", "smelter"),
    ("landuse", "industrial", "smelter"),
    ("landuse", "landfill", "landfill"),
)

# A steel works and a telephone exchange are both `landuse=industrial`. Names
# are the only signal OSM gives us to tell them apart, so heavy-industry
# keywords promote a polygon to `smelter`; everything else stays generic.
HEAVY_INDUSTRY = ("steel", "smelter", "sponge", "iron", "alloy", "foundry",
                  "furnace", "coke", "cement", "power", "thermal", "refinery",
                  "aluminium", "aluminum", "metal", "tube", "pellet")


def _post(url: str, query: str, timeout: int = 240) -> Optional[dict]:
    req = urllib.request.Request(
        url, data=urllib.parse.urlencode({"data": query}).encode(),
        headers={"User-Agent": "PYROSCOPE/0.1 (SIH 2026 academic prototype)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError,
            TimeoutError, ValueError):
        return None


def fetch(bbox: Tuple[float, float, float, float], refresh: bool = False,
          polite_delay: float = 3.0, progress: bool = True) -> List[dict]:
    """Run every query for `bbox` (west, south, east, north). Returns raw elements.

    Overpass is a shared free service; the delay between queries is not
    optional politeness, it is what keeps the endpoint answering.
    """
    w, s, e, n = bbox
    slug = "%.3f_%.3f_%.3f_%.3f" % bbox
    out: List[dict] = []
    for key, value, cls in QUERIES:
        path = CACHE / slug / f"{key}={value}.json"
        if path.exists() and not refresh:
            data = json.loads(path.read_text())
        else:
            q = (f'[out:json][timeout:180];nwr["{key}"="{value}"]({s},{w},{n},{e});'
                 f'out center tags;')
            data = None
            for ep in ENDPOINTS:
                data = _post(ep, q)
                if data is not None:
                    break
                time.sleep(polite_delay)
            if data is None:
                if progress:
                    print(f"    {key}={value}: unreachable, skipped")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
            time.sleep(polite_delay)

        els = data.get("elements", [])
        for el in els:
            el["_class"] = cls
            el["_query"] = f"{key}={value}"
        out.extend(els)
        if progress:
            print(f"    {key}={value:12} {len(els):5d} elements")
    return out


def _centroid(el: dict) -> Optional[Tuple[float, float]]:
    if "center" in el:
        return el["center"]["lon"], el["center"]["lat"]
    if el.get("type") == "node" and "lon" in el:
        return el["lon"], el["lat"]
    return None


def classify(el: dict) -> str:
    """Refine the query's default class using the element's own tags."""
    tags = el.get("tags", {})
    cls = el.get("_class", "unclassified")
    name = (tags.get("name") or "").lower()

    if tags.get("industrial") in ("brickyard", "brick_kiln") or tags.get("product") == "bricks":
        return "kiln"
    if tags.get("man_made") == "flare":
        return "flare"
    if tags.get("landuse") == "quarry" or tags.get("man_made") == "mineshaft":
        return "mine"
    if cls == "smelter" and not any(k in name for k in HEAVY_INDUSTRY):
        # An unnamed or light-industry polygon is not a smelter. Calling it one
        # would hand Engine C a baseline for a site that emits nothing.
        return "industrial"
    return cls


def to_registry_geojson(elements: Sequence[dict],
                        bbox: Tuple[float, float, float, float],
                        min_per_class: int = 0) -> dict:
    """Convert raw Overpass elements into the site-registry GeoJSON the engines
    already read — same properties as the synthetic `osm_sites.geojson`, with
    `data_source: OSM` instead of `SYNTHETIC`."""
    feats: List[dict] = []
    seen = set()
    for el in elements:
        c = _centroid(el)
        if c is None:
            continue
        lon, lat = c
        if not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            continue
        osm_id = f"{el.get('type', 'node')}/{el.get('id')}"
        if osm_id in seen:
            continue
        seen.add(osm_id)

        tags = el.get("tags", {})
        cls = classify(el)
        feats.append({
            "type": "Feature",
            "id": osm_id,
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "properties": {
                "site_id": None,               # assigned below, stable by position
                "name": tags.get("name") or tags.get("operator") or "",
                "site_class": cls,
                "centroid_lon": round(lon, 6),
                "centroid_lat": round(lat, 6),
                "registry_status": "known",
                "osm_id": osm_id,
                "osm_query": el.get("_query"),
                "data_source": "OSM",
                **{k: v for k, v in tags.items()
                   if k in ("man_made", "landuse", "power", "industrial", "product",
                            "operator", "resource", "plant:source")},
            },
        })

    # Stable, human-readable ids: class prefix + south-to-north ordering, so a
    # re-fetch does not renumber the whole registry.
    prefix = {"flare": "FL", "kiln": "BK", "mine": "MN", "smelter": "ST",
              "industrial": "IN", "landfill": "LF", "unclassified": "UN"}
    feats.sort(key=lambda f: (f["properties"]["site_class"],
                              f["properties"]["centroid_lat"],
                              f["properties"]["centroid_lon"]))
    counters: Dict[str, int] = {}
    for f in feats:
        cls = f["properties"]["site_class"]
        p = prefix.get(cls, "UN")
        counters[p] = counters.get(p, 0) + 1
        sid = f"{p}{counters[p]:03d}"
        f["properties"]["site_id"] = sid
        f["id"] = sid

    return {
        "type": "FeatureCollection",
        "name": "pyroscope_osm_sites_real",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3/CRS84"}},
        "metadata": {
            "data_source": "OSM",
            "attribution": "© OpenStreetMap contributors, ODbL",
            "note": "Real industrial infrastructure fetched from the Overpass API.",
            "bbox": list(bbox),
            "site_count": len(feats),
            "by_class": {c: sum(1 for f in feats if f["properties"]["site_class"] == c)
                         for c in sorted({f["properties"]["site_class"] for f in feats})},
        },
        "features": feats,
    }
