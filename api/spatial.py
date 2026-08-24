"""Every spatial query in the system, in one module.

CLAUDE.md requires this: all spatial SQL lives here so the demo-night
SQLite/GeoPackage store can be repointed at PostgreSQL + PostGIS without any
other file changing. That portability is not a claim -- it is enforced by
construction. Each query is assembled from a single template plus a
backend-specific *predicate*, and both backends' predicates sit side by side
below. Porting means flipping `BACKEND` and swapping the driver; the SELECT
list, the joins, the ordering and the LIMIT are literally the same string.

What is genuinely lost by not running PostGIS tonight: a real spatial index
(GiST), true geodesic operators (`ST_DWithin` on geography), and server-side
geometry assembly. The bbox predicate here is a planar envelope test on
indexed lon/lat columns, which is exactly what `geom && ST_MakeEnvelope(...)`
does as its first pass anyway -- PostGIS then refines with the exact geometry.
For a 1.5 x 1.2 degree study area the difference is nil; at national scale it
would matter, which is why the production target is PostGIS.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

BACKEND = "sqlite"          # "sqlite" tonight, "postgis" in production

# ---------------------------------------------------------------------
# Backend-specific fragments. Everything else in this module is shared.
# ---------------------------------------------------------------------
BBOX_PREDICATE = {
    # Envelope test on the indexed lon/lat columns.
    "sqlite": "lon BETWEEN :min_lon AND :max_lon AND lat BETWEEN :min_lat AND :max_lat",
    # Index-assisted bbox overlap, then PostGIS refines on the exact geometry.
    "postgis": "geom && ST_MakeEnvelope(:min_lon, :min_lat, :max_lon, :max_lat, 4326)",
}
TIME_PREDICATE = {
    # Epoch seconds: SQLite has no native timestamp type.
    "sqlite": "epoch >= :t_from AND epoch < :t_to",
    "postgis": "acq_datetime >= :t_from AND acq_datetime < :t_to",
}
RADIUS_PREDICATE = {
    # Cheap planar pre-filter; the caller refines with haversine (engines/geo.py).
    "sqlite": ("lon BETWEEN :min_lon AND :max_lon AND lat BETWEEN :min_lat AND :max_lat"),
    # Geodesic, index-assisted, exact.
    "postgis": "ST_DWithin(geom::geography, ST_MakePoint(:lon, :lat)::geography, :radius_m)",
}

DETECTION_COLUMNS = ("id", "lat", "lon", "acq_datetime", "frp_mw", "brightness_ti4",
                     "brightness_ti5", "confidence", "satellite", "scan", "track",
                     "daynight")

SELECT_DETECTIONS = """
SELECT {cols}
  FROM detections
 WHERE {time_predicate}
   AND {bbox_predicate}
 ORDER BY {order_col} DESC
 LIMIT :limit
""".strip()

DDL = """
CREATE TABLE IF NOT EXISTS detections (
    id             TEXT PRIMARY KEY,
    lat            REAL NOT NULL,
    lon            REAL NOT NULL,
    acq_datetime   TEXT NOT NULL,
    epoch          REAL NOT NULL,
    frp_mw         REAL NOT NULL,
    brightness_ti4 REAL,
    brightness_ti5 REAL,
    confidence     TEXT,
    satellite      TEXT,
    scan           REAL,
    track          REAL,
    daynight       TEXT
);
CREATE INDEX IF NOT EXISTS idx_detections_epoch ON detections(epoch);
CREATE INDEX IF NOT EXISTS idx_detections_bbox  ON detections(lon, lat);
CREATE INDEX IF NOT EXISTS idx_detections_frp   ON detections(frp_mw);
"""

# The PostGIS DDL this ports to. Same columns, same indexes, plus a real
# geometry column and a GiST index in place of the composite lon/lat btree.
POSTGIS_DDL = """
CREATE TABLE detections (
    id             TEXT PRIMARY KEY,
    lat            DOUBLE PRECISION NOT NULL,
    lon            DOUBLE PRECISION NOT NULL,
    acq_datetime   TIMESTAMPTZ NOT NULL,
    frp_mw         DOUBLE PRECISION NOT NULL,
    brightness_ti4 DOUBLE PRECISION,
    brightness_ti5 DOUBLE PRECISION,
    confidence     TEXT,
    satellite      TEXT,
    scan           DOUBLE PRECISION,
    track          DOUBLE PRECISION,
    daynight       TEXT,
    geom           GEOMETRY(Point, 4326)
        GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(lon, lat), 4326)) STORED
);
CREATE INDEX ON detections USING GIST (geom);
CREATE INDEX ON detections (acq_datetime DESC);
-- TimescaleDB: SELECT create_hypertable('detections', 'acq_datetime');
"""

WORLD_BBOX = (-180.0, -90.0, 180.0, 90.0)


# ---------------------------------------------------------------------
def parse_bbox(raw: Optional[str]) -> Tuple[float, float, float, float]:
    """`minLon,minLat,maxLon,maxLat` -> tuple. Empty means the whole world."""
    if not raw:
        return WORLD_BBOX
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be 'minLon,minLat,maxLon,maxLat'")
    try:
        min_lon, min_lat, max_lon, max_lat = (float(p) for p in parts)
    except ValueError:
        raise ValueError("bbox values must be numbers")
    if min_lon > max_lon or min_lat > max_lat:
        raise ValueError("bbox min must be <= max on both axes")
    if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
        raise ValueError("longitude out of range")
    if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
        raise ValueError("latitude out of range")
    return min_lon, min_lat, max_lon, max_lat


def parse_time(raw: Optional[str], default: datetime) -> datetime:
    if not raw:
        return default
    txt = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        raise ValueError("timestamp must be ISO-8601, e.g. 2026-07-07T19:52:00Z")
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# ---------------------------------------------------------------------
class SpatialStore:
    """SQLite-backed detection store. Stands in for PostGIS + TimescaleDB.

    Held in memory: the whole demo dataset is ~4,300 rows, and a file-backed
    database would only add a staleness mode to a system that is rebuilt from
    CSV on every boot.
    """

    def __init__(self, backend: str = BACKEND):
        self.backend = backend
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(DDL)

    @classmethod
    def from_csv(cls, path: Path) -> "SpatialStore":
        store = cls()
        df = pd.read_csv(path)
        ts = pd.to_datetime(df["acq_datetime"], utc=True)
        df = df.assign(epoch=ts.astype("int64") / 1e9)
        store.conn.executemany(
            "INSERT OR REPLACE INTO detections "
            "(id, lat, lon, acq_datetime, epoch, frp_mw, brightness_ti4, brightness_ti5,"
            " confidence, satellite, scan, track, daynight) "
            "VALUES (:id,:lat,:lon,:acq_datetime,:epoch,:frp_mw,:brightness_ti4,"
            ":brightness_ti5,:confidence,:satellite,:scan,:track,:daynight)",
            df.to_dict("records"))
        store.conn.commit()
        return store

    # -- queries ------------------------------------------------------
    def query_detections(self, t_from: datetime, t_to: datetime,
                         bbox: Tuple[float, float, float, float] = WORLD_BBOX,
                         limit: int = 5000) -> List[Dict[str, Any]]:
        sql = SELECT_DETECTIONS.format(
            cols=", ".join(DETECTION_COLUMNS),
            time_predicate=TIME_PREDICATE[self.backend],
            bbox_predicate=BBOX_PREDICATE[self.backend],
            order_col="epoch" if self.backend == "sqlite" else "acq_datetime")
        params = {
            "t_from": t_from.timestamp() if self.backend == "sqlite" else t_from,
            "t_to": t_to.timestamp() if self.backend == "sqlite" else t_to,
            "min_lon": bbox[0], "min_lat": bbox[1],
            "max_lon": bbox[2], "max_lat": bbox[3],
            "limit": int(limit),
        }
        return [dict(r) for r in self.conn.execute(sql, params)]

    def count_detections(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) AS n FROM detections").fetchone()["n"])

    def time_bounds(self) -> Tuple[datetime, datetime]:
        row = self.conn.execute(
            "SELECT MIN(epoch) AS lo, MAX(epoch) AS hi FROM detections").fetchone()
        return (datetime.fromtimestamp(row["lo"], tz=timezone.utc),
                datetime.fromtimestamp(row["hi"], tz=timezone.utc))

    def explain(self) -> Dict[str, str]:
        """The SQL actually executed, and the PostGIS it ports to. Surfaced at
        /api/spatial/sql so the portability claim is inspectable, not asserted."""
        def build(backend):
            return SELECT_DETECTIONS.format(
                cols=", ".join(DETECTION_COLUMNS),
                time_predicate=TIME_PREDICATE[backend],
                bbox_predicate=BBOX_PREDICATE[backend],
                order_col="epoch" if backend == "sqlite" else "acq_datetime")
        return {"backend": self.backend,
                "detections_sqlite": build("sqlite"),
                "detections_postgis": build("postgis"),
                "radius_sqlite": RADIUS_PREDICATE["sqlite"],
                "radius_postgis": RADIUS_PREDICATE["postgis"],
                "ddl_sqlite": DDL.strip(),
                "ddl_postgis": POSTGIS_DDL.strip()}


# ---------------------------------------------------------------------
# GeoJSON assembly
#
# Served straight from the app: pg_tileserv / GeoServer would emit vector
# tiles here, which buys nothing at this row count. The client contract --
# "fetch features, render features" -- is unchanged either way.
# ---------------------------------------------------------------------
ANNOTATION_COLUMNS = ("site_id", "site_class", "outcome")


def detection_feature(row: Dict[str, Any]) -> Dict[str, Any]:
    props = {k: row[k] for k in DETECTION_COLUMNS if k not in ("lat", "lon")}
    props.update({k: row[k] for k in ANNOTATION_COLUMNS if k in row})
    return {"type": "Feature", "id": row["id"],
            "geometry": {"type": "Point", "coordinates": [row["lon"], row["lat"]]},
            "properties": props}


def detections_to_geojson(rows: Sequence[Dict[str, Any]], **meta) -> Dict[str, Any]:
    return {"type": "FeatureCollection",
            "features": [detection_feature(r) for r in rows],
            "metadata": {"data_source": "SYNTHETIC", "count": len(rows), **meta}}


def bbox_of(coords: Iterable[Tuple[float, float]]) -> Optional[List[float]]:
    pts = list(coords)
    if not pts:
        return None
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    return [min(lons), min(lats), max(lons), max(lats)]


def site_feature(site) -> Dict[str, Any]:
    """A registry site as GeoJSON.

    Discovered sites are drawn as their learned convex hull once there are
    enough points to make one; before that they are a point. Known sites keep
    their OSM footprint. Both carry the centroid separately so the client can
    label without recomputing.
    """
    props = site.to_dict()
    props["data_source"] = "SYNTHETIC"
    if site.source == "osm" and site.osm_geometry is not None:
        geom = site.osm_geometry
    elif len(site.hull) >= 4:
        geom = {"type": "Polygon", "coordinates": [[list(p) for p in site.hull]]}
    else:
        geom = {"type": "Point", "coordinates": [site.centroid_lon, site.centroid_lat]}
    return {"type": "Feature", "id": site.site_id, "geometry": geom, "properties": props}


def sites_to_geojson(sites, bbox: Tuple[float, float, float, float] = WORLD_BBOX,
                     classes: Optional[Sequence[str]] = None,
                     source: Optional[str] = None) -> Dict[str, Any]:
    """Filter and serialise registry sites.

    Ports to:
        SELECT site_id, site_class, ST_AsGeoJSON(geom) ...
          FROM sites
         WHERE geom && ST_MakeEnvelope(:min_lon,:min_lat,:max_lon,:max_lat,4326)
           AND (:classes IS NULL OR site_class = ANY(:classes))
    The registry lives in memory tonight because Engine A mutates it mid-replay;
    the predicate shape is the same either way.
    """
    feats = []
    for s in sites:
        if not (bbox[0] <= s.centroid_lon <= bbox[2] and bbox[1] <= s.centroid_lat <= bbox[3]):
            continue
        if classes and s.site_class not in classes:
            continue
        if source and s.source != source:
            continue
        feats.append(site_feature(s))
    return {"type": "FeatureCollection", "features": feats,
            "metadata": {"data_source": "SYNTHETIC", "count": len(feats),
                         "engine": "A/registry"}}
