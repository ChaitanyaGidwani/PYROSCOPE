"""Engine A -- REGISTRY.

ST-DBSCAN over (lat, lon, time) discovers coherent thermal sources that nobody
registered, and promotes them to first-class sites with a learned baseline.
Two detections are neighbours when they are within `eps_m` on the ground AND
within `eps_seconds` in time; the temporal predicate is what stops a quarry
blast in June and one in August from being welded into a single "site".

The module also holds the site registry itself: the known sites bootstrapped
from OSM tags, plus everything Engine A discovers at runtime, with the rolling
baselines Engine C reads.

Defaults follow CLAUDE.md: eps 375 m (the VIIRS pixel footprint), 48 h, minPts 5.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .geo import (convex_hull, distance_to_geojson_m, distance_to_ring_m,
                  haversine_m, haversine_m_vec)

# --- defaults (CLAUDE.md) -------------------------------------------------
EPS_SPATIAL_M = 375.0
EPS_TEMPORAL_S = 48 * 3600
MIN_PTS = 5

BASELINE_WINDOW = 300      # rolling FRP samples retained per site
CENTROID_WINDOW = 40       # recent positions defining the rolling centroid
HULL_REFRESH_EVERY = 25    # observations between convex-hull recomputes
RELABEL_EVERY = 15         # observations between class re-evaluations (discovered sites)

SITE_CLASSES = ("flare", "kiln", "mine", "smelter", "emergent_fire", "unclassified")


# =========================================================================
# ST-DBSCAN
# =========================================================================
def st_dbscan(lons: Sequence[float], lats: Sequence[float], times_s: Sequence[float],
              eps_m: float = EPS_SPATIAL_M, eps_seconds: float = EPS_TEMPORAL_S,
              min_pts: int = MIN_PTS) -> np.ndarray:
    """Spatio-temporal DBSCAN. Returns a label per input point, -1 for noise.

    `min_pts` counts the point itself, matching scikit-learn's `min_samples`.
    Neighbour search is windowed on the time axis first (points are sorted, so
    the window is two binary searches), then the haversine test is vectorised
    over that window -- which keeps this linear-ish instead of O(n^2).
    """
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    times_s = np.asarray(times_s, dtype=float)
    n = len(lons)
    if n == 0:
        return np.empty(0, dtype=int)

    order = np.argsort(times_s, kind="mergesort")
    lo_s, la_s, t_s = lons[order], lats[order], times_s[order]

    neigh: List[np.ndarray] = []
    for i in range(n):
        a = int(np.searchsorted(t_s, t_s[i] - eps_seconds, side="left"))
        b = int(np.searchsorted(t_s, t_s[i] + eps_seconds, side="right"))
        cand = np.arange(a, b)
        d = haversine_m_vec(lo_s[i], la_s[i], lo_s[cand], la_s[cand])
        neigh.append(cand[d <= eps_m])

    labels = np.full(n, -1, dtype=int)
    cid = 0
    for i in range(n):
        if labels[i] != -1 or len(neigh[i]) < min_pts:
            continue                      # not a core point (may still be border)
        labels[i] = cid
        queue = list(neigh[i])
        while queue:
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cid
                if len(neigh[j]) >= min_pts:   # core points propagate
                    queue.extend(neigh[j])
        cid += 1

    out = np.full(n, -1, dtype=int)
    out[order] = labels
    return out


# =========================================================================
# Cluster class labelling  (the Snorkel substitution)
# =========================================================================
# Deterministic labelling functions in place of Snorkel's generative label
# model. Same output shape -- a weighted vote per class -- with the weights
# fixed by hand instead of learned. A spreading footprint outvotes everything
# else because fixed infrastructure does not move.
LF_WEIGHTS = {"emergent_fire": 2.0, "kiln": 1.0, "mine": 1.0,
              "smelter": 1.0, "flare": 1.0}


def cluster_signature(frp: np.ndarray, times_s: np.ndarray, night: np.ndarray,
                      radii_m: np.ndarray) -> Dict[str, float]:
    med = float(np.median(frp))
    mad = float(np.median(np.abs(frp - med)))
    span_d = max((float(times_s.max() - times_s.min())) / 86400.0, 1e-6)
    n_days = len(np.unique((times_s // 86400).astype(int)))
    half = len(radii_m) // 2
    growth = (float(np.mean(radii_m[half:]) - np.mean(radii_m[:half]))
              if len(radii_m) >= 4 else 0.0)
    return {
        "n": int(len(frp)),
        "median_frp": med,
        "rel_mad": mad / med if med > 0 else 0.0,
        "night_fraction": float(np.mean(night)),
        "span_days": span_d,
        "duty_cycle": min(1.0, n_days / max(span_d, 1.0)),
        "radius_growth_m": growth,
    }


def label_cluster(sig: Dict[str, float]) -> Tuple[str, Dict[str, float]]:
    """Weighted vote of the labelling functions. Returns (class, votes)."""
    votes: Dict[str, float] = {c: 0.0 for c in LF_WEIGHTS}

    # LF1 -- hot, steady, near-continuous: a smelter runs like a factory.
    if sig["median_frp"] >= 25.0 and sig["rel_mad"] < 0.35 and sig["duty_cycle"] >= 0.5:
        votes["smelter"] += LF_WEIGHTS["smelter"]
    # LF2 -- moderate, steady, near-continuous: a flare stack.
    if 6.0 <= sig["median_frp"] < 25.0 and sig["rel_mad"] < 0.35 and sig["duty_cycle"] >= 0.5:
        votes["flare"] += LF_WEIGHTS["flare"]
    # LF3 -- night-biased and modest: kilns fire on the night draught.
    if sig["night_fraction"] >= 0.62 and 2.0 <= sig["median_frp"] <= 12.0:
        votes["kiln"] += LF_WEIGHTS["kiln"]
    # LF4 -- irregular and daytime: blasting, not a continuous process.
    if sig["rel_mad"] >= 0.45 and sig["night_fraction"] < 0.45:
        votes["mine"] += LF_WEIGHTS["mine"]
    # LF5 -- footprint is spreading: infrastructure does not do this.
    if sig["radius_growth_m"] > 80.0 and sig["duty_cycle"] >= 0.4 and sig["span_days"] >= 5:
        votes["emergent_fire"] += LF_WEIGHTS["emergent_fire"]

    best = max(votes.items(), key=lambda kv: kv[1])
    return (best[0] if best[1] > 0 else "unclassified"), votes


# =========================================================================
# Site records
# =========================================================================
@dataclass
class SiteRecord:
    site_id: str
    site_class: str
    centroid_lon: float
    centroid_lat: float
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    detection_count: int = 0
    baseline_frp_median: float = float("nan")
    baseline_frp_mad: float = float("nan")
    hull: List[Tuple[float, float]] = field(default_factory=list)
    source: str = "osm"                       # osm | discovered
    osm_geometry: Optional[dict] = None
    osm_tags: Dict[str, Any] = field(default_factory=dict)
    name: str = ""
    class_votes: Dict[str, float] = field(default_factory=dict)

    # rolling state (not serialised)
    _frp: deque = field(default_factory=lambda: deque(maxlen=BASELINE_WINDOW), repr=False)
    _pts: deque = field(default_factory=lambda: deque(maxlen=CENTROID_WINDOW), repr=False)
    _hull_pts: List[Tuple[float, float]] = field(default_factory=list, repr=False)
    _since_hull: int = field(default=0, repr=False)
    _hist: deque = field(default_factory=lambda: deque(maxlen=400), repr=False)
    _since_relabel: int = field(default=0, repr=False)

    # ---- geometry ----
    def distance_m(self, lon: float, lat: float) -> float:
        """Distance to the site as an *extent*, not a pin.

        A VIIRS pixel that lands anywhere on a 2 km quarry belongs to that
        quarry. So we take the closest of: the OSM footprint, the convex hull
        of everything we have already attributed to this site, and the
        centroid. Using the learned hull is what lets a site whose emissions
        wander -- a kiln cluster, a spreading pit -- stay one site.
        """
        d = haversine_m(lon, lat, self.centroid_lon, self.centroid_lat)
        if self.osm_geometry is not None:
            d = min(d, distance_to_geojson_m(lon, lat, self.osm_geometry))
        if len(self.hull) >= 2:
            d = min(d, distance_to_ring_m(lon, lat, self.hull))
        return d

    def rolling_centroid(self) -> Tuple[float, float]:
        if not self._pts:
            return self.centroid_lon, self.centroid_lat
        arr = np.asarray(self._pts, dtype=float)
        return float(arr[:, 0].mean()), float(arr[:, 1].mean())

    # ---- baseline ----
    def baseline(self) -> np.ndarray:
        return np.asarray(self._frp, dtype=float)

    def _refresh_baseline(self) -> None:
        if not self._frp:
            return
        arr = np.asarray(self._frp, dtype=float)
        med = float(np.median(arr))
        self.baseline_frp_median = med
        self.baseline_frp_mad = float(np.median(np.abs(arr - med)))

    def maybe_relabel(self, every: int = RELABEL_EVERY) -> bool:
        """Re-run the labelling functions on a discovered site as evidence grows.

        At the moment Engine A promotes a cluster it has perhaps six detections
        over 48 h, and a new fire is genuinely indistinguishable from a flare
        nobody had mapped. Rather than freeze that guess, the class is revised
        as the record fills out -- a spreading footprint is only visible once
        there is enough history to see it spread. Same labelling functions,
        more evidence.
        """
        if self.source != "discovered" or len(self._hist) < 20:
            return False
        self._since_relabel += 1
        if self._since_relabel < every:
            return False
        self._since_relabel = 0

        arr = np.asarray(self._hist, dtype=float)      # lon, lat, frp, t_s, night
        order = np.argsort(arr[:, 3])
        arr = arr[order]
        clon, clat = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        radii = np.array([haversine_m(clon, clat, x, y) for x, y in arr[:, :2]])
        sig = cluster_signature(arr[:, 2], arr[:, 3], arr[:, 4], radii)
        new_class, votes = label_cluster(sig)
        changed = new_class != self.site_class and new_class != "unclassified"
        if changed:
            self.site_class = new_class
            # The display name is derived from the class, so it has to move
            # with it -- a site relabelled "emergent fire" must stop calling
            # itself a flare everywhere it is rendered.
            self.name = "Discovered %s" % new_class.replace("_", " ")
        self.class_votes = votes
        self.centroid_lon, self.centroid_lat = clon, clat
        return changed

    def observe(self, lon: float, lat: float, frp: float, when: datetime,
                update_baseline: bool = True, night: bool = False) -> None:
        """Fold a detection into this site.

        `update_baseline=False` is how an anomalous detection is kept out of
        the very statistic it is being judged against. Without that guard a
        sustained event silently rewrites its own baseline and the z-score
        decays back under threshold while the site is still on fire.
        """
        self.detection_count += 1
        self.first_seen = when if self.first_seen is None else min(self.first_seen, when)
        self.last_seen = when if self.last_seen is None else max(self.last_seen, when)

        self._hist.append((lon, lat, float(frp), when.timestamp(), 1.0 if night else 0.0))
        self._hull_pts.append((lon, lat))
        self._since_hull += 1
        if self._since_hull >= HULL_REFRESH_EVERY or len(self.hull) < 3:
            self.hull = convex_hull(self._hull_pts)
            self._since_hull = 0

        if update_baseline:
            self._frp.append(float(frp))
            self._pts.append((lon, lat))
            self._refresh_baseline()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_id": self.site_id,
            "name": self.name,
            "site_class": self.site_class,
            "centroid": [round(self.centroid_lon, 6), round(self.centroid_lat, 6)],
            "hull": [[round(x, 6), round(y, 6)] for x, y in self.hull],
            "first_seen": self.first_seen.isoformat().replace("+00:00", "Z") if self.first_seen else None,
            "last_seen": self.last_seen.isoformat().replace("+00:00", "Z") if self.last_seen else None,
            "detection_count": self.detection_count,
            "baseline_frp_median": (None if math.isnan(self.baseline_frp_median)
                                    else round(self.baseline_frp_median, 3)),
            "baseline_frp_mad": (None if math.isnan(self.baseline_frp_mad)
                                 else round(self.baseline_frp_mad, 3)),
            "baseline_n": len(self._frp),
            "source": self.source,
            "class_votes": {k: v for k, v in self.class_votes.items() if v},
        }


# =========================================================================
# Registry
# =========================================================================
class SiteRegistry:
    """Known sites (from OSM) plus everything Engine A discovers at runtime."""

    def __init__(self, radius_m: float = EPS_SPATIAL_M):
        self.radius_m = radius_m
        self.sites: Dict[str, SiteRecord] = {}
        self._discovered = 0

    # ---- construction ----
    @classmethod
    def from_osm(cls, path: Path, radius_m: float = EPS_SPATIAL_M) -> "SiteRegistry":
        reg = cls(radius_m=radius_m)
        fc = json.loads(Path(path).read_text())
        for feat in fc["features"]:
            p = feat["properties"]
            reg.sites[p["site_id"]] = SiteRecord(
                site_id=p["site_id"],
                site_class=p["site_class"],
                centroid_lon=float(p["centroid_lon"]),
                centroid_lat=float(p["centroid_lat"]),
                source="osm",
                osm_geometry=feat["geometry"],
                osm_tags={k: v for k, v in p.items()
                          if k not in ("site_id", "site_class", "name",
                                       "centroid_lon", "centroid_lat")},
                name=p.get("name", ""),
            )
        return reg

    # ---- lookup ----
    def nearest(self, lon: float, lat: float,
                refine: int = 6) -> Tuple[Optional[SiteRecord], float]:
        """True nearest site by *extent* distance, plus that distance.

        Ranked by centroid distance first (cheap) and only then refined with
        the exact polygon/hull distance for the closest few. This must never
        short-circuit to None for a far-away detection: `dist_nearest_site_m`
        is a live classifier feature and "how isolated is this hotspot" is
        precisely the signal that a brand-new fire carries.
        """
        if not self.sites:
            return None, float("inf")
        ranked = sorted(self.sites.values(),
                        key=lambda s: haversine_m(lon, lat, s.centroid_lon, s.centroid_lat))
        best, best_d = None, float("inf")
        for s in ranked[:max(1, refine)]:
            d = s.distance_m(lon, lat)
            if d < best_d:
                best, best_d = s, d
        return best, best_d

    def match(self, lon: float, lat: float) -> Tuple[Optional[SiteRecord], float]:
        """Nearest site, but only if it is inside the association radius."""
        site, d = self.nearest(lon, lat)
        return (site, d) if site is not None and d <= self.radius_m else (None, d)

    # ---- growth ----
    def next_discovered_id(self) -> str:
        # The id deliberately carries no class: a discovered site's class is
        # provisional and gets revised as evidence accumulates.
        self._discovered += 1
        return "DSC%02d" % self._discovered

    def add_discovered(self, lon: float, lat: float, site_class: str,
                       hull: List[Tuple[float, float]],
                       votes: Optional[Dict[str, float]] = None) -> SiteRecord:
        rec = SiteRecord(
            site_id=self.next_discovered_id(),
            site_class=site_class,
            centroid_lon=lon, centroid_lat=lat,
            hull=hull, source="discovered",
            name="Discovered %s" % site_class.replace("_", " "),
            class_votes=votes or {},
        )
        rec._hull_pts = list(hull)
        self.sites[rec.site_id] = rec
        return rec

    def to_geojson(self) -> dict:
        feats = []
        for s in self.sites.values():
            if len(s.hull) >= 4:
                geom = {"type": "Polygon", "coordinates": [[list(p) for p in s.hull]]}
            else:
                geom = {"type": "Point", "coordinates": [s.centroid_lon, s.centroid_lat]}
            feats.append({"type": "Feature", "id": s.site_id,
                          "geometry": geom, "properties": s.to_dict()})
        return {"type": "FeatureCollection", "features": feats,
                "metadata": {"data_source": "SYNTHETIC", "engine": "A/registry"}}


# =========================================================================
# Online cluster formation (what the router calls)
# =========================================================================
class ClusterBuffer:
    """Holds detections that matched no known site, and answers one question:
    'is this new detection a core point yet?'

    Engine A in the flowchart runs per detection, so the router cannot afford a
    full batch re-clustering on every hotspot. This keeps a rolling buffer and
    applies the same neighbour predicate `st_dbscan` uses, which is what makes
    the streaming and batch paths agree.
    """

    def __init__(self, eps_m: float = EPS_SPATIAL_M,
                 eps_seconds: float = EPS_TEMPORAL_S, min_pts: int = MIN_PTS,
                 retain_seconds: float = 30 * 86400):
        self.eps_m = eps_m
        self.eps_seconds = eps_seconds
        self.min_pts = min_pts
        self.retain_seconds = retain_seconds
        self.lon: List[float] = []
        self.lat: List[float] = []
        self.t: List[float] = []
        self.frp: List[float] = []
        self.night: List[int] = []
        self.det_id: List[str] = []

    def _evict(self, now_s: float) -> None:
        keep = 0
        while keep < len(self.t) and self.t[keep] < now_s - self.retain_seconds:
            keep += 1
        if keep:
            for name in ("lon", "lat", "t", "frp", "night", "det_id"):
                setattr(self, name, getattr(self, name)[keep:])

    def add(self, det_id: str, lon: float, lat: float, t_s: float,
            frp: float, night: bool) -> None:
        self.lon.append(lon); self.lat.append(lat); self.t.append(t_s)
        self.frp.append(frp); self.night.append(1 if night else 0)
        self.det_id.append(det_id)
        self._evict(t_s)

    def neighbours(self, lon: float, lat: float, t_s: float) -> np.ndarray:
        if not self.t:
            return np.empty(0, dtype=int)
        t = np.asarray(self.t)
        sel = np.where(np.abs(t - t_s) <= self.eps_seconds)[0]
        if len(sel) == 0:
            return sel
        d = haversine_m_vec(lon, lat, np.asarray(self.lon)[sel], np.asarray(self.lat)[sel])
        return sel[d <= self.eps_m]

    def form_cluster(self, idx: np.ndarray) -> Dict[str, Any]:
        """Summarise a core neighbourhood into everything a SiteRecord needs."""
        lons = np.asarray(self.lon)[idx]
        lats = np.asarray(self.lat)[idx]
        frp = np.asarray(self.frp)[idx]
        times = np.asarray(self.t)[idx]
        night = np.asarray(self.night)[idx]

        clon, clat = float(lons.mean()), float(lats.mean())
        radii = np.array([haversine_m(clon, clat, x, y) for x, y in zip(lons, lats)])
        sig = cluster_signature(frp, times, night, radii[np.argsort(times)])
        cls, votes = label_cluster(sig)
        return {
            "centroid": (clon, clat),
            "hull": convex_hull(list(zip(lons, lats))),
            "site_class": cls,
            "votes": votes,
            "signature": sig,
            "member_ids": [self.det_id[i] for i in idx],
            "frp": frp, "lons": lons, "lats": lats, "times": times,
        }

    def drop(self, idx: Iterable[int]) -> None:
        """Remove members that have been promoted into the registry."""
        drop = set(int(i) for i in idx)
        keep = [i for i in range(len(self.t)) if i not in drop]
        for name in ("lon", "lat", "t", "frp", "night", "det_id"):
            vals = getattr(self, name)
            setattr(self, name, [vals[i] for i in keep])
