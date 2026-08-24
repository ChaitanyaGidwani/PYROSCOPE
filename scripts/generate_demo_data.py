#!/usr/bin/env python3
"""Generate PYROSCOPE's synthetic demo dataset.

Everything this script writes is SYNTHETIC. No real FIRMS, Sentinel-2,
Sentinel-5P or OSM records are used. The data is shaped to be *physically
plausible* -- VIIRS overpass geometry, I-4 band saturation, monsoon cloud
attenuation, brick-kiln seasonality -- so that the three analytical engines
face a realistic problem, not a toy one. It is not, and must never be
presented as, observed data.

Outputs (all under data/):
  firms_detections.csv/.parquet  FIRMS-style VIIRS hotspot detections, 90 days
  osm_sites.geojson              18 known industrial sites, OSM-style tags
  s5p_so2.csv                    daily SO2 column density on a 0.1 deg grid
  s2_swir_index.csv              per-site Sentinel-2 SWIR burn indices
  ground_truth.csv               per-detection provenance labels (NOT an input
                                 to the engines -- held out for scoring)
  incidents_truth.json           the 4 injected incidents, with onset times
  dataset_manifest.json          seed, window, counts, SHA-256 per file

Depends only on numpy + pandas so it runs offline with no geospatial stack.

Usage:  python3 scripts/generate_demo_data.py [--seed 42]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# --------------------------------------------------------------------------
# Study area and time window
# --------------------------------------------------------------------------
# Jharkhand / Odisha mining-and-steel belt. Real bounding box, synthetic sites.
BBOX = (85.0, 22.0, 86.5, 23.2)  # (west, south, east, north)

# Fixed window, not "today", so the dataset is byte-reproducible.
WINDOW_END = date(2026, 8, 24)
N_DAYS = 90
WINDOW_START = WINDOW_END - timedelta(days=N_DAYS - 1)  # 2026-05-27

VIIRS_PIXEL_M = 375.0  # nadir footprint of the VIIRS 375 m active-fire product
M_PER_DEG_LAT = 110540.0

# Suomi-NPP crosses ~01:30 / 13:30 local solar time; NOAA-20 leads it by ~50 min.
# India is UTC+5:30, so the local pre-dawn pass lands in the previous UTC evening.
# MUST stay in chronological order within the UTC day: incident profiles are
# indexed by `pass_serial`, so an out-of-order list unfolds an event's FRP
# curve out of order too (a decay that dips before it peaks).
OVERPASSES: List[Tuple[str, str, int, int]] = [
    ("N20", "D", 7, 16),   # ~12:46 IST
    ("N", "D", 8, 4),      # ~13:34 IST
    ("N20", "N", 19, 52),  # ~01:22 IST next day
    ("N", "N", 20, 41),    # ~02:11 IST next day
]
NIGHT_PASS = 2             # index of the 19:52 UTC pass
# Share of background (agricultural) burning detected in each pass above.
PASS_BG_WEIGHT = [0.325, 0.325, 0.175, 0.175]


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def m_per_deg_lon(lat: float) -> float:
    return 111320.0 * math.cos(math.radians(lat))


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def offset_m(lon: float, lat: float, east_m: float, north_m: float) -> Tuple[float, float]:
    return lon + east_m / m_per_deg_lon(lat), lat + north_m / M_PER_DEG_LAT


def offset_bearing(lon: float, lat: float, bearing_deg: float, dist_m: float) -> Tuple[float, float]:
    b = math.radians(bearing_deg)
    return offset_m(lon, lat, dist_m * math.sin(b), dist_m * math.cos(b))


def jitter_point(rng, lon: float, lat: float, radius_m: float) -> Tuple[float, float]:
    """Uniform-in-disc scatter. Models geolocation error / sub-pixel spread."""
    r = radius_m * math.sqrt(rng.random())
    th = rng.uniform(0, 2 * math.pi)
    return offset_m(lon, lat, r * math.cos(th), r * math.sin(th))


# --------------------------------------------------------------------------
# Site registry (18 sites)
# --------------------------------------------------------------------------
@dataclass
class Site:
    site_id: str
    name: str
    site_class: str          # flare | kiln | mine | smelter
    lon: float
    lat: float
    base_frp: float          # characteristic FRP, MW
    footprint_m: float       # radius over which detections scatter
    osm_tags: Dict[str, str]
    geom: str = "point"      # point | rect | blob
    extent_m: Tuple[float, float] = (250.0, 180.0)
    n_stacks: int = 1        # sub-emitters (brick-kiln clusters)
    stacks: List[Tuple[float, float]] = field(default_factory=list)
    blast_days: List[int] = field(default_factory=list)


def build_sites() -> List[Site]:
    """Hand-placed so classes are spatially interleaved, as they are on the ground."""
    f = lambda **kw: kw
    sites: List[Site] = [
        # --- 6 gas flares: near-continuous, stable 8-20 MW, low variance -----
        Site("FL01", "Jamshedpur North coke-oven flare", "flare", 86.1850, 22.7950, 14.5, 110,
             {"man_made": "flare", "height": "42", "usage": "coke_oven_gas"}),
        Site("FL02", "Chaibasa sponge-iron flare stack", "flare", 85.8150, 22.5600, 9.4, 100,
             {"man_made": "flare", "height": "30", "usage": "process_gas"}),
        Site("FL03", "Noamundi captive-power flare", "flare", 85.4800, 22.1500, 12.1, 105,
             {"man_made": "flare", "height": "38", "usage": "process_gas"}),
        Site("FL04", "Patamda gas terminal flare", "flare", 86.3200, 23.0100, 18.6, 120,
             {"man_made": "flare", "height": "55", "usage": "natural_gas"}),
        Site("FL05", "Bonai ferro-alloy flare", "flare", 85.1200, 22.3600, 8.3, 95,
             {"man_made": "flare", "height": "28", "usage": "process_gas"}),
        Site("FL06", "Ichagarh blast-furnace gas flare", "flare", 86.0100, 22.9800, 16.2, 115,
             {"man_made": "flare", "height": "48", "usage": "blast_furnace_gas"}),

        # --- 5 brick-kiln clusters: seasonal + diurnal, 3-9 MW, clustered ----
        Site("BK01", "Kharsawan brick-kiln cluster", "kiln", 85.6600, 22.8800, 6.4, 620,
             {"landuse": "industrial", "industrial": "brickyard", "man_made": "kiln",
              "product": "bricks"}, geom="rect", extent_m=(700, 480), n_stacks=5),
        Site("BK02", "Ghatshila West brick-kiln cluster", "kiln", 86.0600, 22.6400, 5.8, 560,
             {"landuse": "industrial", "industrial": "brickyard", "man_made": "kiln",
              "product": "bricks"}, geom="rect", extent_m=(640, 430), n_stacks=4),
        Site("BK03", "Sonua brick-kiln cluster", "kiln", 85.3400, 22.7600, 4.6, 500,
             {"landuse": "industrial", "industrial": "brickyard", "man_made": "kiln",
              "product": "bricks"}, geom="rect", extent_m=(560, 400), n_stacks=4),
        Site("BK04", "Chandil SE brick-kiln cluster", "kiln", 86.3500, 22.9000, 7.8, 680,
             {"landuse": "industrial", "industrial": "brickyard", "man_made": "kiln",
              "product": "bricks"}, geom="rect", extent_m=(760, 520), n_stacks=6),
        Site("BK05", "Simdega South brick-kiln cluster", "kiln", 85.0500, 22.9000, 3.7, 460,
             {"landuse": "industrial", "industrial": "brickyard", "man_made": "kiln",
              "product": "bricks"}, geom="rect", extent_m=(520, 360), n_stacks=3),

        # --- 4 open-cast mines: intermittent blasting, irregular -------------
        Site("MN01", "Barbil open-cast iron ore pit", "mine", 85.3950, 22.1150, 16.0, 1250,
             {"landuse": "quarry", "resource": "iron_ore", "mineral": "hematite",
              "quarry:type": "open_cast"}, geom="blob", extent_m=(1800, 1800)),
        Site("MN02", "Joda East open-cast pit", "mine", 85.5200, 22.0450, 19.5, 1450,
             {"landuse": "quarry", "resource": "iron_ore", "mineral": "hematite",
              "quarry:type": "open_cast"}, geom="blob", extent_m=(2100, 2100)),
        Site("MN03", "Koira open-cast coal pit", "mine", 85.2900, 22.4700, 13.2, 1100,
             {"landuse": "quarry", "resource": "coal", "mineral": "bituminous_coal",
              "quarry:type": "open_cast"}, geom="blob", extent_m=(1600, 1600)),
        Site("MN04", "Baripada laterite quarry", "mine", 86.4000, 22.3200, 9.8, 850,
             {"landuse": "quarry", "resource": "laterite", "quarry:type": "open_cast"},
             geom="blob", extent_m=(1200, 1200)),

        # --- 3 steel / smelter: high steady 25-60 MW -------------------------
        Site("ST01", "Jamshedpur integrated steel works", "smelter", 86.2300, 22.7600, 46.0, 520,
             {"landuse": "industrial", "industrial": "smelter", "man_made": "works",
              "product": "steel"}, geom="rect", extent_m=(1400, 950)),
        Site("ST02", "Barbil pellet & sponge-iron plant", "smelter", 85.2300, 22.2300, 29.5, 400,
             {"landuse": "industrial", "industrial": "smelter", "man_made": "works",
              "product": "sponge_iron"}, geom="rect", extent_m=(1000, 700)),
        Site("ST03", "Bundu ferro-manganese smelter", "smelter", 85.9000, 23.1000, 55.0, 470,
             {"landuse": "industrial", "industrial": "smelter", "man_made": "works",
              "product": "ferromanganese"}, geom="rect", extent_m=(1150, 800)),
    ]
    return sites


# I2 -- the mine fire that erupts where NO registered site exists. Engine A has
# to discover it by clustering. Distance to every registry site is asserted
# below, never assumed.
I2_LON, I2_LAT = 85.7350, 22.2450


# --------------------------------------------------------------------------
# Environmental drivers
# --------------------------------------------------------------------------
def cloud_fraction(d: int) -> float:
    """Monsoon cloud cover over the belt. Window opens 27 May (pre-monsoon),
    onset ~12 Jun, peak Jul, retreating late Aug. Cloud attenuates thermal
    detection, so this is the dominant control on detection counts."""
    if d < 14:
        return 0.16 + 0.004 * d
    if d < 46:
        return 0.22 + (d - 14) / 32.0 * 0.42     # 0.22 -> 0.64
    if d < 74:
        return 0.64
    return 0.64 - (d - 74) / 16.0 * 0.22         # 0.64 -> 0.43


def kiln_season(d: int) -> float:
    """Brick kilns in eastern India fire Nov-Jun and shut for the monsoon.
    The window catches the tail of the season, so the seasonal collapse is
    visible inside the 90 days rather than having to be asserted."""
    if d < 14:
        return 1.0
    if d < 39:
        return 1.0 - (d - 14) / 25.0 * 0.82      # 1.0 -> 0.18
    return max(0.12, 0.18 - (d - 39) * 0.0008)   # residual smouldering


def ag_burn_rate(d: int) -> float:
    """Scattered agricultural residue burning, per day, before cloud losses.
    Pre-monsoon peak collapsing once the rains arrive."""
    if d < 46:
        return 13.0 - (13.0 - 4.0) * (d / 46.0)
    return 4.0


def scan_track(u: float) -> Tuple[float, float]:
    """VIIRS pixel dimensions as a function of normalised scan position.
    375 m at nadir, growing toward the swath edge (aggregation zones)."""
    a = abs(u)
    return round(0.32 + 0.44 * a ** 2.2, 2), round(0.32 + 0.28 * a ** 2.0, 2)


# --------------------------------------------------------------------------
# Radiometry
# --------------------------------------------------------------------------
def radiometrics(rng, frp: float, daynight: str) -> Tuple[float, float]:
    """Map FRP to VIIRS I-band brightness temperatures.

    I-4 (3.74 um) saturates near 367 K -- which is why real FIRMS records for
    large flares and smelters pile up at that value and FRP, not brightness,
    is the discriminating quantity. That saturation is reproduced here on
    purpose: it is the reason Engine B cannot lean on brightness alone.
    """
    ti4 = 300.0 + 20.0 * math.log1p(max(frp, 0.05)) + rng.normal(0.0, 4.0)
    if daynight == "D":
        ti4 += rng.normal(2.0, 1.0)   # warmer background under sun
    ti4 = min(ti4, 367.0)

    ti5 = 290.0 + 6.0 * math.log1p(max(frp, 0.05)) + rng.normal(0.0, 2.5)
    if daynight == "D":
        ti5 += 5.0
    ti5 = min(ti5, 330.0)
    return round(ti4, 2), round(ti5, 2)


def confidence_class(rng, frp: float, ti4: float, u: float) -> str:
    if frp >= 15.0 or ti4 >= 355.0:
        c = "high"
    elif frp >= 3.0 or ti4 >= 325.0:
        c = "nominal"
    else:
        c = "low"
    # Edge-of-swath pixels are larger and noisier -> occasional downgrade.
    if rng.random() < 0.06 + 0.10 * abs(u):
        c = {"high": "nominal", "nominal": "low", "low": "low"}[c]
    return c


# --------------------------------------------------------------------------
# Detection record assembly
# --------------------------------------------------------------------------
@dataclass
class PassCtx:
    d: int
    dt: datetime
    sat: str
    dn: str
    u: float
    scan: float
    track: float
    cloud: float
    cm: float          # detection multiplier after cloud attenuation
    idx: int


ROWS: List[dict] = []


def emit(rng, ctx: PassCtx, lon: float, lat: float, frp: float,
         origin: str, site_id: str = "", incident_id: str = "") -> None:
    frp = max(round(float(frp), 1), 0.3)
    ti4, ti5 = radiometrics(rng, frp, ctx.dn)
    ROWS.append({
        "lat": round(lat, 5),
        "lon": round(lon, 5),
        "acq_datetime": ctx.dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frp_mw": frp,
        "brightness_ti4": ti4,
        "brightness_ti5": ti5,
        "confidence": confidence_class(rng, frp, ti4, ctx.u),
        "satellite": ctx.sat,
        "scan": ctx.scan,
        "track": ctx.track,
        "daynight": ctx.dn,
        # underscored keys are split into ground_truth.csv, never into FIRMS output
        "_origin": origin,
        "_site_id": site_id,
        "_incident_id": incident_id,
        "_sort": ctx.dt.timestamp() + rng.random() * 1e-3,
    })


# --------------------------------------------------------------------------
# Incident schedule
# --------------------------------------------------------------------------
# Day indices into the 90-day window (0 = 2026-05-27).
I1_DAY, I1_PASS = 41, NIGHT_PASS   # flare blowout, night pass, 2026-07-07
I2_START = 58               # mine fire ignites 2026-07-24, still burning at window end
I3_START, I3_DRIFT, I3_END = 18, 21, 25   # kiln collapse 2026-06-14 .. 06-21
I4_DAY, I4_PASS = 83, NIGHT_PASS   # smelter breach, 2026-08-18

# I1: FRP profile over consecutive overpasses from onset. 12 MW -> 140 MW.
I1_PROFILE = [(140.0, 5), (118.0, 4), (96.0, 4), (61.0, 3), (34.0, 2), (22.0, 2), (16.0, 1)]
# I4: 46 MW baseline -> 124 MW peak, then an elevated tail.
I4_PROFILE = [(118.0, 5), (124.0, 6), (96.0, 4), (74.0, 4), (65.0, 3), (58.0, 3)]
# I3: FRP at the drifted centroid, by day index.
I3_SPIKE = {21: 41.0, 22: 55.0, 23: 48.0, 24: 30.0, 25: 19.0}
I3_DRIFT_BEARING, I3_DRIFT_M = 118.0, 620.0

I1_SITE, I3_SITE, I4_SITE = "FL03", "BK02", "ST01"


def pass_serial(d: int, idx: int) -> int:
    return d * len(OVERPASSES) + idx


I1_T0 = pass_serial(I1_DAY, I1_PASS)
I4_T0 = pass_serial(I4_DAY, I4_PASS)


# --------------------------------------------------------------------------
# Per-class generation
# --------------------------------------------------------------------------
def gen_flare(rng, site: Site, ctx: PassCtx) -> None:
    # I1: blowout overrides the normal profile for FL03.
    if site.site_id == I1_SITE:
        step = pass_serial(ctx.d, ctx.idx) - I1_T0
        if 0 <= step < len(I1_PROFILE):
            frp, npx = I1_PROFILE[step]
            # A blowout is not lost to cloud: it is an order of magnitude above
            # the detection floor and illuminates several adjacent pixels.
            for k in range(npx):
                plon, plat = jitter_point(rng, site.lon, site.lat, 90 + 70 * k)
                emit(rng, ctx, plon, plat, frp * rng.uniform(0.62, 1.0) if k else frp,
                     "incident", site.site_id, "I1")
            return

    if rng.random() > 0.86 * ctx.cm * (1 - 0.25 * abs(ctx.u)):
        return
    npx = 1 + (1 if rng.random() < 0.22 else 0)
    for _ in range(npx):
        frp = rng.normal(site.base_frp, site.base_frp * 0.16)
        plon, plat = jitter_point(rng, site.lon, site.lat, site.footprint_m)
        emit(rng, ctx, plon, plat, frp, "routine", site.site_id)


def gen_smelter(rng, site: Site, ctx: PassCtx) -> None:
    if site.site_id == I4_SITE:
        step = pass_serial(ctx.d, ctx.idx) - I4_T0
        if 0 <= step < len(I4_PROFILE):
            frp, npx = I4_PROFILE[step]
            for k in range(npx):
                plon, plat = jitter_point(rng, site.lon, site.lat, 140 + 90 * k)
                emit(rng, ctx, plon, plat, frp * rng.uniform(0.58, 1.0) if k else frp,
                     "incident", site.site_id, "I4")
            return

    if rng.random() > 0.90 * ctx.cm * (1 - 0.20 * abs(ctx.u)):
        return
    npx = 2 + (1 if rng.random() < 0.5 else 0)
    for _ in range(npx):
        frp = rng.normal(site.base_frp, site.base_frp * 0.12)
        plon, plat = jitter_point(rng, site.lon, site.lat, site.footprint_m)
        emit(rng, ctx, plon, plat, frp, "routine", site.site_id)


def gen_kiln(rng, site: Site, ctx: PassCtx) -> None:
    s = kiln_season(ctx.d)

    if site.site_id == I3_SITE:
        # Phase 1 -- stack collapses, draught fails, combustion is smothered.
        if I3_START <= ctx.d < I3_DRIFT:
            if rng.random() < 0.45 * ctx.cm:
                plon, plat = jitter_point(rng, site.lon, site.lat, 200)
                emit(rng, ctx, plon, plat, rng.uniform(1.1, 2.0), "incident", site.site_id, "I3")
            return
        # Phase 2 -- fire migrates to the coal stock ~620 m away and flares up.
        if I3_DRIFT <= ctx.d <= I3_END:
            dlon, dlat = offset_bearing(site.lon, site.lat, I3_DRIFT_BEARING, I3_DRIFT_M)
            if rng.random() < 0.92 * max(ctx.cm, 0.55):
                for k in range(2 + (1 if rng.random() < 0.45 else 0)):
                    plon, plat = jitter_point(rng, dlon, dlat, 160 + 60 * k)
                    emit(rng, ctx, plon, plat,
                         I3_SPIKE[ctx.d] * rng.uniform(0.72, 1.05), "incident", site.site_id, "I3")
            return
        # Aftermath -- the cluster never returns to its pre-collapse output.
        if ctx.d > I3_END:
            s *= 0.35

    p = (0.62 if ctx.dn == "N" else 0.22) * s * ctx.cm * (1 - 0.25 * abs(ctx.u))
    for (slon, slat) in site.stacks:
        if rng.random() > p:
            continue
        frp = rng.normal(site.base_frp, site.base_frp * 0.25)
        if ctx.dn == "N":
            frp *= 1.12   # stronger draught after dark
        plon, plat = jitter_point(rng, slon, slat, 120)
        emit(rng, ctx, plon, plat, frp, "routine", site.site_id)


def gen_mine(rng, site: Site, ctx: PassCtx) -> None:
    blasting = ctx.d in site.blast_days and ctx.dn == "D"
    if blasting:
        if rng.random() < 0.82 * max(ctx.cm, 0.35):
            for _ in range(rng.integers(1, 5)):
                frp = float(rng.lognormal(math.log(site.base_frp), 0.55))
                plon, plat = jitter_point(rng, site.lon, site.lat, site.footprint_m)
                emit(rng, ctx, plon, plat, frp, "routine", site.site_id)
        return
    # Off-blast: haul-road heat, spoil-heap smouldering, overburden fires.
    if rng.random() < 0.12 * ctx.cm:
        frp = rng.uniform(2.0, 7.0)
        plon, plat = jitter_point(rng, site.lon, site.lat, site.footprint_m)
        emit(rng, ctx, plon, plat, frp, "routine", site.site_id)


def gen_i2_mine_fire(rng, ctx: PassCtx) -> None:
    """A coal-seam fire in an abandoned overburden dump, far from any known
    site. Persistent, spatially spreading, moderate FRP -- the signature
    Engine A must cluster into a brand-new registry entry."""
    if ctx.d < I2_START:
        return
    age = ctx.d - I2_START
    p = (0.35 if age < 3 else 0.60) * ctx.cm
    if rng.random() > p:
        return
    radius = min(180.0 + age * 17.0, 700.0)          # fire front spreads
    frp_c = min(6.0 + age * 0.42, 18.0)              # and intensifies
    npx = 1 + int(min(age / 9, 3))
    for _ in range(npx):
        frp = rng.normal(frp_c, frp_c * 0.3)
        if rng.random() < 0.08:
            frp *= rng.uniform(1.4, 2.0)             # flare-up when a void collapses
        frp = min(max(frp, 1.5), 30.0)
        plon, plat = jitter_point(rng, I2_LON, I2_LAT, radius)
        emit(rng, ctx, plon, plat, frp, "incident", "", "I2")


def gen_background(rng, ctx: PassCtx, sites: List[Site]) -> None:
    """Scattered agricultural burning: low FRP, transient, no persistence."""
    lam = ag_burn_rate(ctx.d) * PASS_BG_WEIGHT[ctx.idx] * ctx.cm
    for _ in range(int(rng.poisson(lam))):
        for _try in range(12):
            lon = rng.uniform(BBOX[0] + 0.02, BBOX[2] - 0.02)
            lat = rng.uniform(BBOX[1] + 0.02, BBOX[3] - 0.02)
            # Keep background off the industrial sites so their baselines stay
            # clean, and off the I2 footprint so Engine A's new cluster is real.
            if any(haversine_m(lon, lat, s.lon, s.lat) < 1000 for s in sites):
                continue
            if haversine_m(lon, lat, I2_LON, I2_LAT) < 1200:
                continue
            break
        else:
            continue
        frp = float(rng.lognormal(math.log(1.6), 0.62))
        emit(rng, ctx, lon, lat, min(frp, 8.0), "background")


# --------------------------------------------------------------------------
# Ancillary layers
# --------------------------------------------------------------------------
def rect_ring(rng, lon, lat, w_m, h_m, rot_deg) -> List[List[float]]:
    hw, hh = w_m / 2, h_m / 2
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    th = math.radians(rot_deg)
    ring = []
    for (x, y) in corners:
        xr = x * math.cos(th) - y * math.sin(th) + rng.normal(0, w_m * 0.03)
        yr = x * math.sin(th) + y * math.cos(th) + rng.normal(0, h_m * 0.03)
        plon, plat = offset_m(lon, lat, xr, yr)
        ring.append([round(plon, 6), round(plat, 6)])
    ring.append(ring[0])
    return ring


def blob_ring(rng, lon, lat, diam_m, n=9) -> List[List[float]]:
    """Irregular polygon -- quarry outlines are never rectangles."""
    ring = []
    base = diam_m / 2
    start = rng.uniform(0, 2 * math.pi)
    for i in range(n):
        th = start + 2 * math.pi * i / n
        r = base * rng.uniform(0.62, 1.18)
        plon, plat = offset_m(lon, lat, r * math.cos(th), r * math.sin(th))
        ring.append([round(plon, 6), round(plat, 6)])
    ring.append(ring[0])
    return ring


def write_osm_sites(rng, sites: List[Site], path: Path) -> None:
    feats = []
    for i, s in enumerate(sites):
        if s.geom == "point":
            geom = {"type": "Point", "coordinates": [round(s.lon, 6), round(s.lat, 6)]}
        elif s.geom == "rect":
            geom = {"type": "Polygon",
                    "coordinates": [rect_ring(rng, s.lon, s.lat, s.extent_m[0],
                                              s.extent_m[1], rng.uniform(0, 180))]}
        else:
            geom = {"type": "Polygon",
                    "coordinates": [blob_ring(rng, s.lon, s.lat, s.extent_m[0])]}
        props = {
            "site_id": s.site_id,
            "name": s.name,
            "site_class": s.site_class,
            "centroid_lon": round(s.lon, 6),
            "centroid_lat": round(s.lat, 6),
            "registry_status": "known",
            "baseline_frp_mw": round(s.base_frp, 1),
            "detection_footprint_m": s.footprint_m,
            "osm_id": "synthetic/%s/%d" % ("node" if s.geom == "point" else "way", 100000 + i),
            "data_source": "SYNTHETIC",
        }
        props.update(s.osm_tags)
        feats.append({"type": "Feature", "id": s.site_id, "geometry": geom, "properties": props})

    fc = {
        "type": "FeatureCollection",
        "name": "pyroscope_osm_sites",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3/CRS84"}},
        "metadata": {
            "data_source": "SYNTHETIC",
            "note": ("Synthetic site registry with OSM-style tagging. Placed on real "
                     "geography in the Jharkhand/Odisha belt; not derived from OSM data."),
            "bbox": list(BBOX),
            "site_count": len(feats),
        },
        "features": feats,
    }
    path.write_text(json.dumps(fc, indent=1) + "\n")


def write_s5p_so2(rng, sites: List[Site], path: Path) -> pd.DataFrame:
    """Daily SO2 total column on a 0.1 deg grid, mol/m^2.

    Regional background ~2e-4; industrial cells sit above it; the I4 cell
    spikes to ~1.2e-2 for the days around the breach, then decays as the
    plume advects away.
    """
    lons = np.round(np.arange(BBOX[0] + 0.05, BBOX[2], 0.1), 3)
    lats = np.round(np.arange(BBOX[1] + 0.05, BBOX[3], 0.1), 3)

    # Which cells carry industrial SO2 at all, and how much.
    cell_load: Dict[Tuple[int, int], float] = {}
    for s in sites:
        j = int((s.lon - BBOX[0]) / 0.1)
        i = int((s.lat - BBOX[1]) / 0.1)
        load = {"smelter": 1.6e-3, "flare": 6.0e-4, "kiln": 2.4e-4, "mine": 1.2e-4}[s.site_class]
        cell_load[(i, j)] = cell_load.get((i, j), 0.0) + load

    i4 = next(s for s in sites if s.site_id == I4_SITE)
    i4_cell = (int((i4.lat - BBOX[1]) / 0.1), int((i4.lon - BBOX[0]) / 0.1))
    # Plume persists and decays after the breach day.
    i4_boost = {83: 5.4e-3, 84: 1.19e-2, 85: 7.6e-3, 86: 3.1e-3, 87: 1.1e-3}

    recs = []
    for d in range(N_DAYS):
        day = WINDOW_START + timedelta(days=d)
        cf = cloud_fraction(d)
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                val = 2.0e-4 + rng.normal(0, 3.6e-5)
                val += cell_load.get((i, j), 0.0) * rng.uniform(0.7, 1.3)
                if (i, j) == i4_cell and d in i4_boost:
                    val += i4_boost[d]
                cloud = float(np.clip(cf + rng.normal(0, 0.14), 0.0, 0.99))
                qa = float(np.clip(1.0 - 0.75 * cloud + rng.normal(0, 0.06), 0.05, 1.0))
                recs.append({
                    "date": day.isoformat(),
                    "cell_id": "C%02d%02d" % (i, j),
                    "cell_lat": float(lat),
                    "cell_lon": float(lon),
                    "so2_col_mol_m2": max(val, 1.0e-5),
                    "qa_value": round(qa, 3),
                    "cloud_fraction": round(cloud, 3),
                    "data_source": "SYNTHETIC",
                })
    df = pd.DataFrame.from_records(recs)
    df.to_csv(path, index=False, float_format="%.6g")
    return df


def write_s2_swir(rng, sites: List[Site], path: Path) -> pd.DataFrame:
    """Sentinel-2 SWIR burn indices per site, on the 5-day revisit grid.

    NBR  = (B8A - B12) / (B8A + B12)     -- vegetation/burn
    NHI  = (B12 - B11) / (B12 + B11)     -- normalised hotspot index; positive
                                            when a sub-pixel heat source is present
    Monsoon cloud invalidates many scenes, which is the honest reason the S2
    branch cannot be the primary detector in this window.
    """
    dates = [(d, WINDOW_START + timedelta(days=d)) for d in range(0, N_DAYS, 5)]
    targets = [(s.site_id, s.site_class, s.lon, s.lat, s.base_frp) for s in sites]
    # Unregistered area of interest covering the I2 footprint.
    targets.append(("AOI-01", "unregistered", I2_LON, I2_LAT, 0.0))

    recs = []
    for (d, day) in dates:
        for (sid, cls, lon, lat, base) in targets:
            heat = base
            if sid == I1_SITE and 40 <= d <= 45:
                heat = 130.0
            if sid == I3_SITE and 20 <= d <= 25:
                heat = 45.0
            if sid == I4_SITE and d >= 85:
                heat = 100.0
            if sid == "AOI-01":
                heat = 0.0 if d < I2_START else min(6.0 + (d - I2_START) * 0.42, 18.0)

            b8a = float(np.clip(rng.normal(0.30, 0.035), 0.10, 0.55))
            b11 = float(np.clip(rng.normal(0.215, 0.03), 0.05, 0.50))
            # Sub-pixel heat drives B12 (2.19 um) up much faster than B11.
            b12 = float(np.clip(rng.normal(0.135, 0.025) + 0.020 * math.log1p(heat) ** 1.55,
                                0.03, 1.20))

            nbr = (b8a - b12) / (b8a + b12)
            nhi = (b12 - b11) / (b12 + b11)

            cf = cloud_fraction(d)
            # Incident-adjacent scenes are drawn from a clearer distribution:
            # a deliberate demo affordance, documented in the README.
            if heat > 40 or (sid == "AOI-01" and heat > 0):
                cf *= 0.45
            cloud_pct = float(np.clip(rng.normal(cf * 100, 16), 0, 100))

            recs.append({
                "date": day.isoformat(),
                "site_id": sid,
                "site_class": cls,
                "lon": round(lon, 6),
                "lat": round(lat, 6),
                "b8a_nir": round(b8a, 4),
                "b11_swir1": round(b11, 4),
                "b12_swir2": round(b12, 4),
                "nbr": round(nbr, 4),
                "nhi_swir": round(nhi, 4),
                "cloud_pct": round(cloud_pct, 1),
                "valid": bool(cloud_pct < 40.0),
                "data_source": "SYNTHETIC",
            })
    df = pd.DataFrame.from_records(recs)
    df.to_csv(path, index=False)
    return df


# --------------------------------------------------------------------------
# Truth + manifest
# --------------------------------------------------------------------------
def incident_records(sites: List[Site]) -> List[dict]:
    by_id = {s.site_id: s for s in sites}
    fl3, bk2, st1 = by_id[I1_SITE], by_id[I3_SITE], by_id[I4_SITE]
    dlon, dlat = offset_bearing(bk2.lon, bk2.lat, I3_DRIFT_BEARING, I3_DRIFT_M)

    def stamp(d: int, pi: int) -> str:
        day = WINDOW_START + timedelta(days=d)
        _, _, hh, mm = OVERPASSES[pi]
        return datetime(day.year, day.month, day.day, hh, mm, tzinfo=timezone.utc) \
            .strftime("%Y-%m-%dT%H:%M:%SZ")

    def serial_stamp(serial: int) -> str:
        return stamp(serial // len(OVERPASSES), serial % len(OVERPASSES))

    return [
        {
            "incident_id": "I1", "label": "flare_blowout",
            "site_id": I1_SITE, "site_class": "flare", "site_in_registry": True,
            "centroid": [fl3.lon, fl3.lat],
            "onset_utc": stamp(I1_DAY, I1_PASS),
            "end_utc": serial_stamp(I1_T0 + len(I1_PROFILE) - 1),
            "baseline_frp_mw": fl3.base_frp, "peak_frp_mw": I1_PROFILE[0][0],
            "signature": "Step change in FRP at a known, low-variance flare: 12 -> 140 MW "
                         "over a single overpass, decaying over ~7 overpasses.",
            "expected_path": "within 375 m of known site -> Engine C MAD z-score -> Engine B -> ALERT",
        },
        {
            "incident_id": "I2", "label": "mine_fire_new_cluster",
            "site_id": None, "site_class": "mine", "site_in_registry": False,
            "centroid": [I2_LON, I2_LAT],
            "onset_utc": stamp(I2_START, 0),
            "end_utc": None,
            "baseline_frp_mw": 0.0, "peak_frp_mw": 18.0,
            "signature": "Persistent coal-seam fire igniting where no site exists. Spatially "
                         "spreading front (180 -> 700 m), FRP climbing 6 -> 18 MW, still "
                         "burning at the end of the window.",
            "expected_path": "no site within 375 m -> Engine A ST-DBSCAN, detections >= minPts "
                             "-> new registry entry -> Engine B -> ALERT",
        },
        {
            "incident_id": "I3", "label": "kiln_collapse",
            "site_id": I3_SITE, "site_class": "kiln", "site_in_registry": True,
            "centroid": [bk2.lon, bk2.lat],
            "drifted_centroid": [round(dlon, 6), round(dlat, 6)],
            "centroid_drift_m": I3_DRIFT_M,
            "onset_utc": stamp(I3_START, 0),
            "end_utc": stamp(I3_END, 3),
            "baseline_frp_mw": bk2.base_frp, "peak_frp_mw": max(I3_SPIKE.values()),
            "signature": "Stack collapse smothers combustion (FRP 5.8 -> ~1.5 MW for 3 days), "
                         "then the fire migrates 620 m to the coal stock and spikes to 55 MW. "
                         "Cluster never recovers its pre-collapse output.",
            "expected_path": "within 375 m of known site -> Engine C centroid drift "
                             "(620 m > 375 m) AND z-score -> Engine B -> ALERT",
        },
        {
            "incident_id": "I4", "label": "smelter_breach",
            "site_id": I4_SITE, "site_class": "smelter", "site_in_registry": True,
            "centroid": [st1.lon, st1.lat],
            "onset_utc": stamp(I4_DAY, I4_PASS),
            "end_utc": serial_stamp(I4_T0 + len(I4_PROFILE) - 1),
            "baseline_frp_mw": st1.base_frp, "peak_frp_mw": max(p[0] for p in I4_PROFILE),
            "so2_co_signal": {"peak_date": (WINDOW_START + timedelta(days=84)).isoformat(),
                              "peak_so2_col_mol_m2": 1.19e-2},
            "signature": "FRP spike at a high-baseline smelter (46 -> 124 MW) with a "
                         "co-located Sentinel-5P SO2 column enhancement peaking the "
                         "following day.",
            "expected_path": "within 375 m of known site -> Engine C MAD z-score + S5P SO2 "
                             "co-signal -> Engine B -> ALERT",
        },
    ]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def print_table(title: str, headers: List[str], rows: List[List[str]]) -> None:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(str(c)))
    line = "  ".join("-" * w for w in widths)
    print("\n" + title)
    print(line)
    print("  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    print(line)
    for r in rows:
        out = []
        for i, (c, w) in enumerate(zip(r, widths)):
            out.append(str(c).rjust(w) if i and str(c).replace(".", "").replace("-", "").isdigit()
                       else str(c).ljust(w))
        print("  ".join(out))
    print(line)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the PYROSCOPE synthetic demo dataset.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    ap.add_argument("--out", type=Path, default=DATA_DIR, help="output directory")
    args = ap.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sites = build_sites()

    # Per-site random structure, drawn once so the geometry is stable.
    for s in sites:
        if s.site_class == "kiln":
            s.stacks = [jitter_point(rng, s.lon, s.lat, s.footprint_m) for _ in range(s.n_stacks)]
        if s.site_class == "mine":
            n_blast = int(N_DAYS * 2.5 / 7)
            s.blast_days = sorted(int(x) for x in rng.choice(N_DAYS, size=n_blast, replace=False))

    # I2 must genuinely sit outside the registry. Verify, do not assume.
    nearest = min(((haversine_m(I2_LON, I2_LAT, s.lon, s.lat), s.site_id) for s in sites))
    if nearest[0] < 2000.0:
        print("FATAL: I2 cluster is %.0f m from %s; it must be unregistered."
              % nearest, file=sys.stderr)
        return 1

    # ---- main detection loop -------------------------------------------
    for d in range(N_DAYS):
        day = WINDOW_START + timedelta(days=d)
        cf = cloud_fraction(d)
        cm = 1.0 - 0.80 * cf
        for idx, (sat, dn, hh, mm) in enumerate(OVERPASSES):
            if rng.random() > 0.97:      # swath gap / downlink loss
                continue
            dt = (datetime(day.year, day.month, day.day, hh, mm, tzinfo=timezone.utc)
                  + timedelta(minutes=int(rng.normal(0, 7))))
            u = float(rng.uniform(-1, 1))
            scan, track = scan_track(u)
            ctx = PassCtx(d=d, dt=dt, sat=sat, dn=dn, u=u, scan=scan, track=track,
                          cloud=cf, cm=cm, idx=idx)

            for s in sites:
                if s.site_class == "flare":
                    gen_flare(rng, s, ctx)
                elif s.site_class == "smelter":
                    gen_smelter(rng, s, ctx)
                elif s.site_class == "kiln":
                    gen_kiln(rng, s, ctx)
                else:
                    gen_mine(rng, s, ctx)

            gen_i2_mine_fire(rng, ctx)
            gen_background(rng, ctx, sites)

    # ---- assemble frames ------------------------------------------------
    df = pd.DataFrame.from_records(ROWS).sort_values("_sort", kind="mergesort").reset_index(drop=True)
    df.insert(0, "id", ["PYR-%06d" % (i + 1) for i in range(len(df))])

    truth = df[["id", "_origin", "_site_id", "_incident_id"]].rename(columns={
        "_origin": "origin", "_site_id": "site_id", "_incident_id": "incident_id"})
    truth["is_incident"] = truth["incident_id"] != ""

    firms_cols = ["id", "lat", "lon", "acq_datetime", "frp_mw", "brightness_ti4",
                  "brightness_ti5", "confidence", "satellite", "scan", "track", "daynight"]
    firms = df[firms_cols]

    # ---- write ----------------------------------------------------------
    p_csv = out / "firms_detections.csv"
    firms.to_csv(p_csv, index=False)
    written = [p_csv]

    p_pq = out / "firms_detections.parquet"
    try:
        firms.to_parquet(p_pq, index=False)
        written.append(p_pq)
    except Exception as exc:                                  # pragma: no cover
        print("  note: parquet skipped (%s)" % exc, file=sys.stderr)
        p_pq = None

    p_truth = out / "ground_truth.csv"
    truth.to_csv(p_truth, index=False)
    written.append(p_truth)

    p_osm = out / "osm_sites.geojson"
    write_osm_sites(rng, sites, p_osm)
    written.append(p_osm)

    p_so2 = out / "s5p_so2.csv"
    so2 = write_s5p_so2(rng, sites, p_so2)
    written.append(p_so2)

    p_s2 = out / "s2_swir_index.csv"
    s2 = write_s2_swir(rng, sites, p_s2)
    written.append(p_s2)

    incidents = incident_records(sites)
    p_inc = out / "incidents_truth.json"
    p_inc.write_text(json.dumps({
        "dataset": "SYNTHETIC",
        "generator": "scripts/generate_demo_data.py",
        "seed": args.seed,
        "window_start_utc": WINDOW_START.isoformat(),
        "window_end_utc": WINDOW_END.isoformat(),
        "thresholds_assumed": {"site_radius_m": VIIRS_PIXEL_M, "z_score": 5.0, "min_pts": 5},
        "note": ("Held-out labels. Never feed this file to the engines; it exists so that "
                 "any accuracy figure quoted anywhere is one we actually computed."),
        "incidents": incidents,
    }, indent=2) + "\n")
    written.append(p_inc)

    manifest = {
        "dataset": "SYNTHETIC",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "bbox_wsen": list(BBOX),
        "window": {"start": WINDOW_START.isoformat(), "end": WINDOW_END.isoformat(),
                   "days": N_DAYS},
        "counts": {
            "detections": int(len(firms)),
            "sites": len(sites),
            "incidents": len(incidents),
            "s5p_rows": int(len(so2)),
            "s2_rows": int(len(s2)),
        },
        "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in written},
    }
    p_man = out / "dataset_manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2) + "\n")

    # ---- summary --------------------------------------------------------
    print("=" * 78)
    print("PYROSCOPE demo dataset  --  SYNTHETIC, seed=%d" % args.seed)
    print("=" * 78)
    print("Study area : %.1fE %.1fN  ->  %.1fE %.1fN  (Jharkhand/Odisha belt)"
          % (BBOX[0], BBOX[1], BBOX[2], BBOX[3]))
    print("Window     : %s -> %s  (%d days, %d overpasses/day)"
          % (WINDOW_START, WINDOW_END, N_DAYS, len(OVERPASSES)))
    print("Detections : %d" % len(firms))

    j = truth.join(df[["frp_mw"]])
    rows = []
    for cls, ids in [("gas flare", "FL"), ("brick kiln", "BK"),
                     ("open-cast mine", "MN"), ("steel/smelter", "ST")]:
        sub = j[j["site_id"].str.startswith(ids) & (~j["is_incident"])]
        n_sites = sum(1 for s in sites if s.site_id.startswith(ids))
        rows.append([cls, n_sites, len(sub), "%.1f" % sub["frp_mw"].mean(),
                     "%.1f" % sub["frp_mw"].std(), "%.1f" % sub["frp_mw"].min(),
                     "%.1f" % sub["frp_mw"].max()])
    bg = j[j["origin"] == "background"]
    rows.append(["background (ag burn)", "-", len(bg), "%.1f" % bg["frp_mw"].mean(),
                 "%.1f" % bg["frp_mw"].std(), "%.1f" % bg["frp_mw"].min(),
                 "%.1f" % bg["frp_mw"].max()])
    inc = j[j["is_incident"]]
    rows.append(["INCIDENT detections", 4, len(inc), "%.1f" % inc["frp_mw"].mean(),
                 "%.1f" % inc["frp_mw"].std(), "%.1f" % inc["frp_mw"].min(),
                 "%.1f" % inc["frp_mw"].max()])
    print_table("Routine activity by class", 
                ["class", "sites", "detections", "mean FRP", "sd", "min", "max"], rows)

    irows = []
    for rec in incidents:
        n = int((truth["incident_id"] == rec["incident_id"]).sum())
        irows.append([rec["incident_id"], rec["label"],
                      rec["site_id"] or "(unregistered)",
                      rec["onset_utc"][:16].replace("T", " "),
                      "%.0f" % rec["baseline_frp_mw"], "%.0f" % rec["peak_frp_mw"], n])
    print_table("Injected incidents",
                ["id", "label", "site", "onset UTC", "base MW", "peak MW", "dets"], irows)

    daily = firms.assign(d=firms["acq_datetime"].str[:10]).groupby("d").size()
    print_table("Detection volume",
                ["metric", "value"],
                [["days covered", int(daily.shape[0])],
                 ["mean detections/day", "%.1f" % daily.mean()],
                 ["min day", "%d (%s)" % (daily.min(), daily.idxmin())],
                 ["max day", "%d (%s)" % (daily.max(), daily.idxmax())],
                 ["final day (%s)" % daily.index[-1], int(daily.iloc[-1])],
                 ["high confidence", int((firms["confidence"] == "high").sum())],
                 ["nominal confidence", int((firms["confidence"] == "nominal").sum())],
                 ["low confidence", int((firms["confidence"] == "low").sum())],
                 ["night / day", "%d / %d" % ((firms["daynight"] == "N").sum(),
                                              (firms["daynight"] == "D").sum())],
                 ["I2 nearest known site", "%.0f m (%s)" % nearest]])

    print_table("Files written", ["file", "rows", "bytes"],
                [[p.name,
                  {"firms_detections.csv": len(firms), "firms_detections.parquet": len(firms),
                   "ground_truth.csv": len(truth), "s5p_so2.csv": len(so2),
                   "s2_swir_index.csv": len(s2), "osm_sites.geojson": len(sites),
                   "incidents_truth.json": len(incidents)}.get(p.name, "-"),
                  p.stat().st_size] for p in written + [p_man]])

    print("\nAll values above are SYNTHETIC. No accuracy figures are claimed here;")
    print("ground_truth.csv + incidents_truth.json exist so real ones can be computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
