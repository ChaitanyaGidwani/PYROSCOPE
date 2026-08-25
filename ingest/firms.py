"""NASA FIRMS adapter — real VIIRS 375 m active-fire detections.

Two modes, one code path:

  history(...)  fetch a date window, chunked and cached to disk
  latest(...)   fetch the most recent day, for live polling

Follows the contract in this package's docstring: fetch once, cache to
``data/cache/firms/``, replay from cache thereafter. A network failure falls
back to whatever is cached rather than raising, because the demo runs with the
network unplugged and a missing NRT chunk must not take the console down.

The map key is a credential. It is read from $FIRMS_MAP_KEY or the gitignored
``.firms_key`` file, never hard-coded and never logged.

Real FIRMS field names differ from PYROSCOPE's internal schema; `to_pyroscope`
is the only place that mapping lives.
"""
from __future__ import annotations

import io
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "firms"
API = "https://firms.modaps.eosdis.nasa.gov/api"

# This key tier caps a single request at 5 days.
MAX_DAY_RANGE = 5
# VIIRS 375 m products. SNPP and NOAA-20/21 fly the same orbit minutes apart,
# so using all three roughly triples revisit density.
DEFAULT_SOURCES = ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT")
SATELLITE_CODE = {"VIIRS_SNPP_NRT": "N", "VIIRS_NOAA20_NRT": "N20",
                  "VIIRS_NOAA21_NRT": "N21", "VIIRS_SNPP_SP": "N",
                  "VIIRS_NOAA20_SP": "N20"}

PYROSCOPE_COLUMNS = ["id", "lat", "lon", "acq_datetime", "frp_mw", "brightness_ti4",
                     "brightness_ti5", "confidence", "satellite", "scan", "track",
                     "daynight"]

_CONF_LETTER = {"l": "low", "n": "nominal", "h": "high"}


def _confidence_class(v) -> str:
    """VIIRS: 'l'/'n'/'h'. MODIS: 0-100. Normalise both to low/nominal/high."""
    s = str(v).strip().lower()
    if s in _CONF_LETTER:
        return _CONF_LETTER[s]
    if s in ("low", "nominal", "high"):
        return s
    try:
        n = float(s)
    except (TypeError, ValueError):
        return "nominal"
    return "low" if n < 30 else "high" if n >= 80 else "nominal"


class MapKeyMissing(RuntimeError):
    pass


def map_key(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit.strip()
    env = os.environ.get("FIRMS_MAP_KEY")
    if env:
        return env.strip()
    f = ROOT / ".firms_key"
    if f.exists():
        return f.read_text().strip()
    raise MapKeyMissing(
        "No FIRMS map key. Put it in .firms_key (gitignored) or set "
        "FIRMS_MAP_KEY. Free key: https://firms.modaps.eosdis.nasa.gov/api/map_key/")


@dataclass(frozen=True)
class BBox:
    west: float
    south: float
    east: float
    north: float

    def as_param(self) -> str:
        return f"{self.west},{self.south},{self.east},{self.north}"

    def slug(self) -> str:
        return "%.3f_%.3f_%.3f_%.3f" % (self.west, self.south, self.east, self.north)


# --------------------------------------------------------------------------
def _get(url: str, timeout: int = 120) -> Optional[str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError):
        return None


def availability(key: Optional[str] = None) -> pd.DataFrame:
    """Which products cover which dates. Cheap, and worth checking before a
    long history pull: NRT products only reach back a few months."""
    txt = _get(f"{API}/data_availability/csv/{map_key(key)}/all")
    if txt is None:
        return pd.DataFrame(columns=["data_id", "min_date", "max_date"])
    return pd.read_csv(io.StringIO(txt))


def _chunk_path(source: str, bbox: BBox, start: date, days: int) -> Path:
    return CACHE / bbox.slug() / source / f"{start.isoformat()}_{days}d.csv"


def _fetch_chunk(source: str, bbox: BBox, start: date, days: int,
                 key: str, refresh: bool = False) -> pd.DataFrame:
    """One cached request. Returns an empty frame for a genuinely empty window
    (monsoon cloud produces plenty of those) as well as for an unreachable API."""
    path = _chunk_path(source, bbox, start, days)
    if path.exists() and not refresh:
        return pd.read_csv(path) if path.stat().st_size > 0 else pd.DataFrame()

    url = f"{API}/area/csv/{key}/{source}/{bbox.as_param()}/{days}/{start.isoformat()}"
    txt = _get(url)
    if txt is None:
        return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    if txt.lstrip().lower().startswith(("invalid", "<!doctype", "<html")):
        return pd.DataFrame()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt)
    body = txt.strip()
    if not body or len(body.splitlines()) <= 1:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(txt))


def history(bbox: BBox, start: date, end: date,
            sources: Sequence[str] = DEFAULT_SOURCES,
            key: Optional[str] = None, refresh: bool = False,
            polite_delay: float = 0.8, progress: bool = True) -> pd.DataFrame:
    """Every detection in `bbox` between `start` and `end`, inclusive.

    Chunked at the API's 5-day limit and cached per chunk, so a re-run is
    free and works offline.
    """
    k = map_key(key)
    frames: List[pd.DataFrame] = []
    total_chunks = 0
    for source in sources:
        cursor = start
        while cursor <= end:
            days = min(MAX_DAY_RANGE, (end - cursor).days + 1)
            df = _fetch_chunk(source, bbox, cursor, days, k, refresh=refresh)
            total_chunks += 1
            if len(df):
                df = df.copy()
                df["_source"] = source
                frames.append(df)
            if progress and total_chunks % 6 == 0:
                print(f"    ...{total_chunks} chunks, {sum(len(f) for f in frames)} rows")
            cursor += timedelta(days=days)
            time.sleep(polite_delay)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


_AVAIL_CACHE: dict = {"at": 0.0, "map": {}}


def _latest_available(source: str, key: str, ttl_s: float = 1800) -> Optional[date]:
    """Most recent date this product actually has data for.

    Necessary, not defensive: omitting the date makes the area API default to
    *today*, and NRT runs hours behind. A live poller asking for today gets an
    empty response forever and looks exactly like a working, quiet feed.
    """
    now = time.time()
    if now - _AVAIL_CACHE["at"] > ttl_s or not _AVAIL_CACHE["map"]:
        txt = _get(f"{API}/data_availability/csv/{key}/all", timeout=60)
        if txt:
            try:
                df = pd.read_csv(io.StringIO(txt))
                _AVAIL_CACHE["map"] = dict(zip(df["data_id"], df["max_date"]))
                _AVAIL_CACHE["at"] = now
            except Exception:
                pass
    raw = _AVAIL_CACHE["map"].get(source)
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw), "%Y-%m-%d").date()
    except ValueError:
        return None


def latest(bbox: BBox, sources: Sequence[str] = DEFAULT_SOURCES,
           key: Optional[str] = None, days: int = 2) -> pd.DataFrame:
    """The most recent available NRT detections. This is the live-polling call.

    NRT latency is roughly 3 hours from overpass, so polling faster than about
    every 15 minutes only adds load without adding data. `days` covers the
    trailing edge, since the newest date is usually still filling in.
    """
    k = map_key(key)
    frames = []
    for source in sources:
        end = _latest_available(source, k)
        if end is None:
            continue
        span = max(1, min(MAX_DAY_RANGE, days))
        start = end - timedelta(days=span - 1)
        url = (f"{API}/area/csv/{k}/{source}/{bbox.as_param()}/{span}/"
               f"{start.isoformat()}")
        txt = _get(url)
        if not txt or len(txt.strip().splitlines()) <= 1:
            continue
        df = pd.read_csv(io.StringIO(txt))
        df["_source"] = source
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------
def to_pyroscope(df: pd.DataFrame, id_prefix: str = "FRM") -> pd.DataFrame:
    """Map real FIRMS columns onto the internal schema.

    Real FIRMS:  latitude longitude bright_ti4 bright_ti5 frp acq_date acq_time
    PYROSCOPE:   lat      lon       brightness_ti4 brightness_ti5 frp_mw acq_datetime

    `acq_time` arrives as HHMM without zero padding ("637" means 06:37 UTC),
    which is a reliable way to corrupt a timeline if taken at face value.
    """
    if df is None or not len(df):
        return pd.DataFrame(columns=PYROSCOPE_COLUMNS)

    d = df.copy()
    hhmm = d["acq_time"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(4)
    stamp = pd.to_datetime(d["acq_date"].astype(str) + hhmm, format="%Y-%m-%d%H%M",
                           utc=True, errors="coerce")

    out = pd.DataFrame({
        "lat": pd.to_numeric(d["latitude"], errors="coerce").round(5),
        "lon": pd.to_numeric(d["longitude"], errors="coerce").round(5),
        "acq_datetime": stamp,
        "frp_mw": pd.to_numeric(d["frp"], errors="coerce"),
        "brightness_ti4": pd.to_numeric(d["bright_ti4"], errors="coerce"),
        "brightness_ti5": pd.to_numeric(d["bright_ti5"], errors="coerce"),
        # VIIRS ships confidence as a single letter; the engines and the UI
        # expect the spelled-out class. MODIS uses 0-100 instead, hence the
        # numeric fallback.
        "confidence": d["confidence"].map(_confidence_class),
        "satellite": (d["_source"].map(SATELLITE_CODE)
                      if "_source" in d else d.get("satellite", "N")),
        "scan": pd.to_numeric(d.get("scan"), errors="coerce"),
        "track": pd.to_numeric(d.get("track"), errors="coerce"),
        "daynight": d.get("daynight", "D").astype(str).str.upper().str[0],
    }).dropna(subset=["lat", "lon", "acq_datetime", "frp_mw"])

    # The three satellites overlap; identical pixel + identical timestamp is a
    # duplicate, not two fires.
    out = out.drop_duplicates(subset=["lat", "lon", "acq_datetime", "satellite"])
    out = out.sort_values("acq_datetime", kind="mergesort").reset_index(drop=True)
    out.insert(0, "id", [f"{id_prefix}-{i + 1:06d}" for i in range(len(out))])
    out["acq_datetime"] = out["acq_datetime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out[PYROSCOPE_COLUMNS]
