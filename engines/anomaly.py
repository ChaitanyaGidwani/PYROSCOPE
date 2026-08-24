"""Engine C -- ANOMALY.

Per-site robust anomaly detection. Two independent signals:

  z-score       How far this detection's FRP sits from *this site's own*
                history, in median-absolute-deviation units:
                    z = 0.6745 * (frp - median) / MAD
                The 0.6745 puts MAD on the same scale as a standard deviation
                for normally distributed data, so "z >= 5" keeps its usual
                meaning. Judging each site against itself is the whole point:
                60 MW is a quiet night at a smelter and a catastrophe at a
                brick kiln.

  centroid drift  How far this detection sits from the site's rolling
                centroid. A fixed installation does not move. Heat that
                migrates off the plant is either a spreading fire or a
                collapse -- I3 in the demo set is exactly this, and its FRP
                signal alone would not have tripped the z-score in time.

Robust statistics rather than mean/σ because the baseline is contaminated by
definition: the events we are hunting are in the history we are learning from.
A single 140 MW blowout moves a mean; it barely moves a median.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .geo import haversine_m

# Iglewicz-Hoaglin modified z-score constant: 0.6745 = Phi^-1(0.75).
MAD_SCALE = 0.6745
# Consistency constant turning a mean absolute deviation into a sigma estimate.
MEANAD_SCALE = 1.2533

Z_THRESHOLD = 5.0
DRIFT_THRESHOLD_M = 375.0
MIN_BASELINE_N = 12          # observations before Engine C is allowed an opinion
Z_CAP = 999.0                # keeps a zero-variance site out of JSON as `inf`
MAD_FLOOR_FRAC = 0.01        # 1% of the median, when a site is perfectly flat
MAD_FLOOR_ABS = 0.05         # MW


def robust_z(value: float, baseline: Sequence[float]):
    """Modified z-score of `value` against `baseline`.

    Returns (z, median, mad, mad_source). `mad_source` records which fallback
    produced the scale, because an alert justified by a floored MAD is weaker
    evidence than one justified by a real spread, and the analyst should be
    able to see which they are looking at.
    """
    arr = np.asarray(baseline, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan"), "empty"

    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    source = "mad"

    if mad <= 0.0:
        # Every retained sample is identical (common for a short baseline).
        mad = float(np.mean(np.abs(arr - med))) * MEANAD_SCALE
        source = "mean_abs_deviation"
    if mad <= 0.0:
        mad = max(abs(med) * MAD_FLOOR_FRAC, MAD_FLOOR_ABS)
        source = "floor"

    z = MAD_SCALE * (value - med) / mad
    return float(np.clip(z, -Z_CAP, Z_CAP)), med, mad, source


def centroid_drift_m(lon: float, lat: float, ref_lon: float, ref_lat: float) -> float:
    return haversine_m(lon, lat, ref_lon, ref_lat)


def evaluate(frp: float, lon: float, lat: float, site,
             z_threshold: float = Z_THRESHOLD,
             drift_threshold_m: float = DRIFT_THRESHOLD_M,
             min_baseline_n: int = MIN_BASELINE_N) -> Dict[str, Any]:
    """Score one detection against one site.

    `site` is a registry.SiteRecord (anything exposing `baseline()` and
    `rolling_centroid()` works).
    """
    baseline = site.baseline()
    n = int(len(baseline))
    ref_lon, ref_lat = site.rolling_centroid()
    drift = centroid_drift_m(lon, lat, ref_lon, ref_lat)

    if n < min_baseline_n:
        # Not enough history to make a claim. Saying "no anomaly" here would be
        # a fabricated negative, so the state is reported explicitly instead.
        return {
            "z_score": None, "mad": None, "median": None, "mad_source": "insufficient",
            "drift_m": round(drift, 1), "is_anomalous": False,
            "n_baseline": n, "baseline_ready": False, "trigger": None,
            "z_threshold": z_threshold, "drift_threshold_m": drift_threshold_m,
        }

    z, med, mad, source = robust_z(frp, baseline)
    z_hit = z >= z_threshold
    drift_hit = drift > drift_threshold_m
    trigger = ("both" if z_hit and drift_hit else
               "z_score" if z_hit else
               "centroid_drift" if drift_hit else None)

    return {
        "z_score": round(z, 3),
        "mad": round(mad, 4),
        "median": round(med, 3),
        "mad_source": source,
        "drift_m": round(drift, 1),
        "is_anomalous": bool(z_hit or drift_hit),
        "n_baseline": n,
        "baseline_ready": True,
        "trigger": trigger,
        "z_threshold": z_threshold,
        "drift_threshold_m": drift_threshold_m,
    }
