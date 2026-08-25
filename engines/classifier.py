"""Engine B -- CLASSIFIER.

Binary LightGBM model: industrial accident vs routine operation.

The model is only half of this module. The other half is `FeatureBuilder`,
which is the single place features are computed -- used identically by the
training replay and by the live router. Training/serving skew in a system like
this is silent and fatal: the classifier would score well offline and fire on
nothing real. One builder, one code path, no skew.

Every feature is computed *causally*: the builder only ever sees detections
that arrived before the one being scored. That is why training runs as a
replay rather than a vectorised pass over the whole table.

Explainability is a hard requirement (CLAUDE.md), so `classify` returns exact
TreeSHAP contributions -- LightGBM's `pred_contrib=True` -- not global gain
importances. An analyst needs to know why *this* alert fired, not which
feature matters on average.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .geo import haversine_m, haversine_m_vec

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_PATH = DATA / "engine_b_model.txt"
METRICS_PATH = DATA / "engine_b_metrics.json"

FEATURE_NAMES: List[str] = [
    "frp_mw",
    "frp_delta",              # FRP minus this site's rolling median
    "frp_ratio",              # FRP over this site's rolling median
    "brightness_ti4",
    "brightness_ti5",
    "ti4_minus_ti5",
    "hour_of_day",            # local solar hour (IST), not UTC
    "day_of_week",
    "density_3h",             # detections within 3 h and 2 km
    "dist_nearest_site_m",
    "site_is_flare",
    "site_is_kiln",
    "site_is_mine",
    "site_is_smelter",
    "site_is_unknown",
    "swir_nhi_delta",         # Sentinel-2 hotspot index vs its own history
    "so2_anomaly_flag",       # Sentinel-5P SO2 column anomaly at this cell
    "persistence",            # consecutive days this source has been burning
]
N_FEATURES = len(FEATURE_NAMES)

IST_OFFSET_H = 5.5
DENSITY_WINDOW_S = 3 * 3600
DENSITY_RADIUS_M = 2000.0
SO2_Z_THRESHOLD = 3.0
S2_MATCH_RADIUS_M = 2500.0
LABELS = {0: "routine", 1: "accident"}


# =========================================================================
# Ancillary layer lookups
# =========================================================================
class S2Index:
    """Nearest-target Sentinel-2 SWIR lookup.

    Matched spatially rather than by site_id on purpose: a detection that
    belongs to no registered site still sits on imagery, and that is exactly
    the case (a new fire) where the SWIR evidence matters most.
    """

    def __init__(self, df: Optional[pd.DataFrame]):
        self.ok = df is not None and len(df) > 0
        if not self.ok:
            return
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        self.tgt = df.groupby("site_id")[["lon", "lat"]].first()
        self.ids = list(self.tgt.index)
        self.lons = self.tgt["lon"].to_numpy()
        self.lats = self.tgt["lat"].to_numpy()
        self.series: Dict[str, pd.DataFrame] = {
            sid: g.sort_values("date")[["date", "nhi_swir", "valid"]].reset_index(drop=True)
            for sid, g in df.groupby("site_id")}
        self._cache: Dict[Tuple[float, float], Optional[str]] = {}

    def _nearest(self, lon: float, lat: float) -> Optional[str]:
        key = (round(lon, 3), round(lat, 3))
        if key in self._cache:
            return self._cache[key]
        d = haversine_m_vec(lon, lat, self.lons, self.lats)
        i = int(np.argmin(d))
        out = self.ids[i] if d[i] <= S2_MATCH_RADIUS_M else None
        self._cache[key] = out
        return out

    def nhi_delta(self, lon: float, lat: float, when: datetime) -> float:
        """Latest valid NHI at or before `when`, minus that target's prior median.

        Zero when there is no usable scene -- which the monsoon makes common,
        and which is honest: absence of imagery is not evidence of calm.
        """
        if not self.ok:
            return 0.0
        sid = self._nearest(lon, lat)
        if sid is None:
            return 0.0
        s = self.series[sid]
        d = when.date()
        past = s[(s["date"] <= d) & (s["valid"])]
        if len(past) < 2:
            return 0.0
        latest = float(past["nhi_swir"].iloc[-1])
        prior = past["nhi_swir"].iloc[:-1]
        return float(latest - prior.median())


class SO2Index:
    """Sentinel-5P SO2 anomaly per 0.1 deg cell, precomputed causally.

    For every (cell, date) the modified z-score is taken against that cell's
    own *earlier* history only. Comparing a cell to itself rather than to a
    regional mean is what stops every smelter cell reading as permanently
    anomalous.
    """

    def __init__(self, df: Optional[pd.DataFrame]):
        self.ok = df is not None and len(df) > 0
        self.z: Dict[Tuple[str, Any], float] = {}
        if not self.ok:
            return
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        for cell, g in df.groupby("cell_id"):
            g = g.sort_values("date")
            vals = g["so2_col_mol_m2"].to_numpy()
            dates = list(g["date"])
            for i in range(len(vals)):
                if i < 10:
                    self.z[(cell, dates[i])] = 0.0
                    continue
                hist = vals[:i]
                med = float(np.median(hist))
                mad = float(np.median(np.abs(hist - med))) or 1e-9
                self.z[(cell, dates[i])] = float(np.clip(
                    0.6745 * (vals[i] - med) / mad, -999, 999))
        lat0, lon0 = df["cell_lat"].min(), df["cell_lon"].min()
        self.lat0, self.lon0 = float(lat0), float(lon0)

    def anomaly(self, lon: float, lat: float, when: datetime) -> Tuple[int, float]:
        if not self.ok:
            return 0, 0.0
        i = int(round((lat - self.lat0) / 0.1))
        j = int(round((lon - self.lon0) / 0.1))
        z = self.z.get(("C%02d%02d" % (i, j), when.date()), 0.0)
        return (1 if z >= SO2_Z_THRESHOLD else 0), float(z)


# =========================================================================
# Feature builder -- the single source of truth for feature values
# =========================================================================
class FeatureBuilder:
    """Per-stream feature state over shared, read-only ancillary indexes.

    `s2_index` / `so2_index` let callers hand in prebuilt indexes. The SO2
    index precomputes a causal z-score for every (cell, date) pair, which is
    ~16k rows of work -- fine once at boot, wasteful per WebSocket connection.
    They are immutable after construction, so sharing them across concurrent
    replay sessions is safe; the mutable state (rolling windows, persistence
    runs) stays per-instance.
    """

    def __init__(self, registry, s2_df: Optional[pd.DataFrame] = None,
                 so2_df: Optional[pd.DataFrame] = None,
                 s2_index: Optional["S2Index"] = None,
                 so2_index: Optional["SO2Index"] = None):
        self.registry = registry
        self.s2 = s2_index if s2_index is not None else S2Index(s2_df)
        self.so2 = so2_index if so2_index is not None else SO2Index(so2_df)
        self._recent: deque = deque()                    # (t_s, lon, lat) for density
        self._runs: Dict[str, Tuple[Any, int]] = {}      # key -> (last_date, run_length)

    # ---- helpers ----
    def _density(self, t_s: float, lon: float, lat: float) -> int:
        while self._recent and self._recent[0][0] < t_s - DENSITY_WINDOW_S:
            self._recent.popleft()
        if not self._recent:
            return 0
        arr = np.asarray(self._recent, dtype=float)
        d = haversine_m_vec(lon, lat, arr[:, 1], arr[:, 2])
        return int(np.count_nonzero(d <= DENSITY_RADIUS_M))

    @staticmethod
    def _persistence_key(site_id: Optional[str], lon: float, lat: float) -> str:
        # Unmatched detections are tracked on a ~1 km cell so a fire that has
        # no site yet still accumulates a persistence history.
        return site_id if site_id else "cell:%.2f:%.2f" % (lon, lat)

    def _persistence(self, key: str, when: datetime) -> int:
        last, run = self._runs.get(key, (None, 0))
        return run if last is not None else 0

    # ---- public ----
    def context(self, det: Dict[str, Any]) -> Dict[str, Any]:
        """Everything Engines B and C need about the world around a detection."""
        lon, lat = float(det["lon"]), float(det["lat"])
        when: datetime = det["acq_datetime"]
        t_s = when.timestamp()

        nearest, dist_nearest = self.registry.nearest(lon, lat)
        matched = nearest is not None and dist_nearest <= self.registry.radius_m
        site, dist = (nearest, dist_nearest) if matched else (None, dist_nearest)
        site_id = site.site_id if site else None
        site_class = site.site_class if site else "unknown"

        med = (site.baseline_frp_median if site and len(site.baseline()) else None)
        if med is not None and math.isnan(med):
            med = None

        so2_flag, so2_z = self.so2.anomaly(lon, lat, when)
        local_h = (when + timedelta(hours=IST_OFFSET_H))

        return {
            "site": site,
            "site_id": site_id,
            "nearest_site_id": nearest.site_id if nearest else None,
            "site_class": site_class,
            "dist_site_m": None if site is None else float(dist),
            "dist_nearest_site_m": float(min(dist_nearest, 1e6)),
            "site_median_frp": med,
            "site_baseline_n": len(site.baseline()) if site else 0,
            "density_3h": self._density(t_s, lon, lat),
            "persistence": self._persistence(self._persistence_key(site_id, lon, lat), when),
            "swir_nhi_delta": self.s2.nhi_delta(lon, lat, when),
            "so2_anomaly_flag": so2_flag,
            "so2_z": round(so2_z, 2),
            "hour_of_day": local_h.hour + local_h.minute / 60.0,
            "day_of_week": local_h.weekday(),
        }

    def vector(self, det: Dict[str, Any], ctx: Dict[str, Any]) -> np.ndarray:
        frp = float(det["frp_mw"])
        med = ctx["site_median_frp"]
        ti4, ti5 = float(det["brightness_ti4"]), float(det["brightness_ti5"])
        cls = ctx["site_class"]
        return np.array([
            frp,
            0.0 if med is None else frp - med,
            1.0 if med is None else frp / max(med, 0.5),
            ti4, ti5, ti4 - ti5,
            ctx["hour_of_day"], float(ctx["day_of_week"]),
            float(ctx["density_3h"]),
            min(ctx["dist_nearest_site_m"], 50000.0),
            1.0 if cls == "flare" else 0.0,
            1.0 if cls == "kiln" else 0.0,
            1.0 if cls == "mine" else 0.0,
            1.0 if cls == "smelter" else 0.0,
            1.0 if cls in ("unknown", "unclassified", "emergent_fire") else 0.0,
            ctx["swir_nhi_delta"],
            float(ctx["so2_anomaly_flag"]),
            float(ctx["persistence"]),
        ], dtype=float)

    def observe(self, det: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        """Advance the builder's state past this detection. Call once, after scoring."""
        lon, lat = float(det["lon"]), float(det["lat"])
        when: datetime = det["acq_datetime"]
        self._recent.append((when.timestamp(), lon, lat))

        key = self._persistence_key(ctx["site_id"], lon, lat)
        day = when.date()
        last, run = self._runs.get(key, (None, 0))
        if last is None:
            self._runs[key] = (day, 1)
        elif day == last:
            self._runs[key] = (day, run)
        elif (day - last).days == 1:
            self._runs[key] = (day, run + 1)
        else:
            self._runs[key] = (day, 1)


# =========================================================================
# Model
# =========================================================================
class AccidentClassifier:
    """Thin wrapper over a LightGBM booster with SHAP-backed explanations."""

    def __init__(self, booster=None, threshold: float = 0.5):
        self.booster = booster
        self.threshold = threshold

    @classmethod
    def load(cls, model_path: Path = MODEL_PATH,
             metrics_path: Path = METRICS_PATH) -> "AccidentClassifier":
        import lightgbm as lgb
        if not Path(model_path).exists():
            raise FileNotFoundError(
                "Engine B model not found at %s. Train it first: make train" % model_path)
        thr = 0.5
        if Path(metrics_path).exists():
            thr = float(json.loads(Path(metrics_path).read_text())
                        .get("decision_threshold", 0.5))
        return cls(lgb.Booster(model_file=str(model_path)), threshold=thr)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.asarray(self.booster.predict(X)).ravel()

    def classify(self, detection: Dict[str, Any], site_ctx: Dict[str, Any],
                 features: Optional[np.ndarray] = None,
                 builder: Optional[FeatureBuilder] = None) -> Dict[str, Any]:
        """Score one detection.

        Returns {label, probability, top_features} where `top_features` are the
        three largest TreeSHAP contributions -- the exact per-prediction
        attributions, so the UI can state why this specific alert fired.
        """
        if features is None:
            if builder is None:
                raise ValueError("pass either `features` or a `builder` to compute them")
            features = builder.vector(detection, site_ctx)
        X = np.atleast_2d(np.asarray(features, dtype=float))

        p = float(self.predict_proba(X)[0])
        contrib = np.asarray(self.booster.predict(X, pred_contrib=True)).ravel()
        # Last element is the model's base (expected) value, not a feature.
        vals, base = contrib[:N_FEATURES], float(contrib[N_FEATURES])
        top = np.argsort(-np.abs(vals))[:3]

        return {
            "label": LABELS[int(p >= self.threshold)],
            "probability": round(p, 4),
            "threshold": self.threshold,
            "base_value": round(base, 4),
            "top_features": [{"feature": FEATURE_NAMES[i],
                              "value": round(float(X[0, i]), 4),
                              "contribution": round(float(vals[i]), 4)} for i in top],
        }


# =========================================================================
# Sentinel-2 CNN branch -- documented stub
# =========================================================================
def predict_s2_cnn(patch: Any) -> None:
    """Sentinel-2 EfficientNet branch. NOT IMPLEMENTED -- returns None.

    This is the seam for the PyTorch model on the architecture slide. It is a
    stub tonight, not a simplification pretending to be a model: it returns
    None so callers must handle "no CNN opinion" explicitly rather than
    silently consuming a fabricated score.

    Production contract, unchanged when the real model lands:
        patch  : np.ndarray (H, W, C) -- Sentinel-2 L2A chip centred on the
                 detection; bands B8A/B11/B12 at 20 m, typically 64x64.
        return : None, or {"p_accident": float in [0,1], "embedding": np.ndarray}

    The tabular LightGBM model already consumes the SWIR *index* derived from
    the same imagery (`swir_nhi_delta`), so the S2 signal is not absent from
    the system -- only the learned-representation branch is.
    """
    return None


# =========================================================================
# Metrics (computed by hand -- no sklearn needed at inference time)
# =========================================================================
def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "support_pos": int((y_true == 1).sum()), "support_neg": int((y_true == 0).sum())}


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true).astype(int)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# =========================================================================
# Training
# =========================================================================
LGB_PARAMS: Dict[str, Any] = {
    "objective": "binary",
    "metric": ["auc", "binary_logloss"],
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 10,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,          # with `deterministic`, makes training reproducible
}
NUM_ROUNDS = 250
INCIDENT_IDS = ("I1", "I2", "I3", "I4")


def collect_features(data_dir: Path = DATA) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Replay the detection stream and harvest the features the router sees.

    Runs the real router with Engine B disabled, so the registry grows and the
    baselines warm exactly as they will at inference time. This is slower than
    a vectorised pass and it is the reason the features are trustworthy.
    """
    from .registry import SiteRegistry
    from .router import Router, load_detections

    det = load_detections(data_dir / "firms_detections.csv")
    reg = SiteRegistry.from_osm(data_dir / "osm_sites.geojson")
    # Co-signals are optional: a real-data bundle has detections and a
    # registry but no Sentinel layers. The feature builder degrades those
    # columns to zero, which is the honest reading -- no imagery is not the
    # same as imagery showing nothing.
    s2 = (pd.read_csv(data_dir / "s2_swir_index.csv")
          if (data_dir / "s2_swir_index.csv").exists() else None)
    so2 = (pd.read_csv(data_dir / "s5p_so2.csv")
           if (data_dir / "s5p_so2.csv").exists() else None)

    router = Router(reg, classifier=None,
                    feature_builder=FeatureBuilder(reg, s2, so2),
                    log_features=True)
    router.replay(det)

    X = pd.DataFrame(np.vstack(router.feature_rows), columns=FEATURE_NAMES)
    meta = pd.DataFrame(router.feature_meta)
    truth = pd.read_csv(data_dir / "ground_truth.csv", keep_default_na=False)
    meta = meta.merge(truth[["id", "incident_id", "origin", "is_incident"]], on="id", how="left")
    y = meta["is_incident"].fillna(False).to_numpy().astype(int)

    order = np.argsort(meta["acq_datetime"].to_numpy())
    return (X.iloc[order].reset_index(drop=True), y[order],
            meta.iloc[order].reset_index(drop=True))


def _best_f1_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        m = binary_metrics(y, (p >= t).astype(int))
        if m["f1"] > best_f1:
            best_t, best_f1 = float(t), m["f1"]
    return round(best_t, 2), best_f1


def assign_folds(meta: pd.DataFrame) -> np.ndarray:
    """Leave-one-incident-out folds.

    Every incident's detections go entirely into one fold, so the model
    scoring them has never seen that incident *at all* -- not a single
    detection from it. Routine detections are split into four contiguous time
    blocks, one per fold, so every row in the dataset receives an out-of-fold
    prediction and the pooled confusion matrix covers everything.

    A random split would be indefensible here: detections from one incident are
    minutes apart at the same location, so scattering them across train and
    test measures memorisation. Even the obvious alternative -- a plain
    temporal split -- fails on this dataset, because with only four events it
    leaves entire incident *shapes* absent from training.
    """
    fold = np.full(len(meta), -1, dtype=int)
    inc = meta["incident_id"].fillna("").to_numpy()
    for k, iid in enumerate(INCIDENT_IDS):
        fold[inc == iid] = k
    routine = np.where(fold == -1)[0]                      # already time-sorted
    for k, chunk in enumerate(np.array_split(routine, len(INCIDENT_IDS))):
        fold[chunk] = k
    return fold


def train(data_dir: Path = DATA, model_path: Path = MODEL_PATH,
          metrics_path: Path = METRICS_PATH, verbose: bool = True) -> Dict[str, Any]:
    """Train Engine B and report honest out-of-fold numbers.

    Headline evaluation is leave-one-incident-out CV (see `assign_folds`).
    Each fold's decision threshold is chosen on that fold's *training* rows, so
    no test row influences its own label. Predictions are pooled into one
    confusion matrix over the full dataset.

    The shipped model is then trained on all four incidents, which is ordinary
    practice but must be stated plainly: the LOIO figures are the
    generalisation estimate, and the shipped model is not the model they
    describe. Router tests exercise wiring, not generalisation.
    """
    import lightgbm as lgb

    X, y, meta = collect_features(data_dir)
    folds = assign_folds(meta)
    inc = meta["incident_id"].fillna("").to_numpy()

    oof_p = np.zeros(len(X))
    oof_pred = np.zeros(len(X), dtype=int)
    fold_thresholds: List[float] = []
    fold_reports: List[Dict[str, Any]] = []

    for k, iid in enumerate(INCIDENT_IDS):
        te = folds == k
        tr = ~te
        ratio = float((y[tr] == 0).sum()) / max(int((y[tr] == 1).sum()), 1)
        params = dict(LGB_PARAMS, scale_pos_weight=ratio)
        bst = lgb.train(params, lgb.Dataset(X[tr], label=y[tr], feature_name=FEATURE_NAMES),
                        num_boost_round=NUM_ROUNDS)

        thr, _ = _best_f1_threshold(y[tr], np.asarray(bst.predict(X[tr])).ravel())
        fold_thresholds.append(thr)

        p = np.asarray(bst.predict(X[te])).ravel()
        oof_p[te] = p
        oof_pred[te] = (p >= thr).astype(int)

        m = binary_metrics(y[te], oof_pred[te])
        held = inc == iid
        fold_reports.append({
            "fold": k + 1, "held_out_incident": iid, "threshold": thr,
            "n_test": int(te.sum()), "n_train": int(tr.sum()),
            "incident_detections": int(held.sum()),
            "incident_recalled": int(oof_pred[held].sum()),
            "incident_recall": round(float(oof_pred[held].mean()) if held.sum() else 0.0, 4),
            "fold_metrics": m,
        })

    pooled = binary_metrics(y, oof_pred)
    pooled_auc = roc_auc(y, oof_p)

    # ---- shipped model: all data ----
    ratio = float((y == 0).sum()) / max(int(y.sum()), 1)
    final = lgb.train(dict(LGB_PARAMS, scale_pos_weight=ratio),
                      lgb.Dataset(X, label=y, feature_name=FEATURE_NAMES),
                      num_boost_round=NUM_ROUNDS)
    ship_thr = round(float(np.mean(fold_thresholds)), 2)
    final.save_model(str(model_path))

    gain = final.feature_importance(importance_type="gain")
    imp = sorted(zip(FEATURE_NAMES, gain), key=lambda kv: -kv[1])

    metrics = {
        "dataset": "SYNTHETIC (replayed). Every figure here is measured on this "
                   "dataset; none is transferable to real FIRMS data.",
        "model": "LightGBM binary, %d rounds" % NUM_ROUNDS,
        "evaluation": {
            "scheme": "leave-one-incident-out cross-validation, 4 folds",
            "note": "Each fold's model never saw a single detection from the held-out "
                    "incident. Routine detections are split into 4 contiguous time blocks.",
            "threshold_selected_on": "each fold's own training rows (max F1)",
            "fold_thresholds": fold_thresholds,
        },
        "out_of_fold": pooled,
        "out_of_fold_roc_auc": round(pooled_auc, 4),
        "per_fold": fold_reports,
        "shipped_model": {
            "trained_on": "all detections including all four incidents",
            "decision_threshold": ship_thr,
            "caveat": "The out-of-fold figures above describe the CV models, not this one. "
                      "Router tests verify wiring, not generalisation.",
        },
        "decision_threshold": ship_thr,
        "feature_gain": [{"feature": f, "gain": round(float(g), 2)} for f, g in imp],
        "caveats": [
            "Only four incidents exist, so each fold's estimate rests on a single event.",
            "The Sentinel-2 and Sentinel-5P layers were generated from the same ground "
            "truth as the labels, so their measured feature importance is optimistic by "
            "construction. Real imagery would be noisier.",
        ],
    }
    Path(metrics_path).write_text(json.dumps(metrics, indent=2) + "\n")

    if verbose:
        _print_report(metrics)
    return metrics


def _print_report(m: Dict[str, Any]) -> None:
    p = m["out_of_fold"]
    print("=" * 74)
    print("Engine B — LightGBM accident classifier")
    print("=" * 74)
    print("Dataset   : SYNTHETIC replayed demo data — all figures measured, none assumed")
    print("Evaluation: %s" % m["evaluation"]["scheme"])
    print("            Each fold's model saw ZERO detections from the held-out incident.")
    print("Threshold : chosen per fold on that fold's training rows (%s)"
          % ", ".join("%.2f" % t for t in m["evaluation"]["fold_thresholds"]))

    print("\nOUT-OF-FOLD PERFORMANCE  (pooled over all %d detections)"
          % (p["support_pos"] + p["support_neg"]))
    print("-" * 74)
    print("  precision %.3f   recall %.3f   F1 %.3f   ROC-AUC %.3f"
          % (p["precision"], p["recall"], p["f1"], m["out_of_fold_roc_auc"]))
    print("  support: %d accident / %d routine" % (p["support_pos"], p["support_neg"]))

    print("\n  confusion matrix (out-of-fold)")
    print("                     predicted routine   predicted accident")
    print("  actual routine     %17d   %18d" % (p["tn"], p["fp"]))
    print("  actual accident    %17d   %18d" % (p["fn"], p["tp"]))

    print("\n  per-incident recall, incident entirely unseen during that fold's training")
    print("  " + "-" * 70)
    for f in m["per_fold"]:
        fm = f["fold_metrics"]
        print("    %s  %3d/%3d detections recalled (%.2f)   fold precision %.2f  F1 %.2f"
              % (f["held_out_incident"], f["incident_recalled"], f["incident_detections"],
                 f["incident_recall"], fm["precision"], fm["f1"]))

    print("\nTOP FEATURES BY GAIN  (shipped model)")
    print("-" * 74)
    for row in m["feature_gain"][:8]:
        print("  %-22s %10.1f" % (row["feature"], row["gain"]))

    print("\nSHIPPED MODEL")
    print("-" * 74)
    print("  %s" % m["shipped_model"]["trained_on"])
    print("  decision threshold %.2f" % m["shipped_model"]["decision_threshold"])
    print("  %s" % m["shipped_model"]["caveat"])
    print("\nCAVEATS")
    for c in m["caveats"]:
        print("  - %s" % c)
    print("\nModel  : %s" % MODEL_PATH)
    print("Metrics: %s" % METRICS_PATH)


if __name__ == "__main__":
    train()
