"""The decision router.

Implements the CLAUDE.md flowchart branch for branch:

    New FIRMS hotspot ingested
    +- Within 375 m of a known site?
       |  YES -> inherit site class
       |         -> Engine C: site z-score (MAD) + centroid drift
       |            +- z >= 5.0 OR centroid drift?
       |            |  YES -> Engine B: industrial accident?
       |            |         +- YES -> ALERT DISPATCH
       |            |         +- NO  -> NORMAL LOGGING
       |            +- NO  -> NORMAL LOGGING
       +- NO  -> Engine A: ST-DBSCAN spatial cluster
                 +- detections >= minPts?
                    |  YES -> add to site registry, learn baseline
                    +- NO  -> Engine B classify -> accident ? ALERT : NORMAL LOGGING

Every terminal node emits an `AuditRecord`. Not just the alerts -- the routine
logs too, because "we looked at this and decided it was a brick kiln" is the
claim that has to survive scrutiny, and it is worthless without the numbers
that produced it. NTRO-style traceability means the audit trail is the
product, not a debug artefact.

The router is a *streaming* replay: it processes detections in time order and
only ever sees the past. Sites appear mid-stream as Engine A finds them, and
baselines are learned as they go.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import anomaly
from .classifier import FeatureBuilder
from .registry import (EPS_SPATIAL_M, EPS_TEMPORAL_S, MIN_PTS, ClusterBuffer,
                       SiteRegistry)

OUTCOME_ALERT = "ALERT"
OUTCOME_REGISTRY_ADD = "REGISTRY_ADD"
OUTCOME_NORMAL_LOG = "NORMAL_LOG"


@dataclass
class Thresholds:
    """Demo-tunable, defaults from CLAUDE.md."""
    site_radius_m: float = EPS_SPATIAL_M        # 375 m = VIIRS pixel footprint
    z_score: float = anomaly.Z_THRESHOLD        # 5.0
    min_pts: int = MIN_PTS                      # 5
    drift_m: float = anomaly.DRIFT_THRESHOLD_M  # 375 m
    eps_temporal_s: float = EPS_TEMPORAL_S      # 48 h
    min_baseline_n: int = anomaly.MIN_BASELINE_N

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AuditRecord:
    detection_id: str
    timestamp: str
    path: List[str] = field(default_factory=list)
    engine_calls: List[Dict[str, Any]] = field(default_factory=list)
    thresholds_applied: Dict[str, Any] = field(default_factory=dict)
    values_observed: Dict[str, Any] = field(default_factory=dict)
    outcome: str = OUTCOME_NORMAL_LOG
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_jsonable)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, datetime):
        return o.isoformat().replace("+00:00", "Z")
    raise TypeError(repr(o))


def _n(x, nd: int = 3):
    """Round for the audit trail, tolerating None/NaN."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return None if f != f else round(f, nd)


def _drivers(clf_result: Dict[str, Any]) -> str:
    return ", ".join(f["feature"] for f in clf_result.get("top_features", [])) or "no attribution"


class Router:
    """Wires Engines A, B and C together per the flowchart."""

    def __init__(self, registry: SiteRegistry, classifier=None,
                 feature_builder: Optional[FeatureBuilder] = None,
                 thresholds: Optional[Thresholds] = None,
                 log_features: bool = False):
        self.t = thresholds or Thresholds()
        self.registry = registry
        self.registry.radius_m = self.t.site_radius_m
        self.classifier = classifier
        self.fb = feature_builder or FeatureBuilder(registry)
        self.buffer = ClusterBuffer(eps_m=self.t.site_radius_m,
                                    eps_seconds=self.t.eps_temporal_s,
                                    min_pts=self.t.min_pts)
        self.audits: List[AuditRecord] = []
        self.alerts: List[AuditRecord] = []
        self.log_features = log_features
        self.feature_rows: List[np.ndarray] = []
        self.feature_meta: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------
    def _classify(self, det, ctx, feats) -> Optional[Dict[str, Any]]:
        """Engine B. Returns None when no model is loaded (feature-collection pass)."""
        if self.classifier is None:
            return None
        return self.classifier.classify(det, ctx, features=feats)

    # -----------------------------------------------------------------
    def process(self, det: Dict[str, Any]) -> AuditRecord:
        lon, lat = float(det["lon"]), float(det["lat"])
        frp = float(det["frp_mw"])
        when: datetime = det["acq_datetime"]

        ctx = self.fb.context(det)
        feats = self.fb.vector(det, ctx)
        if self.log_features:
            self.feature_rows.append(feats)
            self.feature_meta.append({"id": det["id"], "acq_datetime": when,
                                      "site_id": ctx["site_id"],
                                      "matched": ctx["site"] is not None})

        rec = AuditRecord(
            detection_id=str(det["id"]),
            timestamp=when.isoformat().replace("+00:00", "Z"),
            path=["hotspot_ingested"],
            thresholds_applied=self.t.as_dict(),
            values_observed={
                "frp_mw": _n(frp, 1),
                "brightness_ti4": _n(det.get("brightness_ti4"), 2),
                "brightness_ti5": _n(det.get("brightness_ti5"), 2),
                "confidence": det.get("confidence"),
                "dist_nearest_site_m": _n(ctx["dist_nearest_site_m"], 1),
                "density_3h": ctx["density_3h"],
                "persistence_days": ctx["persistence"],
                "so2_z": ctx["so2_z"],
                "swir_nhi_delta": _n(ctx["swir_nhi_delta"], 4),
            },
        )

        site = ctx["site"]
        if site is not None:
            self._known_site_branch(det, ctx, feats, rec, site, lon, lat, frp, when)
        else:
            self._discovery_branch(det, ctx, feats, rec, lon, lat, frp, when)

        self.fb.observe(det, ctx)
        self.audits.append(rec)
        if rec.outcome == OUTCOME_ALERT:
            self.alerts.append(rec)
        return rec

    # -----------------------------------------------------------------
    # YES branch: within 375 m of a known site
    # -----------------------------------------------------------------
    def _known_site_branch(self, det, ctx, feats, rec, site, lon, lat, frp, when) -> None:
        rec.path.append("site_match:%s" % site.site_id)
        rec.path.append("inherit_class:%s" % site.site_class)
        rec.values_observed["site_id"] = site.site_id
        rec.values_observed["site_class"] = site.site_class
        rec.values_observed["dist_to_site_m"] = _n(ctx["dist_site_m"], 1)

        c = anomaly.evaluate(frp, lon, lat, site,
                             z_threshold=self.t.z_score,
                             drift_threshold_m=self.t.drift_m,
                             min_baseline_n=self.t.min_baseline_n)
        rec.engine_calls.append({"engine": "C", "name": "anomaly", "result": c})
        rec.values_observed.update({
            "z_score": c["z_score"], "mad": c["mad"], "baseline_median_frp": c["median"],
            "drift_m": c["drift_m"], "baseline_n": c["n_baseline"],
            "mad_source": c["mad_source"],
        })

        anomalous = bool(c["is_anomalous"])

        if not c["baseline_ready"]:
            rec.path.append("engine_c_baseline_warmup")
            rec.outcome = OUTCOME_NORMAL_LOG
            rec.reason = (
                "Site %s (%s) has only %d baseline observations (minimum %d), so Engine C "
                "withheld a z-score; detection logged for audit at FRP %.1f MW."
                % (site.site_id, site.site_class, c["n_baseline"],
                   self.t.min_baseline_n, frp))

        elif anomalous:
            rec.path.append("engine_c_trigger:%s" % c["trigger"])
            trig = []
            if c["trigger"] in ("z_score", "both"):
                trig.append("z-score %.1f exceeded threshold %.1f"
                            % (c["z_score"], self.t.z_score))
            if c["trigger"] in ("centroid_drift", "both"):
                trig.append("centroid drift %.0f m exceeded threshold %.0f m"
                            % (c["drift_m"], self.t.drift_m))
            trig_txt = " and ".join(trig)

            b = self._classify(det, ctx, feats)
            if b is None:
                rec.path.append("engine_b_skipped")
                rec.outcome = OUTCOME_NORMAL_LOG
                rec.reason = ("%s at site %s (%s); Engine B not loaded, no verdict."
                              % (trig_txt.capitalize(), site.site_id, site.site_class))
            else:
                rec.engine_calls.append({"engine": "B", "name": "classifier", "result": b})
                rec.values_observed["classifier_probability"] = b["probability"]
                if b["label"] == "accident":
                    rec.path.append("engine_b_accident")
                    rec.outcome = OUTCOME_ALERT
                    rec.reason = (
                        "%s at site %s (%s); classifier returned accident with probability "
                        "%.2f driven by %s."
                        % (trig_txt.capitalize(), site.site_id, site.site_class,
                           b["probability"], _drivers(b)))
                else:
                    rec.path.append("engine_b_routine")
                    rec.outcome = OUTCOME_NORMAL_LOG
                    rec.reason = (
                        "%s at site %s (%s), but classifier returned routine with "
                        "probability %.2f driven by %s; logged, no alert."
                        % (trig_txt.capitalize(), site.site_id, site.site_class,
                           b["probability"], _drivers(b)))
        else:
            rec.path.append("engine_c_within_baseline")
            rec.outcome = OUTCOME_NORMAL_LOG
            rec.reason = (
                "FRP %.1f MW is routine for site %s (%s): z-score %.1f below threshold %.1f "
                "and centroid drift %.0f m below %.0f m (baseline median %.1f MW from %d "
                "observations)."
                % (frp, site.site_id, site.site_class, c["z_score"], self.t.z_score,
                   c["drift_m"], self.t.drift_m, c["median"], c["n_baseline"]))

        # Anomalous detections are withheld from the baseline they were judged
        # against; otherwise a sustained event launders itself into "normal".
        site.observe(lon, lat, frp, when, update_baseline=not anomalous,
                     night=det.get("daynight") == "N")
        if site.maybe_relabel():
            rec.path.append("registry_reclassified:%s->%s" % (site.site_id, site.site_class))
            rec.values_observed["site_class_revised_to"] = site.site_class

    # -----------------------------------------------------------------
    # NO branch: nothing known within 375 m -> Engine A
    # -----------------------------------------------------------------
    def _discovery_branch(self, det, ctx, feats, rec, lon, lat, frp, when) -> None:
        rec.path.append("no_site_within_%.0fm" % self.t.site_radius_m)
        near_txt = ("nearest is %s at %.0f m"
                    % (ctx["nearest_site_id"], ctx["dist_nearest_site_m"])
                    if ctx["nearest_site_id"] else "registry is empty")

        t_s = when.timestamp()
        self.buffer.add(str(det["id"]), lon, lat, t_s, frp, det.get("daynight") == "N")
        idx = self.buffer.neighbours(lon, lat, t_s)   # includes this detection
        n_cluster = int(len(idx))

        rec.engine_calls.append({"engine": "A", "name": "st_dbscan", "result": {
            "cluster_size": n_cluster, "min_pts": self.t.min_pts,
            "eps_spatial_m": self.t.site_radius_m, "eps_temporal_h": self.t.eps_temporal_s / 3600,
            "is_core_point": n_cluster >= self.t.min_pts}})
        rec.values_observed["cluster_size"] = n_cluster

        if n_cluster >= self.t.min_pts:
            rec.path.append("engine_a_cluster_formed")
            cluster = self.buffer.form_cluster(idx)
            clon, clat = cluster["centroid"]
            new = self.registry.add_discovered(clon, clat, cluster["site_class"],
                                               cluster["hull"], cluster["votes"])
            # Learn the baseline from every member of the founding cluster.
            for m_lon, m_lat, m_frp, m_t in zip(cluster["lons"], cluster["lats"],
                                                cluster["frp"], cluster["times"]):
                new.observe(float(m_lon), float(m_lat), float(m_frp),
                            datetime.fromtimestamp(float(m_t), tz=when.tzinfo))
            self.buffer.drop(idx)

            rec.path.append("registry_add:%s" % new.site_id)
            rec.engine_calls[-1]["result"]["assigned_class"] = cluster["site_class"]
            rec.engine_calls[-1]["result"]["class_votes"] = cluster["votes"]
            rec.engine_calls[-1]["result"]["signature"] = {k: _n(v) for k, v in
                                                           cluster["signature"].items()}
            rec.values_observed["new_site_id"] = new.site_id
            rec.values_observed["new_site_class"] = new.site_class
            rec.values_observed["baseline_median_frp"] = _n(new.baseline_frp_median)
            rec.outcome = OUTCOME_REGISTRY_ADD
            rec.reason = (
                "No known site within %.0f m (%s); Engine A clustered %d detections within "
                "%.0f m and %.0f h (minPts %d) and registered new site %s classified %s; "
                "baseline learned from %d detections, median FRP %.1f MW."
                % (self.t.site_radius_m, near_txt, n_cluster, self.t.site_radius_m,
                   self.t.eps_temporal_s / 3600, self.t.min_pts, new.site_id,
                   new.site_class, len(new.baseline()), new.baseline_frp_median))
        else:
            rec.path.append("engine_a_below_minpts")
            b = self._classify(det, ctx, feats)
            if b is None:
                rec.path.append("engine_b_skipped")
                rec.outcome = OUTCOME_NORMAL_LOG
                rec.reason = ("No known site within %.0f m (%s); Engine A found %d detection(s), "
                              "below minPts %d; Engine B not loaded."
                              % (self.t.site_radius_m, near_txt, n_cluster, self.t.min_pts))
                return
            rec.engine_calls.append({"engine": "B", "name": "classifier", "result": b})
            rec.values_observed["classifier_probability"] = b["probability"]
            if b["label"] == "accident":
                rec.path.append("engine_b_accident")
                rec.outcome = OUTCOME_ALERT
                rec.reason = (
                    "No known site within %.0f m (%s); Engine A found %d detection(s), below "
                    "minPts %d, so no site was registered; classifier returned accident with "
                    "probability %.2f driven by %s."
                    % (self.t.site_radius_m, near_txt, n_cluster, self.t.min_pts,
                       b["probability"], _drivers(b)))
            else:
                rec.path.append("engine_b_routine")
                rec.outcome = OUTCOME_NORMAL_LOG
                rec.reason = (
                    "No known site within %.0f m (%s); Engine A found %d detection(s), below "
                    "minPts %d; classifier returned routine with probability %.2f driven by "
                    "%s; logged, no alert."
                    % (self.t.site_radius_m, near_txt, n_cluster, self.t.min_pts,
                       b["probability"], _drivers(b)))

    # -----------------------------------------------------------------
    def replay(self, detections: pd.DataFrame) -> List[AuditRecord]:
        """Process a whole detection table in acquisition order."""
        df = detections.sort_values("acq_datetime", kind="mergesort")
        for row in df.to_dict("records"):
            self.process(row)
        return self.audits

    # -----------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        out = {"detections": len(self.audits), "alerts": 0,
               "registry_adds": 0, "normal_logs": 0}
        for a in self.audits:
            out[{"ALERT": "alerts", "REGISTRY_ADD": "registry_adds",
                 "NORMAL_LOG": "normal_logs"}[a.outcome]] += 1
        out["sites_total"] = len(self.registry.sites)
        out["sites_discovered"] = sum(1 for s in self.registry.sites.values()
                                      if s.source == "discovered")
        return out


# ---------------------------------------------------------------------
def load_detections(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["acq_datetime"] = [ts.to_pydatetime()
                          for ts in pd.to_datetime(df["acq_datetime"], utc=True)]
    return df
