"""Application state: the loaded dataset, the baseline replay, and analyst actions.

One full router replay runs at boot (~4 s). Its results back every REST
endpoint, which means no screen is ever empty -- a hard requirement for the
demo, where an unpopulated panel is a failed screenshot. The WebSocket does
*not* reuse this replay: each live session gets its own registry and router so
that watching the stream genuinely re-runs the engines rather than replaying a
recording.

The expensive, immutable pieces (SO2 and S2 indexes, the LightGBM booster, the
SQLite store) are built once and shared.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from engines.classifier import (S2Index, SO2Index, AccidentClassifier, FeatureBuilder,
                                MODEL_PATH, METRICS_PATH)
from engines.registry import SiteRegistry
from engines.router import OUTCOME_ALERT, OUTCOME_REGISTRY_ADD, Router, load_detections

from .spatial import SpatialStore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ACKS_PATH = DATA / "alert_acks.json"

# How far before an incident's onset a bookmark drops the presenter. Long
# enough to show the site behaving normally first, short enough that the wait
# on stage is a few seconds.
BOOKMARK_LEAD_IN = timedelta(hours=3)

BOOKMARK_LABELS = {
    "I1": ("flare-blowout", "Flare blowout",
           "FRP steps 12 -> 140 MW at a low-variance flare. Engine C, z-score."),
    "I2": ("mine-fire", "Mine fire (new site)",
           "Persistent fire 28 km from any known site. Engine A discovers and registers it."),
    "I3": ("kiln-collapse", "Kiln collapse",
           "Output collapses, then the fire migrates 620 m and spikes. Engine C, centroid drift."),
    "I4": ("smelter-breach", "Smelter breach",
           "Modest z-score at a hot site, carried by the Sentinel-5P SO2 co-signal."),
}


@dataclass
class Ack:
    alert_id: str
    acknowledged_at: str
    analyst: str
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"acknowledged": True, "acknowledged_at": self.acknowledged_at,
                "analyst": self.analyst, "note": self.note}


class AppState:
    def __init__(self, data_dir: Path = DATA):
        self.data_dir = Path(data_dir)
        self.ready = False
        self.load_error: Optional[str] = None
        self._lock = threading.Lock()
        self.acks: Dict[str, Ack] = {}

    # -----------------------------------------------------------------
    def load(self) -> None:
        d = self.data_dir
        # S2/S5P are co-signals, not prerequisites. A real-data bundle has the
        # detections and the registry but no ancillary layers, and the feature
        # builder already degrades to zero for a missing index -- which is the
        # honest behaviour: absence of imagery is not evidence of calm.
        missing = [f for f in ("firms_detections.csv", "osm_sites.geojson")
                   if not (d / f).exists()]
        if missing:
            self.load_error = ("Missing dataset files: %s. Run `make data`."
                               % ", ".join(missing))
            raise FileNotFoundError(self.load_error)
        if not MODEL_PATH.exists():
            self.load_error = "Engine B model not found. Run `make train`."
            raise FileNotFoundError(self.load_error)

        self.detections = load_detections(d / "firms_detections.csv")
        self.store = SpatialStore.from_csv(d / "firms_detections.csv")
        self.window_start, self.window_end = self.store.time_bounds()

        # Shared, immutable across replay sessions.
        self.s2_df = (pd.read_csv(d / "s2_swir_index.csv")
                      if (d / "s2_swir_index.csv").exists() else None)
        self.so2_df = (pd.read_csv(d / "s5p_so2.csv")
                       if (d / "s5p_so2.csv").exists() else None)
        self.s2_index = S2Index(self.s2_df)
        self.so2_index = SO2Index(self.so2_df)
        self.classifier = AccidentClassifier.load()

        self.incidents = ({r["incident_id"]: r for r in json.loads(
            (d / "incidents_truth.json").read_text())["incidents"]}
            if (d / "incidents_truth.json").exists() else {})
        self.truth = (pd.read_csv(d / "ground_truth.csv", keep_default_na=False)
                      .set_index("id") if (d / "ground_truth.csv").exists() else None)
        self.metrics = (json.loads(METRICS_PATH.read_text())
                        if METRICS_PATH.exists() else {})

        # Baseline replay -> everything REST serves.
        self.registry = SiteRegistry.from_osm(d / "osm_sites.geojson")
        self.router = Router(self.registry, classifier=self.classifier,
                             feature_builder=self.new_feature_builder(self.registry))
        self.router.replay(self.detections)
        self.audits = self.router.audits
        self.audit_by_id = {a.detection_id: a for a in self.audits}
        self.alerts = sorted(self.router.alerts, key=lambda a: a.timestamp, reverse=True)
        self.registry_adds = [a for a in self.audits if a.outcome == OUTCOME_REGISTRY_ADD]

        self._build_site_series()
        self._load_acks()
        self.ready = True

    # -----------------------------------------------------------------
    def _build_site_series(self) -> None:
        """Per-site FRP history, assembled from the audit trail.

        Site attribution is whatever the router decided at the time, so this
        series is exactly what Engine C was scoring against -- not a
        recomputed after-the-fact join that might disagree with the alert.
        """
        coords = {r["id"]: (r["lon"], r["lat"]) for r in self.store.conn.execute(
            "SELECT id, lon, lat FROM detections")}
        self.site_series: Dict[str, List[Dict[str, Any]]] = {}
        for a in self.audits:
            sid = a.values_observed.get("site_id") or a.values_observed.get("new_site_id")
            if not sid:
                continue
            lon, lat = coords.get(a.detection_id, (None, None))
            self.site_series.setdefault(sid, []).append({
                "detection_id": a.detection_id,
                "t": a.timestamp,
                "frp_mw": a.values_observed.get("frp_mw"),
                "z_score": a.values_observed.get("z_score"),
                "drift_m": a.values_observed.get("drift_m"),
                "outcome": a.outcome,
                "lon": lon, "lat": lat,
            })
        for v in self.site_series.values():
            v.sort(key=lambda r: r["t"])

    def site_detail(self, site_id: str) -> Optional[Dict[str, Any]]:  # noqa: C901
        """Everything the detail panel plots: FRP history, the baseline band,
        the alert instants, and the two co-signals."""
        site = self.registry.sites.get(site_id)
        if site is None:
            return None
        series = self.site_series.get(site_id, [])

        # Sentinel-2 SWIR at the nearest imaged target.
        swir: List[Dict[str, Any]] = []
        tgt = (self.s2_index._nearest(site.centroid_lon, site.centroid_lat)
               if self.s2_index.ok and self.s2_df is not None else None)
        if tgt:
            sub = self.s2_df[self.s2_df["site_id"] == tgt].sort_values("date")
            swir = [{"date": r.date, "nhi_swir": float(r.nhi_swir),
                     "nbr": float(r.nbr), "valid": bool(r.valid),
                     "cloud_pct": float(r.cloud_pct)} for r in sub.itertuples()]

        # Sentinel-5P SO2 for the cell containing the site.
        so2: List[Dict[str, Any]] = []
        if self.so2_index.ok:
            i = int(round((site.centroid_lat - self.so2_index.lat0) / 0.1))
            j = int(round((site.centroid_lon - self.so2_index.lon0) / 0.1))
            cell = "C%02d%02d" % (i, j)
            sub = self.so2_df[self.so2_df["cell_id"] == cell].sort_values("date")
            so2 = [{"date": r.date, "so2_col_mol_m2": float(r.so2_col_mol_m2),
                    "z_score": self.so2_index.z.get(
                        (cell, datetime.strptime(r.date, "%Y-%m-%d").date()), 0.0),
                    "qa_value": float(r.qa_value)} for r in sub.itertuples()]

        return {
            "data_source": "SYNTHETIC",
            "site": {**site.to_dict(),
                     "osm_tags": site.osm_tags,
                     "attribution_note": "series is the router's own site attribution"},
            "baseline": {"median": site.baseline_frp_median,
                         "mad": site.baseline_frp_mad,
                         "n": len(site.baseline())},
            "series": series,
            "alerts": [r for r in series if r["outcome"] == OUTCOME_ALERT],
            "swir": swir,
            "so2": so2,
        }

    # -----------------------------------------------------------------
    def new_feature_builder(self, registry: SiteRegistry) -> FeatureBuilder:
        return FeatureBuilder(registry, s2_index=self.s2_index, so2_index=self.so2_index)

    def new_session_router(self) -> Router:
        """A fresh registry + router for one live replay session."""
        reg = SiteRegistry.from_osm(self.data_dir / "osm_sites.geojson")
        return Router(reg, classifier=self.classifier,
                      feature_builder=self.new_feature_builder(reg))

    # -----------------------------------------------------------------
    def _load_acks(self) -> None:
        if ACKS_PATH.exists():
            try:
                raw = json.loads(ACKS_PATH.read_text())
                self.acks = {k: Ack(**v) for k, v in raw.items()}
            except (ValueError, TypeError):
                self.acks = {}      # a corrupt ack file must not stop the demo

    def _save_acks(self) -> None:
        ACKS_PATH.write_text(json.dumps(
            {k: v.__dict__ for k, v in self.acks.items()}, indent=2) + "\n")

    def acknowledge(self, alert_id: str, analyst: str, note: str = "") -> Ack:
        with self._lock:
            ack = Ack(alert_id=alert_id, analyst=analyst, note=note,
                      acknowledged_at=datetime.now(timezone.utc)
                      .strftime("%Y-%m-%dT%H:%M:%SZ"))
            self.acks[alert_id] = ack
            self._save_acks()
        return ack

    def ack_state(self, alert_id: str) -> Dict[str, Any]:
        a = self.acks.get(alert_id)
        return a.to_dict() if a else {"acknowledged": False, "acknowledged_at": None,
                                      "analyst": None, "note": None}

    # -----------------------------------------------------------------
    @staticmethod
    def severity(audit) -> Dict[str, Any]:
        """Rank an alert by how far past threshold its triggering signal went.

        Deliberately not a learned or hand-tuned score: it is the ratio of the
        observed value to the threshold that fired, so an analyst can check it
        by eye against the numbers already on the card. Defined here rather
        than in the dashboard so it is part of the audited system instead of a
        presentation flourish invented at render time.
        """
        v = audit.values_observed
        t = audit.thresholds_applied
        ratios = []
        z, drift = v.get("z_score"), v.get("drift_m")
        if z is not None and t.get("z_score"):
            ratios.append(("z-score", float(z) / float(t["z_score"])))
        if drift is not None and t.get("drift_m"):
            ratios.append(("centroid drift", float(drift) / float(t["drift_m"])))
        strong = [r for r in ratios if r[1] >= 1.0]
        ratios = strong or ratios
        if not ratios:
            return {"severity": "elevated", "severity_ratio": None,
                    "severity_basis": "alerted without a numeric threshold ratio"}
        name, ratio = max(ratios, key=lambda r: r[1])
        level = "critical" if ratio >= 5 else "high" if ratio >= 2 else "elevated"
        return {"severity": level, "severity_ratio": round(ratio, 2),
                "severity_basis": "%s at %.1fx its threshold" % (name, ratio)}

    def alert_payload(self, audit, full: bool = False) -> Dict[str, Any]:
        v = audit.values_observed
        out = {
            "alert_id": audit.detection_id,
            "detection_id": audit.detection_id,
            "timestamp": audit.timestamp,
            "outcome": audit.outcome,
            "reason": audit.reason,
            "site_id": v.get("site_id") or v.get("new_site_id"),
            "site_class": v.get("site_class") or v.get("new_site_class"),
            "lat": None, "lon": None,
            "frp_mw": v.get("frp_mw"),
            "z_score": v.get("z_score"),
            "drift_m": v.get("drift_m"),
            "classifier_probability": v.get("classifier_probability"),
            "triggered_by": next((c["result"].get("trigger")
                                  for c in audit.engine_calls if c["engine"] == "C"), None),
            "engines": [c["engine"] for c in audit.engine_calls],
            "ack": self.ack_state(audit.detection_id),
            "data_source": "SYNTHETIC",
            **self.severity(audit),
        }
        row = self.store.conn.execute(
            "SELECT lat, lon FROM detections WHERE id = ?", (audit.detection_id,)).fetchone()
        if row:
            out["lat"], out["lon"] = row["lat"], row["lon"]
        if full:
            out["path"] = audit.path
            out["engine_calls"] = audit.engine_calls
            out["thresholds_applied"] = audit.thresholds_applied
            out["values_observed"] = audit.values_observed
            out["top_features"] = next(
                (c["result"].get("top_features") for c in audit.engine_calls
                 if c["engine"] == "B"), [])
        return out

    # -----------------------------------------------------------------
    def bookmarks(self) -> List[Dict[str, Any]]:
        """Named jump points, one per incident, plus the window start.

        Each `seek` lands a few sim-hours *before* onset so the presenter sees
        the site behaving normally first -- and, less cosmetically, so the
        router has warm baselines by the time the incident arrives. Seeking
        straight to an onset would show Engine C withholding a verdict.
        """
        out = [{"name": "window-start", "label": "Start of window",
                "description": "Replay from the first detection.",
                "seek": self.window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "incident_id": None, "onset": None}]
        for iid, rec in sorted(self.incidents.items()):
            name, label, desc = BOOKMARK_LABELS.get(iid, (iid.lower(), iid, ""))
            onset = datetime.strptime(rec["onset_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc)
            out.append({
                "name": name, "label": label, "description": desc,
                "incident_id": iid,
                "onset": rec["onset_utc"],
                "seek": (onset - BOOKMARK_LEAD_IN).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "site_id": rec.get("site_id"),
                "centroid": rec.get("centroid"),
            })
        return out

    def bookmark(self, name: str) -> Optional[Dict[str, Any]]:
        return next((b for b in self.bookmarks() if b["name"] == name), None)

    # -----------------------------------------------------------------
    def time_to_alert(self) -> Dict[str, Any]:
        """How quickly each incident was flagged, measured two ways.

        `from_first_detection` is the operational number: minutes from the
        first satellite detection belonging to the incident to the first
        ALERT or REGISTRY_ADD. It is what the system could possibly have
        achieved, since nothing can be flagged before it is observed.

        `from_onset` is measured from the injected onset instead. It is the
        more demanding figure -- it includes the wait for a satellite to fly
        over -- and it can be slightly negative, because acquisition times
        carry a few minutes of jitter around the nominal overpass.

        Both are computed against held-out ground truth, which is evaluation
        data and never an engine input. Four incidents is four samples, so `n`
        travels with the mean rather than being dressed up as a service level.
        """
        per: Dict[str, Any] = {}
        obs: List[float] = []
        ons: List[float] = []
        if self.truth is None:
            return {"per_incident": {}, "mean_from_onset_minutes": None,
                    "mean_from_first_detection_minutes": None, "n": 0}

        def parse(ts: str) -> datetime:
            return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)

        for iid, rec in self.incidents.items():
            onset = parse(rec["onset_utc"])
            ids = set(self.truth.index[self.truth["incident_id"] == iid])
            mine = [a for a in self.audits if a.detection_id in ids]
            hits = [a for a in mine
                    if a.outcome in (OUTCOME_ALERT, OUTCOME_REGISTRY_ADD)]
            if not mine or not hits:
                per[iid] = {"detected": False, "from_first_detection_minutes": None,
                            "from_onset_minutes": None}
                continue
            first_seen = parse(min(a.timestamp for a in mine))
            first_hit = min(hits, key=lambda a: a.timestamp)
            t = parse(first_hit.timestamp)
            d_obs = (t - first_seen).total_seconds() / 60.0
            per[iid] = {
                "detected": True,
                "from_first_detection_minutes": round(d_obs, 1),
                "from_onset_minutes": round((t - onset).total_seconds() / 60.0, 1),
                "first_detection_utc": first_seen.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "flagged_utc": first_hit.timestamp,
                "outcome": first_hit.outcome,
                "detection_id": first_hit.detection_id,
            }
            obs.append(d_obs)
            ons.append((t - onset).total_seconds() / 60.0)
        return {"per_incident": per,
                "mean_from_onset_minutes": round(sum(ons) / len(ons), 1) if ons else None,
                "mean_from_first_detection_minutes": round(sum(obs) / len(obs), 1) if obs else None,
                "n": len(obs)}

    def stats(self) -> Dict[str, Any]:
        sites = list(self.registry.sites.values())
        discovered = [s for s in sites if s.source == "discovered"]
        last_24h = self.window_end - timedelta(hours=24)
        recent = [a for a in self.alerts
                  if datetime.strptime(a.timestamp, "%Y-%m-%dT%H:%M:%SZ")
                  .replace(tzinfo=timezone.utc) >= last_24h]
        oof = self.metrics.get("out_of_fold", {})
        tta = self.time_to_alert()

        return {
            "data_source": "SYNTHETIC",
            "window": {"start": self.window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "end": self.window_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "days": (self.window_end - self.window_start).days + 1},
            "sites": {"total": len(sites),
                      "known": len(sites) - len(discovered),
                      "discovered_by_engine_a": len(discovered),
                      "by_class": {c: sum(1 for s in sites if s.site_class == c)
                                   for c in sorted({s.site_class for s in sites})}},
            "detections_processed": len(self.audits),
            "alerts": {
                "total": len(self.alerts),
                "last_24h_of_window": len(recent),
                "acknowledged": sum(1 for a in self.alerts
                                    if a.detection_id in self.acks),
                "open": sum(1 for a in self.alerts if a.detection_id not in self.acks),
                "registry_adds": len(self.registry_adds),
                "normal_logs": len(self.audits) - len(self.alerts) - len(self.registry_adds),
            },
            "time_to_alert": {
                # Headline is the demanding figure: it includes the wait for a
                # satellite to fly over, which no amount of modelling removes.
                "mean_minutes": tta["mean_from_onset_minutes"],
                "mean_from_onset_minutes": tta["mean_from_onset_minutes"],
                "mean_from_first_detection_minutes": tta["mean_from_first_detection_minutes"],
                "n_incidents": tta["n"],
                "per_incident": tta["per_incident"],
                "basis": ("mean_minutes is from injected onset to first ALERT/REGISTRY_ADD "
                          "and includes satellite revisit latency; every incident was in "
                          "fact flagged on its first detection, hence 0.0 from first "
                          "detection. Held-out ground truth, n=%d." % tta["n"]),
            },
            "classifier": {
                "precision": oof.get("precision"),
                "recall": oof.get("recall"),
                "f1": oof.get("f1"),
                "roc_auc": self.metrics.get("out_of_fold_roc_auc"),
                "evaluation": self.metrics.get("evaluation", {}).get("scheme"),
                "confusion_matrix": {k: oof.get(k) for k in ("tp", "fp", "fn", "tn")},
                "caveat": ("Out-of-fold on synthetic replayed data. The shipped model was "
                           "trained on all four incidents; these figures describe the "
                           "cross-validation models."),
            },
            "false_alerts_on_routine": self._false_alerts(),
            "thresholds": self.router.t.as_dict(),
        }

    def _false_alerts(self) -> Optional[Dict[str, Any]]:
        if self.truth is None:
            return None
        n_routine = n_false = 0
        for a in self.audits:
            try:
                is_inc = bool(self.truth.loc[a.detection_id, "incident_id"])
            except KeyError:
                continue
            if is_inc:
                continue
            n_routine += 1
            if a.outcome == OUTCOME_ALERT:
                n_false += 1
        return {"routine_detections": n_routine, "false_alerts": n_false,
                "rate": round(n_false / n_routine, 6) if n_routine else None}


# `PYROSCOPE_DATA=data/real make api` serves the real OSM + FIRMS bundle
# instead of the synthetic one. Same engines, same endpoints.
import os as _os
STATE = AppState(Path(_os.environ.get("PYROSCOPE_DATA", DATA)))
