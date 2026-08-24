"""Router tests: the four injected incidents, and routine activity that must stay quiet.

Scope, stated plainly: the Engine B model shipped in `data/engine_b_model.txt`
is trained on all four incidents, so these tests verify **wiring** -- that the
flowchart routes each signature down the right branch, that the audit trail
records what actually happened, and that routine industrial heat does not
generate alerts. They are not a generalisation claim. The generalisation
estimate is the leave-one-incident-out cross-validation in
`engines/classifier.py`, whose numbers land in data/engine_b_metrics.json.

The false-positive tests matter most. Finding a 140 MW blowout is easy; not
crying wolf over a 107 MW quarry blast is the whole product.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engines import anomaly
from engines.classifier import AccidentClassifier, FeatureBuilder, predict_s2_cnn
from engines.registry import MIN_PTS, SiteRegistry, st_dbscan
from engines.router import (OUTCOME_ALERT, OUTCOME_NORMAL_LOG, OUTCOME_REGISTRY_ADD,
                            Router, Thresholds, _jsonable, load_detections)

DATA = Path(__file__).resolve().parents[1] / "data"


# =====================================================================
# One replay, shared by every test in the module.
# =====================================================================
@pytest.fixture(scope="module")
def replay():
    from engines.classifier import MODEL_PATH, train
    if not MODEL_PATH.exists():
        train(verbose=False)

    det = load_detections(DATA / "firms_detections.csv")
    reg = SiteRegistry.from_osm(DATA / "osm_sites.geojson")
    fb = FeatureBuilder(reg, pd.read_csv(DATA / "s2_swir_index.csv"),
                        pd.read_csv(DATA / "s5p_so2.csv"))
    router = Router(reg, classifier=AccidentClassifier.load(), feature_builder=fb)
    router.replay(det)

    truth = pd.read_csv(DATA / "ground_truth.csv", keep_default_na=False).set_index("id")
    incidents = {r["incident_id"]: r for r in
                 json.loads((DATA / "incidents_truth.json").read_text())["incidents"]}

    by_incident: dict = {}
    routine: list = []
    for a in router.audits:
        t = truth.loc[a.detection_id]
        if t.incident_id:
            by_incident.setdefault(t.incident_id, []).append(a)
        else:
            routine.append(a)

    return {"router": router, "registry": reg, "audits": router.audits,
            "truth": truth, "incidents": incidents,
            "by_incident": by_incident, "routine": routine}


def outcomes(audits):
    return [a.outcome for a in audits]


def engine_result(audit, engine):
    for c in audit.engine_calls:
        if c["engine"] == engine:
            return c["result"]
    return None


# =====================================================================
# The four injected incidents
# =====================================================================
def test_i1_flare_blowout_alerts_via_engine_c_zscore(replay):
    """12 -> 140 MW at a low-variance flare: known site -> Engine C -> Engine B -> ALERT."""
    audits = replay["by_incident"]["I1"]
    alerts = [a for a in audits if a.outcome == OUTCOME_ALERT]
    assert alerts, "the flare blowout produced no alert"

    a = alerts[0]
    assert any(p.startswith("site_match:FL03") for p in a.path), a.path
    assert "inherit_class:flare" in a.path
    assert any(p.startswith("engine_c_trigger") for p in a.path)
    assert "engine_b_accident" in a.path

    c = engine_result(a, "C")
    assert c["z_score"] >= a.thresholds_applied["z_score"]
    # The designed signature is a pure FRP step, so the z-score must be what fires.
    assert any(engine_result(x, "C")["trigger"] in ("z_score", "both") for x in alerts)
    assert "FL03" in a.reason and "z-score" in a.reason.lower()


def test_i2_mine_fire_is_discovered_by_engine_a(replay):
    """A fire where no site exists: Engine A must register it, not just log it."""
    adds = [a for a in replay["audits"] if a.outcome == OUTCOME_REGISTRY_ADD]
    assert len(adds) == 1, "expected exactly one new site across the replay"
    add = adds[0]
    assert replay["truth"].loc[add.detection_id].incident_id == "I2"

    assert any(p.startswith("no_site_within") for p in add.path)
    assert "engine_a_cluster_formed" in add.path
    ea = engine_result(add, "A")
    assert ea["cluster_size"] >= MIN_PTS
    assert ea["is_core_point"]

    new_id = add.values_observed["new_site_id"]
    site = replay["registry"].sites[new_id]
    assert site.source == "discovered"

    # It must genuinely be somewhere no known site was.
    truth_lon, truth_lat = replay["incidents"]["I2"]["centroid"]
    from engines.geo import haversine_m
    assert haversine_m(site.centroid_lon, site.centroid_lat, truth_lon, truth_lat) < 1500
    for s in replay["registry"].sites.values():
        if s.source == "osm":
            assert s.distance_m(site.centroid_lon, site.centroid_lat) > 375.0

    # Once registered, later detections flow down the known-site branch and alert
    # as the fire intensifies. That hand-off is the point of Engine A.
    later = [a for a in replay["by_incident"]["I2"] if a.timestamp > add.timestamp]
    assert any(a.outcome == OUTCOME_ALERT for a in later)
    assert any(p.startswith("site_match:%s" % new_id)
               for a in later for p in a.path)


def test_i2_class_is_revised_as_evidence_accumulates(replay):
    """Six detections cannot distinguish a new fire from an unmapped flare.
    Thirty can -- and the registry must update rather than keep its first guess."""
    site = next(s for s in replay["registry"].sites.values() if s.source == "discovered")
    assert site.site_class == "emergent_fire", site.site_class
    assert site.class_votes.get("emergent_fire", 0) > 0
    assert any("registry_reclassified" in p for a in replay["audits"] for p in a.path)


def test_i3_kiln_collapse_alerts_on_centroid_drift(replay):
    """Stack collapse: FRP drops, then the fire migrates 620 m and spikes.
    Drift is the signal FRP alone would have been too slow to give."""
    audits = replay["by_incident"]["I3"]
    alerts = [a for a in audits if a.outcome == OUTCOME_ALERT]
    assert alerts

    drift_alerts = [a for a in alerts
                    if engine_result(a, "C")["trigger"] in ("centroid_drift", "both")]
    assert drift_alerts, "the drift signal never fired"
    a = drift_alerts[0]
    assert engine_result(a, "C")["drift_m"] > a.thresholds_applied["drift_m"]
    assert any(p.startswith("site_match:BK02") for p in a.path)
    assert "inherit_class:kiln" in a.path
    assert "drift" in a.reason.lower()

    # The smother phase -- low FRP, still on the kiln -- must NOT alert. A drop
    # in output is not an emergency, and a system that alerted on it would be
    # unusable at every kiln in the belt come monsoon.
    smother = [x for x in audits
               if engine_result(x, "C") and (engine_result(x, "C")["drift_m"] or 0) <= 375
               and x.values_observed["frp_mw"] < 3.0]
    assert smother, "expected the low-FRP smother phase in the data"
    assert all(x.outcome == OUTCOME_NORMAL_LOG for x in smother)


def test_i4_smelter_breach_alerts_and_uses_so2_cosignal(replay):
    """The hard one: a smelter already runs at 46 MW, so the z-score is modest
    and the SO2 column has to carry weight."""
    audits = replay["by_incident"]["I4"]
    alerts = [a for a in audits if a.outcome == OUTCOME_ALERT]
    assert alerts

    assert any(p.startswith("site_match:ST01") for a in alerts for p in a.path)
    assert any(engine_result(a, "C")["z_score"] >= a.thresholds_applied["z_score"]
               for a in alerts), "no I4 alert cleared the z-score threshold"

    # The SO2 co-signal must actually be reaching the classifier and be visible
    # in the explanation the analyst is shown.
    assert any(a.values_observed["so2_z"] >= 3.0 for a in audits)
    assert any(f["feature"] == "so2_anomaly_flag"
               for a in alerts for f in engine_result(a, "B")["top_features"]), \
        "SO2 never appeared among the drivers of an I4 alert"


def test_every_incident_is_detected_somehow(replay):
    """Each of the four must produce a non-routine outcome."""
    for iid in ("I1", "I2", "I3", "I4"):
        outs = set(outcomes(replay["by_incident"][iid]))
        assert outs & {OUTCOME_ALERT, OUTCOME_REGISTRY_ADD}, (iid, outs)


# =====================================================================
# Routine activity that must NOT alert
# =====================================================================
def _routine_for(replay, prefix):
    return [a for a in replay["routine"]
            if str(replay["truth"].loc[a.detection_id].site_id).startswith(prefix)]


def test_gas_flares_do_not_alert(replay):
    """Six flares burning continuously for 90 days. Hot is not the same as wrong."""
    audits = _routine_for(replay, "FL")
    assert len(audits) > 500
    assert [a for a in audits if a.outcome == OUTCOME_ALERT] == []


def test_brick_kilns_do_not_alert(replay):
    """Strong seasonal and diurnal swings, and a shutdown mid-window."""
    audits = _routine_for(replay, "BK")
    assert len(audits) > 300
    assert [a for a in audits if a.outcome == OUTCOME_ALERT] == []


def test_open_cast_mine_blasting_does_not_alert(replay):
    """The decisive false-positive case.

    Routine blasting is heavy-tailed: individual blasts run many times the
    mine's own median and land in the same FRP band as a genuine incident at a
    quieter site. Nothing about the number itself says "accident" -- only the
    comparison to that site's own history does, which is why Engine C scores
    against per-site MAD rather than a global threshold.

    Asserted as a shape (a fat tail well clear of the median), not a magic
    number, so a reseeded dataset does not break the test that guards the
    property.
    """
    audits = _routine_for(replay, "MN")
    assert len(audits) > 200
    frp = sorted(a.values_observed["frp_mw"] for a in audits)
    median = frp[len(frp) // 2]
    peak = frp[-1]
    assert peak > 4 * median, "expected a heavy-tailed blast distribution (%.1f vs %.1f)" % (
        peak, median)
    assert peak > 50, "blast peaks should reach incident-scale FRP, got %.1f" % peak
    # ... and none of it may alert.
    assert [a for a in audits if a.outcome == OUTCOME_ALERT] == []


def test_steel_smelters_do_not_alert(replay):
    """25-60 MW around the clock -- an absolute FRP threshold would fire here daily."""
    audits = _routine_for(replay, "ST")
    assert len(audits) > 500
    assert [a for a in audits if a.outcome == OUTCOME_ALERT] == []


def test_background_agricultural_burning_does_not_alert(replay):
    """Scattered, transient, unregistered. Below minPts, so Engine A must not
    register it as a site, and Engine B must call it routine."""
    audits = [a for a in replay["routine"]
              if replay["truth"].loc[a.detection_id].origin == "background"]
    assert len(audits) > 200
    assert [a for a in audits if a.outcome == OUTCOME_ALERT] == []
    assert [a for a in audits if a.outcome == OUTCOME_REGISTRY_ADD] == []


def test_no_false_alerts_anywhere_in_the_replay(replay):
    false_alerts = [a for a in replay["routine"] if a.outcome == OUTCOME_ALERT]
    assert false_alerts == [], "%d routine detections raised alerts" % len(false_alerts)


# =====================================================================
# Audit trail
# =====================================================================
def test_every_detection_produces_one_audit_record(replay):
    det = pd.read_csv(DATA / "firms_detections.csv")
    assert len(replay["audits"]) == len(det)
    assert len({a.detection_id for a in replay["audits"]}) == len(det)


def test_audit_records_are_complete_and_serialisable(replay):
    for a in replay["audits"][::37]:
        d = a.to_dict()
        assert set(d) == {"detection_id", "timestamp", "path", "engine_calls",
                          "thresholds_applied", "values_observed", "outcome", "reason"}
        assert d["path"] and d["path"][0] == "hotspot_ingested"
        assert d["outcome"] in (OUTCOME_ALERT, OUTCOME_REGISTRY_ADD, OUTCOME_NORMAL_LOG)
        assert d["thresholds_applied"]["site_radius_m"] == 375.0
        assert d["thresholds_applied"]["z_score"] == 5.0
        assert d["thresholds_applied"]["min_pts"] == 5
        assert d["values_observed"]["frp_mw"] is not None
        json.dumps(d, default=_jsonable)          # must survive the wire


def test_every_reason_is_a_human_sentence_with_numbers(replay):
    for a in replay["audits"][::53]:
        assert len(a.reason) > 40, a.reason
        assert a.reason.endswith("."), a.reason
        assert any(ch.isdigit() for ch in a.reason), a.reason


def test_every_alert_explains_which_engine_and_which_threshold(replay):
    alerts = [a for a in replay["audits"] if a.outcome == OUTCOME_ALERT]
    assert alerts
    for a in alerts:
        b = engine_result(a, "B")
        assert b is not None, "an alert without a classifier verdict"
        assert b["label"] == "accident"
        assert 0.0 <= b["probability"] <= 1.0
        assert len(b["top_features"]) == 3, "the UI needs three drivers per alert"
        for f in b["top_features"]:
            assert {"feature", "value", "contribution"} <= set(f)
        # An alert on the known-site branch must show Engine C's numbers too.
        if any(p.startswith("site_match") for p in a.path):
            c = engine_result(a, "C")
            assert c["trigger"] in ("z_score", "centroid_drift", "both")
            assert c["z_score"] is not None and c["mad"] is not None


def test_flowchart_branches_are_the_only_paths_taken(replay):
    """No detection may reach an outcome by a route the flowchart does not draw."""
    for a in replay["audits"]:
        p = a.path
        known = any(x.startswith("site_match:") for x in p)
        if known:
            assert any(x.startswith("inherit_class:") for x in p)
            assert {"engine_c_baseline_warmup", "engine_c_within_baseline"} & set(p) or \
                any(x.startswith("engine_c_trigger") for x in p)
            if a.outcome == OUTCOME_ALERT:
                assert any(x.startswith("engine_c_trigger") for x in p)
                assert "engine_b_accident" in p
        else:
            assert any(x.startswith("no_site_within") for x in p)
            assert {"engine_a_cluster_formed", "engine_a_below_minpts"} & set(p)
            if a.outcome == OUTCOME_REGISTRY_ADD:
                assert "engine_a_cluster_formed" in p
            if a.outcome == OUTCOME_ALERT:
                assert "engine_a_below_minpts" in p and "engine_b_accident" in p


def test_registry_add_never_coexists_with_an_alert(replay):
    for a in replay["audits"]:
        if a.outcome == OUTCOME_REGISTRY_ADD:
            assert "engine_b_accident" not in a.path


# =====================================================================
# Engine unit tests
# =====================================================================
def test_st_dbscan_respects_the_temporal_predicate():
    """Same place, six weeks apart, is two visits -- not one site."""
    base_lon, base_lat, t0 = 86.0, 22.5, 1.7e9
    lons = [base_lon + 0.0005 * i for i in range(6)]
    lats = [base_lat] * 6
    tight = st_dbscan(lons, lats, [t0 + 3600 * i for i in range(6)], min_pts=5)
    assert len(set(tight)) == 1 and tight[0] != -1, tight

    spread = st_dbscan(lons, lats, [t0 + 6 * 86400 * i for i in range(6)], min_pts=5)
    assert (spread == -1).all(), spread


def test_st_dbscan_leaves_sparse_points_as_noise():
    lons = [85.1, 85.4, 85.9, 86.3]
    lats = [22.1, 22.6, 22.2, 23.0]
    labels = st_dbscan(lons, lats, [1.7e9] * 4, min_pts=5)
    assert (labels == -1).all()


def test_engine_c_zero_mad_is_guarded():
    """A perfectly flat baseline must not divide by zero or return inf."""
    z, med, mad, src = anomaly.robust_z(50.0, [10.0] * 40)
    assert math.isfinite(z) and z > 0 and mad > 0
    assert src == "floor"
    z0, _, _, _ = anomaly.robust_z(10.0, [10.0] * 40)
    assert z0 == 0.0
    assert all(abs(anomaly.robust_z(v, [10.0] * 40)[0]) <= anomaly.Z_CAP
               for v in (1e9, -1e9))


def test_engine_c_matches_the_documented_formula():
    rng = np.random.default_rng(0)
    baseline = rng.normal(12.0, 2.0, 200)
    z, med, mad, src = anomaly.robust_z(140.0, baseline)
    assert src == "mad"
    assert z == pytest.approx(0.6745 * (140.0 - med) / mad, rel=1e-9)


def test_engine_c_withholds_a_verdict_while_the_baseline_is_cold():
    reg = SiteRegistry.from_osm(DATA / "osm_sites.geojson")
    site = reg.sites["FL01"]
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    for i in range(5):
        site.observe(site.centroid_lon, site.centroid_lat, 14.0, now + timedelta(hours=i))
    out = anomaly.evaluate(500.0, site.centroid_lon, site.centroid_lat, site)
    assert out["baseline_ready"] is False
    assert out["z_score"] is None
    assert out["is_anomalous"] is False       # withheld, not a claim of normality


def test_s2_cnn_branch_is_an_honest_stub():
    assert predict_s2_cnn(np.zeros((64, 64, 3))) is None
    assert predict_s2_cnn.__doc__ and "NOT IMPLEMENTED" in predict_s2_cnn.__doc__


def test_thresholds_default_to_the_claude_md_values():
    t = Thresholds()
    assert t.site_radius_m == 375.0     # VIIRS pixel footprint
    assert t.z_score == 5.0
    assert t.min_pts == 5
    assert t.eps_temporal_s == 48 * 3600
