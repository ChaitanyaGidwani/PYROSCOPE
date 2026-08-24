"""API tests: REST contract, analyst state mutation, and the WebSocket replay.

The whole suite shares one TestClient, because app startup runs a full router
replay (~4 s) and doing that per test would be the slowest thing in the repo.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.state import ACKS_PATH


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        r = c.get("/api/health").json()
        assert r["ready"], r.get("detail")
        yield c
    if ACKS_PATH.exists():          # tests write real acks; don't leave them behind
        ACKS_PATH.unlink()


def iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


# =====================================================================
# Meta
# =====================================================================
def test_index_lists_every_route(client):
    body = client.get("/").json()
    assert body["ready"] is True
    for path in ("GET  /api/sites", "GET  /api/detections", "GET  /api/alerts",
                 "POST /api/alerts/{id}/ack", "GET  /api/stats", "WS   /ws/live"):
        assert path in body["routes"]


def test_cors_is_open_for_localhost_only(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    evil = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in evil.headers


# =====================================================================
# /api/sites
# =====================================================================
def test_sites_returns_valid_geojson(client):
    fc = client.get("/api/sites").json()
    assert fc["type"] == "FeatureCollection"
    assert fc["metadata"]["data_source"] == "SYNTHETIC"
    assert len(fc["features"]) == 19          # 18 from OSM + 1 Engine A discovery

    for f in fc["features"]:
        assert f["type"] == "Feature"
        assert f["geometry"]["type"] in ("Point", "Polygon")
        p = f["properties"]
        assert {"site_id", "site_class", "centroid", "detection_count",
                "baseline_frp_median", "source"} <= set(p)
        assert p["data_source"] == "SYNTHETIC"


def test_sites_exposes_engine_a_discovery_with_a_learned_hull(client):
    fc = client.get("/api/sites", params={"source": "discovered"}).json()
    assert len(fc["features"]) == 1
    f = fc["features"][0]
    assert f["properties"]["source"] == "discovered"
    assert f["properties"]["site_class"] == "emergent_fire"
    assert f["geometry"]["type"] == "Polygon"          # the convex hull it learned
    ring = f["geometry"]["coordinates"][0]
    assert len(ring) >= 4 and ring[0] == ring[-1]


def test_sites_filters_by_class_and_bbox(client):
    flares = client.get("/api/sites", params={"site_class": "flare"}).json()
    assert len(flares["features"]) == 6
    assert {f["properties"]["site_class"] for f in flares["features"]} == {"flare"}

    west = client.get("/api/sites", params={"bbox": "85.0,22.0,85.5,22.5"}).json()
    assert 0 < len(west["features"]) < 19
    for f in west["features"]:
        lon, lat = f["properties"]["centroid"]
        assert 85.0 <= lon <= 85.5 and 22.0 <= lat <= 22.5


# =====================================================================
# /api/detections
# =====================================================================
def test_detections_returns_geojson_points(client):
    fc = client.get("/api/detections", params={"limit": 25}).json()
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 25
    f = fc["features"][0]
    assert f["geometry"]["type"] == "Point"
    lon, lat = f["geometry"]["coordinates"]
    assert 85.0 <= lon <= 86.5 and 22.0 <= lat <= 23.2
    assert {"frp_mw", "confidence", "satellite", "daynight",
            "brightness_ti4", "acq_datetime"} <= set(f["properties"])


def test_detections_time_filter_is_honoured(client):
    stats = client.get("/api/stats").json()
    end = iso(stats["window"]["end"])
    start = end - timedelta(days=1)
    fc = client.get("/api/detections", params={
        "from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": (end + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")}).json()
    assert 0 < len(fc["features"]) < 200
    for f in fc["features"]:
        assert start <= iso(f["properties"]["acq_datetime"]) <= end


def test_detections_bbox_filter_is_honoured(client):
    fc = client.get("/api/detections",
                    params={"bbox": "85.3,22.0,85.6,22.2", "limit": 500}).json()
    assert fc["features"]
    for f in fc["features"]:
        lon, lat = f["geometry"]["coordinates"]
        assert 85.3 <= lon <= 85.6 and 22.0 <= lat <= 22.2


def test_detections_reports_truncation(client):
    fc = client.get("/api/detections", params={"limit": 10}).json()
    assert fc["metadata"]["truncated"] is True
    assert fc["metadata"]["count"] == 10


@pytest.mark.parametrize("params,field", [
    ({"bbox": "1,2,3"}, "bbox"),
    ({"bbox": "10,10,5,20"}, "bbox"),
    ({"bbox": "200,10,210,20"}, "longitude"),
    ({"from": "not-a-date"}, "ISO-8601"),
])
def test_detections_rejects_bad_input(client, params, field):
    r = client.get("/api/detections", params=params)
    assert r.status_code == 400
    assert field.split()[0].lower() in r.json()["detail"].lower()


def test_detections_limit_is_capped(client):
    assert client.get("/api/detections", params={"limit": 999999}).status_code == 422


# =====================================================================
# /api/alerts
# =====================================================================
def test_alerts_are_newest_first_and_carry_their_audit(client):
    body = client.get("/api/alerts", params={"limit": 20}).json()
    assert body["total"] > 0
    stamps = [a["timestamp"] for a in body["alerts"]]
    assert stamps == sorted(stamps, reverse=True)

    a = body["alerts"][0]
    assert {"alert_id", "reason", "path", "engine_calls", "thresholds_applied",
            "values_observed", "top_features", "ack"} <= set(a)
    assert a["outcome"] == "ALERT"
    assert a["thresholds_applied"]["z_score"] == 5.0
    assert a["thresholds_applied"]["site_radius_m"] == 375.0
    assert len(a["top_features"]) == 3
    assert a["lat"] is not None and a["lon"] is not None


def test_every_alert_reason_is_a_sentence_with_numbers(client):
    body = client.get("/api/alerts", params={"limit": 100, "full": False}).json()
    for a in body["alerts"]:
        assert len(a["reason"]) > 40 and a["reason"].endswith(".")
        assert any(ch.isdigit() for ch in a["reason"])
        assert a["triggered_by"] in ("z_score", "centroid_drift", "both", None)


def test_alerts_pagination_does_not_overlap(client):
    p1 = client.get("/api/alerts", params={"limit": 10, "offset": 0}).json()
    p2 = client.get("/api/alerts", params={"limit": 10, "offset": 10}).json()
    assert p1["total"] == p2["total"]
    assert not ({a["alert_id"] for a in p1["alerts"]}
                & {a["alert_id"] for a in p2["alerts"]})


def test_alerts_filter_by_site(client):
    all_alerts = client.get("/api/alerts", params={"limit": 500, "full": False}).json()
    site = next(a["site_id"] for a in all_alerts["alerts"] if a["site_id"])
    body = client.get("/api/alerts", params={"site_id": site, "limit": 500}).json()
    assert body["total"] > 0
    assert {a["site_id"] for a in body["alerts"]} == {site}


def test_alert_detail_resolves_and_explains(client):
    first = client.get("/api/alerts", params={"limit": 1}).json()["alerts"][0]
    d = client.get("/api/alerts/%s" % first["alert_id"]).json()
    assert d["is_alert"] is True
    assert d["path"][0] == "hotspot_ingested"
    engines = {c["engine"] for c in d["engine_calls"]}
    assert "B" in engines
    b = next(c["result"] for c in d["engine_calls"] if c["engine"] == "B")
    assert b["label"] == "accident"
    assert 0.0 <= b["probability"] <= 1.0


def test_alert_detail_also_explains_why_something_did_not_alert(client):
    """A 'why was this ignored?' question is as important as the alerts."""
    fc = client.get("/api/detections", params={"limit": 300}).json()
    alert_ids = {a["alert_id"] for a in
                 client.get("/api/alerts", params={"limit": 500, "full": False}).json()["alerts"]}
    quiet = next(f["id"] for f in fc["features"] if f["id"] not in alert_ids)
    d = client.get("/api/alerts/%s" % quiet).json()
    assert d["is_alert"] is False
    assert d["outcome"] in ("NORMAL_LOG", "REGISTRY_ADD")
    assert d["reason"]


def test_unknown_alert_is_404(client):
    assert client.get("/api/alerts/PYR-999999").status_code == 404


# =====================================================================
# Acknowledgement — the one endpoint that mutates state
# =====================================================================
def test_ack_mutates_state_and_persists(client):
    target = client.get("/api/alerts", params={"limit": 1}).json()["alerts"][0]
    aid = target["alert_id"]
    assert target["ack"]["acknowledged"] is False

    r = client.post("/api/alerts/%s/ack" % aid,
                    json={"analyst": "A. Analyst", "note": "Dispatched to field team"})
    assert r.status_code == 200
    ack = r.json()["ack"]
    assert ack["acknowledged"] is True
    assert ack["analyst"] == "A. Analyst"
    assert ack["note"] == "Dispatched to field team"
    assert ack["acknowledged_at"].endswith("Z")

    again = client.get("/api/alerts/%s" % aid).json()
    assert again["ack"]["acknowledged"] is True
    assert json.loads(ACKS_PATH.read_text())[aid]["analyst"] == "A. Analyst"


def test_ack_filter_separates_open_from_acknowledged(client):
    client.post("/api/alerts/%s/ack"
                % client.get("/api/alerts", params={"limit": 1}).json()["alerts"][0]["alert_id"],
                json={"analyst": "A. Analyst"})
    opened = client.get("/api/alerts", params={"acknowledged": False, "limit": 500}).json()
    acked = client.get("/api/alerts", params={"acknowledged": True, "limit": 500}).json()
    total = client.get("/api/alerts", params={"limit": 500}).json()["total"]
    assert acked["total"] >= 1
    assert opened["total"] + acked["total"] == total


def test_ack_requires_an_analyst(client):
    aid = client.get("/api/alerts", params={"limit": 1}).json()["alerts"][0]["alert_id"]
    assert client.post("/api/alerts/%s/ack" % aid, json={"note": "x"}).status_code == 422
    assert client.post("/api/alerts/%s/ack" % aid,
                       json={"analyst": ""}).status_code == 422


def test_ack_on_a_non_alert_is_rejected(client):
    alert_ids = {a["alert_id"] for a in
                 client.get("/api/alerts", params={"limit": 500, "full": False}).json()["alerts"]}
    fc = client.get("/api/detections", params={"limit": 300}).json()
    quiet = next(f["id"] for f in fc["features"] if f["id"] not in alert_ids)
    r = client.post("/api/alerts/%s/ack" % quiet, json={"analyst": "A"})
    assert r.status_code == 409
    assert "not an alert" in r.json()["detail"]


def test_ack_of_unknown_alert_is_404(client):
    assert client.post("/api/alerts/PYR-999999/ack",
                       json={"analyst": "A"}).status_code == 404


# =====================================================================
# /api/stats
# =====================================================================
def test_stats_kpi_tiles_are_populated_and_measured(client):
    s = client.get("/api/stats").json()
    assert s["data_source"] == "SYNTHETIC"
    assert s["window"]["days"] == 90
    assert s["sites"]["total"] == 19
    assert s["sites"]["discovered_by_engine_a"] == 1
    assert s["detections_processed"] > 4000
    assert s["alerts"]["total"] > 0
    assert s["alerts"]["open"] + s["alerts"]["acknowledged"] == s["alerts"]["total"]

    tta = s["time_to_alert"]
    assert tta["n_incidents"] == 4
    assert tta["mean_minutes"] is not None
    assert set(tta["per_incident"]) == {"I1", "I2", "I3", "I4"}
    assert all(v["detected"] for v in tta["per_incident"].values())

    c = s["classifier"]
    assert 0 <= c["precision"] <= 1 and 0 <= c["recall"] <= 1
    assert "leave-one-incident-out" in c["evaluation"]
    assert "synthetic" in c["caveat"].lower()
    assert sum(c["confusion_matrix"].values()) == s["detections_processed"]


def test_stats_reports_the_false_alert_rate_honestly(client):
    fa = client.get("/api/stats").json()["false_alerts_on_routine"]
    assert fa["routine_detections"] > 3000
    assert fa["false_alerts"] == 0
    assert fa["rate"] == 0.0


def test_spatial_sql_endpoint_shows_both_backends(client):
    sql = client.get("/api/spatial/sql").json()
    assert sql["backend"] == "sqlite"
    assert "ST_MakeEnvelope" in sql["detections_postgis"]
    assert "ST_DWithin" in sql["radius_postgis"]
    assert "GIST" in sql["ddl_postgis"]
    # Same query shape either way — only the predicate differs.
    for q in (sql["detections_sqlite"], sql["detections_postgis"]):
        assert "FROM detections" in q and "ORDER BY" in q and "LIMIT :limit" in q


# =====================================================================
# Bookmarks
# =====================================================================
def test_bookmarks_cover_all_four_incidents(client):
    bm = client.get("/api/bookmarks").json()
    names = {b["name"] for b in bm}
    assert {"window-start", "flare-blowout", "mine-fire",
            "kiln-collapse", "smelter-breach"} == names

    for b in bm:
        if not b["incident_id"]:
            continue
        # Each lands before onset, so the presenter sees normality first and
        # the router arrives with warm baselines.
        assert iso(b["seek"]) < iso(b["onset"])
        assert b["description"]


# =====================================================================
# WebSocket replay
# =====================================================================
def test_ws_streams_and_reruns_the_engines(client):
    with client.websocket_connect("/ws/live?speed=500000&max_gap=0") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert hello["data_source"] == "SYNTHETIC"
        assert hello["total_detections"] > 4000
        assert hello["thresholds"]["z_score"] == 5.0
        assert len(hello["bookmarks"]) == 5

        kinds, events = set(), 0
        while events < 200:
            msg = ws.receive_json()
            kinds.add(msg["type"])
            if msg["type"] in ("detection", "alert", "registry_add"):
                events += 1
                assert "sim_time" in msg
                d = msg["detection"]
                assert {"id", "lat", "lon", "frp_mw", "acq_datetime"} <= set(d)
        assert "detection" in kinds
        assert "stats" in kinds


def test_ws_bookmark_fast_forwards_to_warm_the_baselines(client):
    """Seeking must replay history, not skip it -- otherwise Engine C has no
    baseline and the incident the presenter jumped to produces nothing."""
    with client.websocket_connect(
            "/ws/live?bookmark=flare-blowout&speed=500000&max_gap=0") as ws:
        hello = ws.receive_json()
        assert hello["bookmark"] == "flare-blowout"

        seeking = ws.receive_json()
        assert seeking["type"] == "seeking"
        assert seeking["detections_to_replay"] > 500

        msg = ws.receive_json()
        while msg["type"] == "seeking_progress":
            msg = ws.receive_json()
        assert msg["type"] == "seeked"
        assert msg["detections_replayed"] == seeking["detections_to_replay"]
        assert msg["sites_known"] >= 18

        # The blowout must arrive shortly after the jump.
        for _ in range(400):
            m = ws.receive_json()
            if m["type"] == "alert":
                assert m["alert"]["site_id"] == "FL03"
                assert m["alert"]["z_score"] >= 5.0
                assert len(m["alert"]["top_features"]) == 3
                break
        else:
            pytest.fail("no alert arrived after seeking to the flare blowout")


def test_ws_emits_the_engine_a_discovery_as_a_site(client):
    with client.websocket_connect(
            "/ws/live?bookmark=mine-fire&speed=500000&max_gap=0&normal=false") as ws:
        assert ws.receive_json()["type"] == "hello"
        for _ in range(600):
            m = ws.receive_json()
            if m["type"] == "registry_add":
                assert m["site"]["properties"]["source"] == "discovered"
                assert m["audit"]["outcome"] == "REGISTRY_ADD"
                assert "engine_a_cluster_formed" in m["audit"]["path"]
                break
        else:
            pytest.fail("Engine A never registered the mine fire")


def test_ws_control_channel_pauses_and_changes_speed(client):
    with client.websocket_connect("/ws/live?speed=500000&max_gap=0") as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"action": "speed", "value": 1234})
        for _ in range(50):
            m = ws.receive_json()
            if m["type"] == "ack":
                assert m["speed"] == 1234
                break
        else:
            pytest.fail("control channel never acknowledged")

        ws.send_json({"action": "pause"})
        for _ in range(50):
            m = ws.receive_json()
            if m["type"] == "ack" and m["action"] == "pause":
                assert m["paused"] is True
                break
        else:
            pytest.fail("pause was not acknowledged")


def test_ws_rejects_an_unknown_bookmark(client):
    with client.websocket_connect("/ws/live?bookmark=nope") as ws:
        m = ws.receive_json()
        assert m["type"] == "error"
        assert "nope" in m["message"]
