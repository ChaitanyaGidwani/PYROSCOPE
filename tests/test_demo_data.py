"""Contract tests for the generated demo dataset.

These assert the properties the engines will depend on: schema, physical
plausibility, and that each of the four injected incidents is actually
present and actually detectable by the engine it was designed to exercise.

Runs under pytest, or standalone (`python3 tests/test_demo_data.py`) so the
demo laptop needs no extra installs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
BBOX = (85.0, 22.0, 86.5, 23.2)
VIIRS_PIXEL_M = 375.0
Z_THRESHOLD = 5.0
MIN_PTS = 5


def haversine_m(lon1, lat1, lon2, lat2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


def mad_z(value, baseline):
    med = baseline.median()
    mad = (baseline - med).abs().median()
    return 0.6745 * (value - med) / mad if mad else float("inf")


def load():
    det = pd.read_csv(DATA / "firms_detections.csv", parse_dates=["acq_datetime"])
    truth = pd.read_csv(DATA / "ground_truth.csv", keep_default_na=False)
    sites = json.loads((DATA / "osm_sites.geojson").read_text())
    incidents = json.loads((DATA / "incidents_truth.json").read_text())
    return det, det.merge(truth, on="id"), sites, incidents


def test_detection_schema():
    det, _, _, _ = load()
    assert list(det.columns) == [
        "id", "lat", "lon", "acq_datetime", "frp_mw", "brightness_ti4",
        "brightness_ti5", "confidence", "satellite", "scan", "track", "daynight"]
    assert det["id"].is_unique
    assert len(det) > 3000, "too sparse to populate a demo screen"
    # Ground truth must NOT leak into the FIRMS feed the engines consume.
    assert not {"origin", "incident_id", "site_id"} & set(det.columns)


def test_physically_plausible():
    det, _, _, _ = load()
    assert det["lon"].between(BBOX[0], BBOX[2]).all()
    assert det["lat"].between(BBOX[1], BBOX[3]).all()
    assert det["frp_mw"].gt(0).all()
    # VIIRS I-4 saturates at 367 K and I-5 is the longwave channel.
    assert det["brightness_ti4"].max() <= 367.0
    assert (det["brightness_ti4"] > det["brightness_ti5"]).all()
    assert det["brightness_ti5"].between(275, 330).all()
    # 375 m at nadir, growing toward the swath edge.
    assert det["scan"].between(0.30, 0.80).all()
    assert det["track"].between(0.30, 0.65).all()
    assert set(det["confidence"]) == {"low", "nominal", "high"}
    assert set(det["daynight"]) == {"D", "N"}
    assert set(det["satellite"]) <= {"N", "N20"}


def test_window_is_ninety_days():
    det, _, _, _ = load()
    days = det["acq_datetime"].dt.date.nunique()
    assert days == 90, days
    # Every day carries something: an empty screen is a failed screenshot.
    assert det.groupby(det["acq_datetime"].dt.date).size().min() > 0


def test_registry_has_eighteen_sites_by_class():
    _, _, sites, _ = load()
    classes = pd.Series([f["properties"]["site_class"] for f in sites["features"]])
    assert classes.value_counts().to_dict() == {
        "flare": 6, "kiln": 5, "mine": 4, "smelter": 3}
    for f in sites["features"]:
        assert f["properties"]["data_source"] == "SYNTHETIC"
        assert f["geometry"]["type"] in ("Point", "Polygon")


def test_class_frp_envelopes():
    """Each class occupies the FRP regime it is supposed to occupy."""
    _, d, _, _ = load()
    routine = d[~d["is_incident"]]
    med = routine.groupby(routine["site_id"].str[:2])["frp_mw"].median()
    assert 8 <= med["FL"] <= 20, med["FL"]      # flares, stable
    assert 3 <= med["BK"] <= 9, med["BK"]       # brick kilns
    assert 25 <= med["ST"] <= 60, med["ST"]     # steel / smelter
    # Mines are irregular by construction: high spread relative to their median.
    mines = routine[routine["site_id"].str.startswith("MN")]["frp_mw"]
    assert mines.std() / mines.median() > 0.5


def test_flares_are_low_variance_and_kilns_are_seasonal():
    _, d, _, _ = load()
    routine = d[~d["is_incident"]]
    for sid in ("FL01", "FL02", "FL04", "FL05", "FL06"):   # FL03 carries I1
        s = routine[routine["site_id"] == sid]["frp_mw"]
        assert s.std() / s.mean() < 0.30, (sid, s.std() / s.mean())
    kiln = routine[routine["site_id"].str.startswith("BK")]
    by_month = kiln.groupby(kiln["acq_datetime"].dt.month).size()
    # Kilns shut for the monsoon: late-August output far below late-May.
    assert by_month.iloc[-1] < 0.5 * by_month.iloc[0], by_month.to_dict()


def test_all_four_incidents_present():
    _, d, _, incidents = load()
    assert len(incidents["incidents"]) == 4
    counts = d[d["is_incident"]]["incident_id"].value_counts()
    for iid in ("I1", "I2", "I3", "I4"):
        assert counts.get(iid, 0) >= MIN_PTS, (iid, counts.get(iid, 0))


def test_i1_flare_blowout_trips_engine_c():
    _, d, _, _ = load()
    base = d[(d["site_id"] == "FL03") & (~d["is_incident"])]["frp_mw"]
    peak = d[d["incident_id"] == "I1"]["frp_mw"].max()
    assert peak >= 130, peak
    assert mad_z(peak, base) >= Z_THRESHOLD


def test_i2_is_unregistered_and_clusterable():
    _, d, sites, _ = load()
    i2 = d[d["incident_id"] == "I2"]
    assert len(i2) >= MIN_PTS
    # Must lie outside every known site, or Engine A never sees it.
    for f in sites["features"]:
        p = f["properties"]
        nearest = min(haversine_m(r.lon, r.lat, p["centroid_lon"], p["centroid_lat"])
                      for r in i2.itertuples())
        assert nearest > VIIRS_PIXEL_M, (p["site_id"], nearest)
    # Persistent, not a one-off: spans many days and is still burning at the end.
    assert i2["acq_datetime"].dt.date.nunique() >= 14
    assert i2["acq_datetime"].max() >= d["acq_datetime"].max() - pd.Timedelta(days=3)


def test_i3_kiln_shows_drop_then_drift_then_spike():
    _, d, _, incidents = load()
    rec = next(r for r in incidents["incidents"] if r["incident_id"] == "I3")
    clon, clat = rec["centroid"]
    i3 = d[d["incident_id"] == "I3"].copy()
    i3["drift_m"] = [haversine_m(r.lon, r.lat, clon, clat) for r in i3.itertuples()]
    i3 = i3.sort_values("acq_datetime")

    smother = i3[i3["drift_m"] <= VIIRS_PIXEL_M]
    spike = i3[i3["drift_m"] > VIIRS_PIXEL_M]
    base = d[(d["site_id"] == "BK02") & (~d["is_incident"])]["frp_mw"]

    assert smother["frp_mw"].max() < base.median(), "FRP must drop first"
    assert smother["acq_datetime"].max() < spike["acq_datetime"].min(), "drop precedes spike"
    assert spike["drift_m"].median() > VIIRS_PIXEL_M, "centroid drift must exceed the pixel radius"
    assert mad_z(spike["frp_mw"].max(), base) >= Z_THRESHOLD


def test_i4_smelter_breach_has_so2_cosignal():
    _, d, _, incidents = load()
    rec = next(r for r in incidents["incidents"] if r["incident_id"] == "I4")
    base = d[(d["site_id"] == "ST01") & (~d["is_incident"])]["frp_mw"]
    peak = d[d["incident_id"] == "I4"]["frp_mw"].max()
    assert mad_z(peak, base) >= Z_THRESHOLD

    so2 = pd.read_csv(DATA / "s5p_so2.csv")
    lon, lat = rec["centroid"]
    cell = so2[(so2["cell_lon"] - lon).abs().lt(0.05) & (so2["cell_lat"] - lat).abs().lt(0.05)]
    assert len(cell) == 90
    onset = pd.Timestamp(rec["onset_utc"]).date()
    window = cell[(pd.to_datetime(cell["date"]).dt.date >= onset)
                  & (pd.to_datetime(cell["date"]).dt.date <= onset + pd.Timedelta(days=3))]
    quiet = cell[pd.to_datetime(cell["date"]).dt.date < onset]
    assert window["so2_col_mol_m2"].max() > 5 * quiet["so2_col_mol_m2"].median()


def test_s5p_and_s2_layers():
    so2 = pd.read_csv(DATA / "s5p_so2.csv")
    assert so2["so2_col_mol_m2"].gt(0).all()
    assert so2["qa_value"].between(0, 1).all()
    assert so2.groupby("cell_id").size().nunique() == 1, "ragged grid"

    s2 = pd.read_csv(DATA / "s2_swir_index.csv")
    assert s2["nbr"].between(-1, 1).all()
    assert s2["nhi_swir"].between(-1, 1).all()
    # Cloud-masked scenes exist — the monsoon is real and the S2 branch is not
    # a reliable primary detector in this window.
    assert 0.2 < s2["valid"].mean() < 0.9


def test_reproducible_manifest():
    man = json.loads((DATA / "dataset_manifest.json").read_text())
    assert man["dataset"] == "SYNTHETIC"
    assert man["seed"] == 42
    assert man["window"]["days"] == 90
    for name, meta in man["files"].items():
        assert len(meta["sha256"]) == 64
        assert (DATA / name).stat().st_size == meta["bytes"], name


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print("PASS  %s" % name)
        except AssertionError as exc:
            failed += 1
            print("FAIL  %s: %s" % (name, exc))
        except Exception as exc:               # noqa: BLE001
            failed += 1
            print("ERROR %s: %r" % (name, exc))
    print("\n%d passed, %d failed" % (len(fns) - failed, failed))
    raise SystemExit(1 if failed else 0)
