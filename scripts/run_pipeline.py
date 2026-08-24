#!/usr/bin/env python3
"""Replay the demo dataset through the analytical core and persist the results.

Writes:
  data/audit_trail.jsonl     one audit record per detection -- every decision,
                             not just the alerts. This is the traceability
                             artefact, not a debug log.
  data/alerts.json           the analyst queue, newest first
  data/site_registry.geojson known sites plus everything Engine A discovered

Offline, no API keys. Requires the Engine B model (`make train`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engines.classifier import AccidentClassifier, FeatureBuilder  # noqa: E402
from engines.registry import SiteRegistry                          # noqa: E402
from engines.router import Router, Thresholds, load_detections, _jsonable  # noqa: E402

DATA = ROOT / "data"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--z", type=float, default=None, help="override z-score threshold")
    ap.add_argument("--min-pts", type=int, default=None, help="override ST-DBSCAN minPts")
    ap.add_argument("--radius", type=float, default=None, help="override site radius (m)")
    args = ap.parse_args(argv)
    d = args.data

    thr = Thresholds()
    if args.z is not None:
        thr.z_score = args.z
    if args.min_pts is not None:
        thr.min_pts = args.min_pts
    if args.radius is not None:
        thr.site_radius_m = thr.drift_m = args.radius

    det = load_detections(d / "firms_detections.csv")
    reg = SiteRegistry.from_osm(d / "osm_sites.geojson")
    fb = FeatureBuilder(reg, pd.read_csv(d / "s2_swir_index.csv"),
                        pd.read_csv(d / "s5p_so2.csv"))
    try:
        clf = AccidentClassifier.load()
    except FileNotFoundError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1

    router = Router(reg, classifier=clf, feature_builder=fb, thresholds=thr)
    router.replay(det)

    with (d / "audit_trail.jsonl").open("w") as fh:
        for a in router.audits:
            fh.write(json.dumps(a.to_dict(), default=_jsonable) + "\n")
    (d / "alerts.json").write_text(json.dumps(
        [a.to_dict() for a in sorted(router.alerts, key=lambda r: r.timestamp, reverse=True)],
        indent=2, default=_jsonable) + "\n")
    (d / "site_registry.geojson").write_text(
        json.dumps(reg.to_geojson(), indent=1, default=_jsonable) + "\n")

    s = router.summary()
    print("=" * 66)
    print("PYROSCOPE analytical core — replay complete (SYNTHETIC data)")
    print("=" * 66)
    print("Thresholds : radius %.0f m | z >= %.1f | minPts %d | drift %.0f m"
          % (thr.site_radius_m, thr.z_score, thr.min_pts, thr.drift_m))
    print("Detections : %d" % s["detections"])
    print("  ALERT        %5d" % s["alerts"])
    print("  REGISTRY_ADD %5d" % s["registry_adds"])
    print("  NORMAL_LOG   %5d" % s["normal_logs"])
    print("Sites      : %d total, %d discovered by Engine A"
          % (s["sites_total"], s["sites_discovered"]))
    for site in reg.sites.values():
        if site.source == "discovered":
            print("    %s  %-14s n=%-4d median FRP %.1f MW  first seen %s"
                  % (site.site_id, site.site_class, site.detection_count,
                     site.baseline_frp_median, site.first_seen.date()))
    print("\nMost recent alerts")
    print("-" * 66)
    for a in sorted(router.alerts, key=lambda r: r.timestamp, reverse=True)[:5]:
        print("  %s  %s" % (a.timestamp[:16], a.detection_id))
        print("      %s" % a.reason)
    print("\nWritten: audit_trail.jsonl, alerts.json, site_registry.geojson")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
