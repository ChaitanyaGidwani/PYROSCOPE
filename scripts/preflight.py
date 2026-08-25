#!/usr/bin/env python3
"""Demo-night readiness check.

Answers one question: if we run `make demo` right now, on this laptop, with
the network unplugged, does it work?

Every check names the command that fixes it, because the moment to discover a
missing model is not thirty seconds before the judges sit down.

Exit codes:  0 ready   1 something is missing (each failure prints its fix)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"
if not sys.stdout.isatty():
    GREEN = RED = YELLOW = DIM = RESET = ""

results: list = []


def check(name: str, ok: bool, detail: str = "", fix: str = "", warn_only: bool = False):
    results.append({"name": name, "ok": ok, "detail": detail, "fix": fix,
                    "warn_only": warn_only})
    mark = f"{GREEN}PASS{RESET}" if ok else (f"{YELLOW}WARN{RESET}" if warn_only
                                             else f"{RED}FAIL{RESET}")
    print(f"  [{mark}] {name:<38} {DIM}{detail}{RESET}")
    if not ok and fix:
        print(f"         {YELLOW}fix:{RESET} {fix}")
    return ok


# ---------------------------------------------------------------- checks
def check_python_deps() -> None:
    print("\nRuntime dependencies")
    for mod, fix in [
        ("numpy", "pip install -r requirements.txt"),
        ("pandas", "pip install -r requirements.txt"),
        ("fastapi", "pip install -r requirements.txt"),
        ("uvicorn", "pip install -r requirements.txt"),
        ("pyarrow", "pip install -r requirements.txt"),
    ]:
        try:
            m = importlib.import_module(mod)
            check(mod, True, getattr(m, "__version__", ""))
        except Exception as exc:
            check(mod, False, str(exc)[:60], fix)

    # LightGBM is the one that bites on macOS: the wheel installs fine and
    # then fails at import because Apple ships no OpenMP runtime.
    try:
        import lightgbm
        check("lightgbm", True, lightgbm.__version__)
    except OSError as exc:
        hint = ("brew install libomp   (the wheel links against the OpenMP runtime, "
                "which macOS does not ship)")
        check("lightgbm", False, "imports but cannot load its native library",
              hint if "libomp" in str(exc) else str(exc)[:70])
    except Exception as exc:
        check("lightgbm", False, str(exc)[:60], "pip install -r requirements.txt")


def check_dataset() -> None:
    print("\nDataset  (synthetic, regenerated from seed)")
    manifest = DATA / "dataset_manifest.json"
    if not check("dataset manifest", manifest.exists(), str(manifest.name),
                 "make data"):
        return
    man = json.loads(manifest.read_text())
    check("seed recorded", "seed" in man, f"seed={man.get('seed')}")

    intact, bad = True, []
    for name, meta in man["files"].items():
        p = DATA / name
        if not p.exists():
            intact, _ = False, bad.append(f"{name} missing")
            continue
        if p.stat().st_size != meta["bytes"]:
            intact = False
            bad.append(f"{name} size changed")
    check("dataset files intact", intact,
          f"{len(man['files'])} files, {man['counts']['detections']} detections"
          if intact else "; ".join(bad[:3]),
          "make data   (regenerates deterministically from the seed)")


def check_model() -> None:
    print("\nEngine B model")
    model = DATA / "engine_b_model.txt"
    metrics = DATA / "engine_b_metrics.json"
    if not check("trained model", model.exists(),
                 f"{model.stat().st_size // 1024} KB" if model.exists() else "absent",
                 "make train"):
        return
    if check("metrics recorded", metrics.exists(), "", "make train"):
        m = json.loads(metrics.read_text())
        oof = m.get("out_of_fold", {})
        check("metrics are measured, not placeholder",
              bool(oof.get("precision") is not None),
              f"precision {oof.get('precision')} · recall {oof.get('recall')} "
              f"· AUC {m.get('out_of_fold_roc_auc')}")


def check_dashboard() -> None:
    print("\nDashboard bundle")
    dist = ROOT / "web" / "dist"
    check("built bundle", (dist / "index.html").exists(), "web/dist/index.html",
          "make web-build")
    assets = dist / "assets"
    check("bundle assets", assets.exists() and any(assets.glob("*.js")),
          f"{len(list(assets.glob('*'))) if assets.exists() else 0} files",
          "make web-build")
    base = dist / "basemap"
    n = len(list(base.glob("*.geojson"))) if base.exists() else 0
    check("offline basemap", n >= 5, f"{n} Natural Earth layers",
          "python3 scripts/fetch_basemap.py   (needs network ONCE, then cached)")
    check("node_modules present", (ROOT / "web" / "node_modules").exists(),
          "", "cd web && npm install", warn_only=True)


# Hosts a map or font stack would actually fetch during normal use. Any of
# these in the bundle means the demo depends on the venue's Wi-Fi.
LIVE_FETCH_HOSTS = (
    "api.mapbox.com", "tile.openstreetmap", "basemaps.cartocdn",
    "tiles.stadiamaps", "fonts.googleapis.com", "fonts.gstatic.com",
    "tiles.openfreemap", "demotiles.maplibre.org",
)
# References that exist in the bundle but can only fire behind an explicit
# debug flag. Reported, not blocking — calling these failures would train
# everyone to ignore the check.
DEBUG_ONLY_HOSTS = ("spectorjs", "webgl-debug")


def check_offline_safety() -> None:
    """The venue Wi-Fi is not a dependency. Prove it before demo day."""
    print("\nOffline safety")
    dist = ROOT / "web" / "dist" / "assets"
    if not dist.exists():
        check("no live-fetch hosts in bundle", False, "bundle not built", "make web-build")
        return

    text = "".join(f.read_text(errors="ignore")
                   for f in list(dist.glob("*.js")) + list(dist.glob("*.css")))
    live = sorted({h for h in LIVE_FETCH_HOSTS if h in text})
    check("no live-fetch hosts in bundle", not live,
          "no tile, font or style host referenced" if not live else ", ".join(live),
          "remove the external reference — the demo runs with no network")

    # deck.gl will pull worker scripts from unpkg unless workers are off.
    main_src = (ROOT / "web" / "src" / "main.jsx").read_text()
    check("loaders.gl workers disabled", "setLoaderOptions" in main_src
          and "worker: false" in main_src,
          "no lazy CDN worker fetch",
          "call setLoaderOptions({worker: false}) in web/src/main.jsx")

    debug = sorted({h for h in DEBUG_ONLY_HOSTS if h in text})
    if debug:
        print(f"         {DIM}note: debug-only URLs present ({', '.join(debug)}); "
              f"inert unless a debug flag is set{RESET}")


def check_port(port: int) -> None:
    """Free is good. Occupied by *our own* API is fine too -- that is just the
    demo already running. Occupied by something else is blocking, because
    uvicorn will fail to bind and the failure is easy to misread."""
    print("\nServing")
    s = socket.socket()
    s.settimeout(0.4)
    busy = s.connect_ex(("127.0.0.1", port)) == 0
    s.close()

    if not busy:
        check(f"port {port} available", True, "free")
        return

    ours = False
    try:
        import urllib.request
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
            body = json.load(r)
            ours = body.get("data_source") == "SYNTHETIC"
            ready = body.get("ready")
    except Exception:
        ready = False

    if ours:
        check(f"port {port}", True,
              "PYROSCOPE already running here"
              + (" and ready" if ready else " but still starting"))
    else:
        check(f"port {port} available", False,
              "occupied by something that is not PYROSCOPE",
              f"lsof -ti tcp:{port} | xargs kill    (or run: make demo PORT=8001)")


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    print("=" * 66)
    print("PYROSCOPE — demo preflight")
    print("=" * 66)

    check_python_deps()
    check_dataset()
    check_model()
    check_dashboard()
    check_offline_safety()
    check_port(args.port)

    fails = [r for r in results if not r["ok"] and not r["warn_only"]]
    warns = [r for r in results if not r["ok"] and r["warn_only"]]

    print("\n" + "=" * 66)
    if fails:
        print(f"{RED}NOT READY{RESET} — {len(fails)} blocking issue(s):")
        for r in fails:
            print(f"  · {r['name']}  ->  {r['fix'] or 'see above'}")
        print(f"\n{YELLOW}Shortcut:{RESET} `make ensure` builds everything that is missing.")
        return 1
    if warns:
        print(f"{GREEN}READY{RESET}  ({len(warns)} warning(s), none blocking)")
    else:
        print(f"{GREEN}READY{RESET} — run `make demo`, then open http://127.0.0.1:%d/app"
              % args.port)
    print("Runs fully offline. No API keys, no network.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
