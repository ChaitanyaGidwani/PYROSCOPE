"""PYROSCOPE serving layer — FastAPI REST + WebSocket live feed.

Stage 4 of the pipeline. GeoJSON is served directly from this app; pg_tileserv
and GeoServer would sit here in production, and at ~4,300 detections vector
tiling would buy nothing. The client contract -- fetch features, render
features -- is the same either way.

Run:  make api      (uvicorn api.main:app --reload --port 8000)
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engines.router import OUTCOME_ALERT

from .live import DEFAULT_INTERVAL_S, LiveFeed
from .models import (AckRequest, AckResponse, Bookmark, HealthResponse,
                     StatsResponse)
from .replay import DEFAULT_MAX_GAP_S, DEFAULT_SPEED, ReplayConfig, ReplaySession
from .spatial import (WORLD_BBOX, detections_to_geojson, parse_bbox, parse_time,
                      sites_to_geojson)
from .state import STATE

MAX_DETECTION_LIMIT = 20000

# Study area, and the live feed that watches it. Polling is opt-in: set
# PYROSCOPE_LIVE=1. The demo laptop runs offline, so the default is off and
# the replay is what drives the console.
STUDY_BBOX = (85.0, 22.0, 86.5, 23.2)
LIVE = LiveFeed(STATE, STUDY_BBOX,
                interval_s=int(os.environ.get("PYROSCOPE_LIVE_INTERVAL",
                                              DEFAULT_INTERVAL_S)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The boot replay (~4 s) is what guarantees no endpoint is ever empty.
    try:
        await asyncio.get_running_loop().run_in_executor(None, STATE.load)
    except Exception as exc:                                  # pragma: no cover
        STATE.load_error = str(exc)
        print("STARTUP FAILED: %s" % exc)
    if os.environ.get("PYROSCOPE_LIVE") == "1" and STATE.ready:
        await LIVE.start()
        print("Live FIRMS feed: %s" % ("polling every %ds" % LIVE.interval_s
                                       if LIVE.enabled else "disabled — %s" % LIVE.error))
    yield
    await LIVE.stop()


app = FastAPI(
    title="PYROSCOPE API",
    version="0.1.0",
    description=("Space-based industrial activity monitoring. All data served by this "
                 "API is SYNTHETIC and replayed; see README 'Demo substitutions'."),
    lifespan=lifespan,
)

# Open for localhost on any port — the dashboard dev server picks its own.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_ready() -> None:
    if not STATE.ready:
        raise HTTPException(status_code=503,
                            detail=STATE.load_error or "service still starting")


# =====================================================================
@app.get("/", tags=["meta"], summary="Route index")
def index() -> Dict[str, Any]:
    return {
        "service": "PYROSCOPE API",
        "data_source": "SYNTHETIC",
        "ready": STATE.ready,
        "docs": "/docs",
        "dashboard": "/app" if WEB_DIST.exists() else "not built — run `make web-build`",
        "routes": {
            "GET  /api/sites": "site registry as GeoJSON (known + Engine A discoveries)",
            "GET  /api/detections": "detections as GeoJSON; ?from=&to=&bbox=&limit=",
            "GET  /api/sites/{id}/series": "FRP history, baseline band, co-signals",
            "GET  /api/alerts": "alert queue, newest first, with audit",
            "GET  /api/alerts/{id}": "full audit trail and engine reasoning",
            "POST /api/alerts/{id}/ack": "analyst acknowledges an alert",
            "GET  /api/stats": "KPI tiles",
            "GET  /api/bookmarks": "named demo jump points",
            "GET  /api/spatial/sql": "SQL executed, and the PostGIS it ports to",
            "WS   /ws/live": "replay stream; ?speed=&seek=&bookmark=",
            "GET  /api/live/status": "live NASA FIRMS feed status",
            "POST /api/live/poll": "force an immediate FIRMS poll",
            "WS   /ws/realtime": "live FIRMS feed (real near-real-time data)",
        },
    }


@app.get("/api/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    if not STATE.ready:
        return HealthResponse(status="starting", ready=False, detail=STATE.load_error)
    return HealthResponse(status="ok", ready=True,
                          detections_loaded=STATE.store.count_detections(),
                          alerts=len(STATE.alerts),
                          sites=len(STATE.registry.sites))


# =====================================================================
@app.get("/api/sites", tags=["map"], summary="Site registry as GeoJSON")
def get_sites(
    bbox: Optional[str] = Query(None, description="minLon,minLat,maxLon,maxLat"),
    site_class: Optional[List[str]] = Query(None, description="repeatable class filter"),
    source: Optional[str] = Query(None, pattern="^(osm|discovered)$"),
) -> Dict[str, Any]:
    """Known sites carry their OSM footprint; sites Engine A discovered carry the
    convex hull it learned. Both include baseline FRP median/MAD, so the client
    can show what "normal" means for a site without a second round trip."""
    _require_ready()
    try:
        box = parse_bbox(bbox)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return sites_to_geojson(STATE.registry.sites.values(), bbox=box,
                            classes=site_class, source=source)


@app.get("/api/sites/{site_id}/series", tags=["map"],
         summary="Per-site FRP history, baseline band and co-signals")
def get_site_series(site_id: str) -> Dict[str, Any]:
    """Backs the alert detail panel: the FRP time series Engine C actually
    scored against, its median +/- MAD band, the alert instants, and the
    Sentinel-2 / Sentinel-5P co-signals for the same location."""
    _require_ready()
    detail = STATE.site_detail(site_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="no site %r" % site_id)
    return detail


@app.get("/api/detections", tags=["map"], summary="Detections as GeoJSON")
def get_detections(
    from_: Optional[str] = Query(None, alias="from", description="ISO-8601 UTC, inclusive"),
    to: Optional[str] = Query(None, description="ISO-8601 UTC, exclusive"),
    bbox: Optional[str] = Query(None, description="minLon,minLat,maxLon,maxLat"),
    limit: int = Query(5000, ge=1, le=MAX_DETECTION_LIMIT),
    annotate: bool = Query(False, description="attach the router's site attribution"),
) -> Dict[str, Any]:
    """`annotate=true` adds the site_id / site_class / outcome the router
    actually assigned to each detection. It is read from the audit trail rather
    than recomputed, so the map cannot disagree with the alert queue about
    which site a pixel belonged to."""
    _require_ready()
    try:
        box = parse_bbox(bbox)
        t_from = parse_time(from_, STATE.window_start)
        t_to = parse_time(to, STATE.window_end + timedelta(seconds=1))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if t_from > t_to:
        raise HTTPException(status_code=400, detail="'from' must be before 'to'")

    rows = STATE.store.query_detections(t_from, t_to, box, limit=limit)
    if annotate:
        for r in rows:
            a = STATE.audit_by_id.get(r["id"])
            if a is None:
                continue
            v = a.values_observed
            r["site_id"] = v.get("site_id") or v.get("new_site_id")
            r["site_class"] = v.get("site_class") or v.get("new_site_class") or "unknown"
            r["outcome"] = a.outcome
    return detections_to_geojson(
        rows,
        query={"from": t_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
               "to": t_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
               "bbox": list(box), "limit": limit},
        truncated=len(rows) >= limit)


# =====================================================================
@app.get("/api/alerts", tags=["alerts"], summary="Alert queue, newest first")
def get_alerts(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    acknowledged: Optional[bool] = Query(None),
    site_id: Optional[str] = Query(None),
    since: Optional[str] = Query(None, description="ISO-8601 UTC"),
    full: bool = Query(True, description="embed the complete audit record"),
) -> Dict[str, Any]:
    """Every row carries why it fired: the engine path, the thresholds applied,
    the values observed, and the classifier's top three SHAP drivers."""
    _require_ready()
    items = STATE.alerts
    if since:
        try:
            t = parse_time(since, STATE.window_start)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        cut = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        items = [a for a in items if a.timestamp >= cut]
    if site_id:
        items = [a for a in items
                 if (a.values_observed.get("site_id")
                     or a.values_observed.get("new_site_id")) == site_id]
    if acknowledged is not None:
        items = [a for a in items
                 if (a.detection_id in STATE.acks) == acknowledged]

    page = items[offset:offset + limit]
    return {
        "data_source": "SYNTHETIC",
        "total": len(items),
        "limit": limit,
        "offset": offset,
        "alerts": [STATE.alert_payload(a, full=full) for a in page],
    }


@app.get("/api/alerts/{alert_id}", tags=["alerts"],
         summary="Full audit trail and engine reasoning")
def get_alert(alert_id: str) -> Dict[str, Any]:
    """Resolves any detection id, not only alerting ones. A "why did this NOT
    alert?" question is as important as the alerts themselves, and the audit
    trail answers both."""
    _require_ready()
    audit = STATE.audit_by_id.get(alert_id)
    if audit is None:
        raise HTTPException(status_code=404, detail="no detection %r" % alert_id)
    payload = STATE.alert_payload(audit, full=True)
    payload["is_alert"] = audit.outcome == OUTCOME_ALERT
    return payload


@app.post("/api/alerts/{alert_id}/ack", response_model=AckResponse, tags=["alerts"],
          summary="Analyst acknowledges an alert")
def ack_alert(alert_id: str, body: AckRequest) -> AckResponse:
    _require_ready()
    audit = STATE.audit_by_id.get(alert_id)
    if audit is None:
        raise HTTPException(status_code=404, detail="no detection %r" % alert_id)
    if audit.outcome != OUTCOME_ALERT:
        raise HTTPException(status_code=409,
                            detail="detection %s is %s, not an alert"
                                   % (alert_id, audit.outcome))
    ack = STATE.acknowledge(alert_id, analyst=body.analyst.strip(), note=body.note.strip())
    return AckResponse(alert_id=alert_id, ack=ack.to_dict(), reason=audit.reason)


# =====================================================================
@app.get("/api/stats", response_model=StatsResponse, tags=["kpi"],
         summary="KPI tiles")
def get_stats() -> Dict[str, Any]:
    """Classifier figures are the out-of-fold cross-validation numbers, carried
    with their caveat. Nothing here is a round number someone liked."""
    _require_ready()
    return STATE.stats()


@app.get("/api/bookmarks", response_model=List[Bookmark], tags=["demo"],
         summary="Named jump points for the live replay")
def get_bookmarks() -> List[Dict[str, Any]]:
    _require_ready()
    return STATE.bookmarks()


@app.get("/api/spatial/sql", tags=["meta"],
         summary="The SQL executed, and the PostGIS it ports to")
def get_spatial_sql() -> Dict[str, str]:
    """CLAUDE.md requires the spatial layer be swappable for PostGIS. This
    endpoint exists so that claim is inspectable rather than asserted."""
    _require_ready()
    return STATE.store.explain()


# =====================================================================
# =====================================================================
# Live NASA FIRMS feed  (real data, near-real-time)
# =====================================================================
@app.get("/api/live/status", tags=["live"], summary="Live FIRMS feed status")
def live_status() -> Dict[str, Any]:
    """Whether the poller is running, when it last ran, and what it found.

    Reports counts even when nothing arrived: over a monsoon month this area
    goes quiet for days at a time, and a silent feed must be distinguishable
    from a dead one."""
    return LIVE.status()


@app.post("/api/live/poll", tags=["live"], summary="Force an immediate FIRMS poll")
async def live_poll() -> Dict[str, Any]:
    """Poll now rather than waiting out the interval."""
    if not LIVE.enabled:
        raise HTTPException(status_code=503,
                            detail=LIVE.error or "live feed disabled; start with PYROSCOPE_LIVE=1")
    return await LIVE.poll_now()


@app.websocket("/ws/realtime")
async def ws_realtime(ws: WebSocket) -> None:
    """Subscribe to the live FIRMS feed.

    Distinct from /ws/live, which replays the historical window. This one
    emits only what the satellites have actually just seen.
    """
    await ws.accept()
    if not LIVE.enabled:
        await ws.send_text(json.dumps({
            "type": "error",
            "message": LIVE.error or "live feed disabled; start with PYROSCOPE_LIVE=1"}))
        await ws.close()
        return
    q = LIVE.subscribe()
    try:
        await ws.send_text(json.dumps({"type": "hello", "mode": "realtime",
                                       "status": LIVE.status()}, default=_jsonable))
        while True:
            msg = await q.get()
            await ws.send_text(json.dumps(msg, default=_jsonable))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        LIVE.unsubscribe(q)


@app.websocket("/ws/live")
async def ws_live(
    ws: WebSocket,
    speed: float = Query(DEFAULT_SPEED, description="simulated seconds per real second"),
    seek: Optional[str] = Query(None, description="ISO-8601 UTC to jump to"),
    bookmark: Optional[str] = Query(None, description="named jump point, see /api/bookmarks"),
    max_gap: float = Query(DEFAULT_MAX_GAP_S, description="cap on real idle seconds"),
    normal: bool = Query(True, description="stream NORMAL_LOG detections too"),
) -> None:
    await ws.accept()
    if not STATE.ready:
        await ws.send_text(json.dumps({"type": "error",
                                       "message": STATE.load_error or "starting"}))
        await ws.close()
        return

    try:
        cfg = ReplayConfig(
            speed=speed,
            seek=parse_time(seek, STATE.window_start) if seek else None,
            bookmark=bookmark,
            max_gap_s=max_gap,
            include_normal=normal,
        )
        session = ReplaySession(STATE, cfg)
        session._resolve_start()          # validate the bookmark before streaming
    except ValueError as exc:
        await ws.send_text(json.dumps({"type": "error", "message": str(exc)}))
        await ws.close()
        return

    async def control_loop() -> None:
        """Presenter controls: pause / resume / stop / speed."""
        try:
            while not session.stopped:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except ValueError:
                    await ws.send_text(json.dumps(
                        {"type": "error", "message": "control messages must be JSON"}))
                    continue
                reply = session.handle_control(msg)
                if reply:
                    await ws.send_text(json.dumps(reply))
        except (WebSocketDisconnect, RuntimeError):
            session.stopped = True

    controller = asyncio.create_task(control_loop())
    try:
        await session.run(ws)
    except WebSocketDisconnect:
        pass
    finally:
        session.stopped = True
        controller.cancel()
        try:
            await ws.close()
        except RuntimeError:
            pass


# =====================================================================
# Dashboard
#
# The built bundle is served from this app so `make api` is the only process
# the demo laptop needs: one origin, no dev server, no network.
# =====================================================================
WEB_DIST = Path(__file__).resolve().parents[1] / "web" / "dist"

if WEB_DIST.exists():
    app.mount("/app/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")
    if (WEB_DIST / "basemap").exists():
        app.mount("/app/basemap",
                  StaticFiles(directory=WEB_DIST / "basemap"), name="basemap")

    @app.get("/app", include_in_schema=False)
    @app.get("/app/{path:path}", include_in_schema=False)
    def dashboard(path: str = "") -> FileResponse:
        # index.html must always revalidate. Its asset references are
        # content-hashed, so a cached copy silently pins the browser to an old
        # bundle -- you rebuild, reload, and see yesterday's UI with no error
        # to explain it. The hashed assets themselves cache freely.
        return FileResponse(WEB_DIST / "index.html", headers={
            "Cache-Control": "no-cache, must-revalidate",
        })


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):                  # pragma: no cover
    return JSONResponse(status_code=400, content={"detail": str(exc)})
