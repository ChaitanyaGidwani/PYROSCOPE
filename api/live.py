"""Live NASA FIRMS feed — genuine near-real-time ingestion.

Polls the FIRMS NRT API for the study area, pushes anything new through the
same Router the replay uses, and broadcasts the verdicts to subscribed
WebSocket clients.

Three things worth knowing before reading further:

* **NRT latency is roughly 3 hours** from satellite overpass to API
  availability. Polling faster than ~15 minutes adds load and no data, so the
  default interval is deliberate, not lazy.
* **Quiet is the normal state.** Over a monsoon month this area produces a
  handful of detections a day, and long stretches of nothing. The status
  endpoint therefore reports last-poll time and cumulative counts, so an idle
  feed is visibly alive rather than indistinguishable from a crashed one.
* **The router is seeded from cached history first.** Engine C withholds any
  verdict below 12 baseline observations, so a poller started cold would
  classify nothing for weeks. It replays the cached window on startup, then
  goes live from the end of it.
"""
from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from engines.router import OUTCOME_ALERT, OUTCOME_REGISTRY_ADD, _jsonable

DEFAULT_INTERVAL_S = 900          # 15 minutes; NRT latency makes faster pointless
MIN_INTERVAL_S = 120


class LiveFeed:
    """Background FIRMS poller with a fan-out to WebSocket subscribers."""

    def __init__(self, state, bbox, interval_s: int = DEFAULT_INTERVAL_S,
                 sources=None):
        self.state = state
        self.bbox = bbox
        self.interval_s = max(MIN_INTERVAL_S, int(interval_s))
        self.sources = sources
        self._subs: Set[asyncio.Queue] = set()
        self._task: Optional[asyncio.Task] = None
        self._seen: Set[tuple] = set()
        self.router = None

        self.enabled = False
        self.error: Optional[str] = None
        self.started_at: Optional[str] = None
        self.last_poll_at: Optional[str] = None
        self.last_poll_new = 0
        self.polls = 0
        self.total_new = 0
        self.total_alerts = 0
        self.recent: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "error": self.error,
            "bbox": list(self.bbox),
            "poll_interval_s": self.interval_s,
            "started_at": self.started_at,
            "last_poll_at": self.last_poll_at,
            "last_poll_new_detections": self.last_poll_new,
            "polls_completed": self.polls,
            "total_new_detections": self.total_new,
            "total_alerts": self.total_alerts,
            "subscribers": len(self._subs),
            "source": "NASA FIRMS VIIRS 375 m NRT",
            "data_source": "REAL",
            "note": ("NRT latency is about 3 hours from overpass. Quiet periods are "
                     "normal and are not a fault."),
            "recent": self.recent[-20:],
        }

    # -----------------------------------------------------------------
    async def start(self) -> None:
        try:
            from ingest.firms import BBox, map_key
            map_key()                                   # raises if absent
        except Exception as exc:
            self.error = str(exc)
            self.enabled = False
            return
        self.enabled = True
        self.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    # -----------------------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    def _broadcast(self, msg: Dict[str, Any]) -> None:
        for q in list(self._subs):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                # A stalled client must not back-pressure the feed.
                self._subs.discard(q)

    # -----------------------------------------------------------------
    def _seed_router(self) -> None:
        """Warm the baselines from the cached window before going live."""
        self.router = self.state.new_session_router()
        df = self.state.detections
        self.router.replay(df)
        for r in df.to_dict("records"):
            self._seen.add((round(float(r["lat"]), 5), round(float(r["lon"]), 5),
                            str(r["acq_datetime"]), str(r.get("satellite", ""))))

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._seed_router)
        self._broadcast({"type": "seeded",
                         "baseline_detections": len(self._seen),
                         "sites": len(self.router.registry.sites)})
        while True:
            try:
                await loop.run_in_executor(None, self._poll_once)
            except Exception as exc:                       # keep the feed alive
                self.error = str(exc)[:200]
                self._broadcast({"type": "poll_error", "message": self.error})
            await asyncio.sleep(self.interval_s)

    def _poll_once(self) -> None:
        from ingest.firms import BBox, latest, to_pyroscope

        self.polls += 1
        self.last_poll_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        bb = BBox(*self.bbox)
        raw = latest(bb, sources=self.sources) if self.sources else latest(bb)
        det = to_pyroscope(raw, id_prefix="LIVE")

        fresh = []
        for r in det.to_dict("records"):
            key = (round(float(r["lat"]), 5), round(float(r["lon"]), 5),
                   str(r["acq_datetime"]), str(r["satellite"]))
            if key in self._seen:
                continue
            self._seen.add(key)
            fresh.append(r)

        self.last_poll_new = len(fresh)
        self.total_new += len(fresh)
        self._broadcast({"type": "poll", "at": self.last_poll_at,
                         "new_detections": len(fresh),
                         "poll_number": self.polls})

        for r in sorted(fresh, key=lambda x: x["acq_datetime"]):
            row = dict(r)
            row["acq_datetime"] = datetime.strptime(
                row["acq_datetime"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            audit = self.router.process(row)
            payload = {
                "type": "alert" if audit.outcome == OUTCOME_ALERT else
                        "registry_add" if audit.outcome == OUTCOME_REGISTRY_ADD else
                        "detection",
                "received_at": self.last_poll_at,
                "detection": {k: r[k] for k in
                              ("id", "lat", "lon", "acq_datetime", "frp_mw",
                               "confidence", "satellite", "daynight")},
                "outcome": audit.outcome,
                "reason": audit.reason,
                "site_id": audit.values_observed.get("site_id"),
                "data_source": "REAL",
            }
            if audit.outcome == OUTCOME_ALERT:
                self.total_alerts += 1
                payload["alert"] = self.state.alert_payload(audit, full=True)
            self.recent.append({k: payload[k] for k in
                                ("type", "received_at", "outcome", "reason", "site_id")})
            self.recent = self.recent[-50:]
            self._broadcast(payload)

    async def poll_now(self) -> Dict[str, Any]:
        """Force a poll immediately. Useful on stage: proves the feed is live
        without waiting out the interval."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._poll_once)
        return self.status()
