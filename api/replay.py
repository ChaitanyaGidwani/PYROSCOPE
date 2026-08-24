"""WebSocket replay: stream the 90-day dataset through the engines, live.

Each connection gets its **own** registry, feature builder and router. The
stream is therefore a genuine re-run of Engines A/B/C, not a recording being
played back -- sites get discovered on screen, baselines warm up on screen.

Seeking is the part that matters for a stage demo. Jumping to a bookmark
cannot simply skip ahead: Engine C withholds any verdict until a site has 12
observations, so a router dropped cold at an incident onset would emit
nothing but "baseline warming up". So a seek *fast-forwards* -- it pushes
every earlier detection through the router silently -- and only then starts
emitting. The bookmarks land a few sim-hours before onset so the presenter
sees the site behaving normally first.

Timing honesty: `speed` is a real multiplier on simulated time, but `max_gap`
caps how long the stream will sit idle between two detections. That cap
breaks strict time fidelity, and when it bites, the stream says so with a
`clock` message carrying the skipped interval. It is a demo affordance, and
it is visible in the protocol rather than hidden in it.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from engines.router import OUTCOME_ALERT, OUTCOME_REGISTRY_ADD, _jsonable

DEFAULT_SPEED = 500.0          # simulated seconds per real second
MIN_SPEED, MAX_SPEED = 1.0, 500000.0
DEFAULT_MAX_GAP_S = 1.0        # real seconds the stream will ever idle
FF_PROGRESS_EVERY = 400        # detections between fast-forward progress pings
STATS_EVERY = 40               # events between KPI pushes


@dataclass
class ReplayConfig:
    speed: float = DEFAULT_SPEED
    seek: Optional[datetime] = None
    bookmark: Optional[str] = None
    max_gap_s: float = DEFAULT_MAX_GAP_S
    include_normal: bool = True     # stream NORMAL_LOG detections too (map needs them)

    def clamp(self) -> "ReplayConfig":
        self.speed = max(MIN_SPEED, min(MAX_SPEED, float(self.speed)))
        self.max_gap_s = max(0.0, min(30.0, float(self.max_gap_s)))
        return self


def compact_detection(det: Dict[str, Any]) -> Dict[str, Any]:
    """What the map needs per detection. Full audit is fetched over REST."""
    return {
        "id": det["id"],
        "lat": round(float(det["lat"]), 5),
        "lon": round(float(det["lon"]), 5),
        "frp_mw": float(det["frp_mw"]),
        "brightness_ti4": float(det["brightness_ti4"]),
        "confidence": det["confidence"],
        "satellite": det["satellite"],
        "daynight": det["daynight"],
        "acq_datetime": det["acq_datetime"].strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


class ReplaySession:
    """One WebSocket connection's replay."""

    def __init__(self, state, config: ReplayConfig):
        self.state = state
        self.cfg = config.clamp()
        self.router = state.new_session_router()
        self.paused = False
        self.stopped = False
        self.emitted = 0
        self.alerts = 0
        self.registry_adds = 0

    # -----------------------------------------------------------------
    def _rows(self) -> List[Dict[str, Any]]:
        df = self.state.detections.sort_values("acq_datetime", kind="mergesort")
        return df.to_dict("records")

    def _resolve_start(self) -> Optional[datetime]:
        if self.cfg.bookmark:
            bm = self.state.bookmark(self.cfg.bookmark)
            if bm is None:
                raise ValueError("unknown bookmark %r" % self.cfg.bookmark)
            return datetime.strptime(bm["seek"], "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc)
        return self.cfg.seek

    # -----------------------------------------------------------------
    async def run(self, ws) -> None:
        rows = self._rows()
        start = self._resolve_start()

        await self._send(ws, {
            "type": "hello",
            "data_source": "SYNTHETIC",
            "speed": self.cfg.speed,
            "max_gap_s": self.cfg.max_gap_s,
            "window": {
                "start": self.state.window_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": self.state.window_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "seek": start.strftime("%Y-%m-%dT%H:%M:%SZ") if start else None,
            "bookmark": self.cfg.bookmark,
            "bookmarks": self.state.bookmarks(),
            "total_detections": len(rows),
            "thresholds": self.router.t.as_dict(),
        })

        # ---- fast-forward -------------------------------------------
        cursor = 0
        if start is not None:
            warm = [r for r in rows if r["acq_datetime"] < start]
            await self._send(ws, {"type": "seeking", "target":
                                  start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                  "detections_to_replay": len(warm),
                                  "note": "warming site baselines so Engine C can score"})
            for i, row in enumerate(warm):
                self.router.process(row)
                if (i + 1) % FF_PROGRESS_EVERY == 0:
                    await self._send(ws, {"type": "seeking_progress",
                                          "done": i + 1, "total": len(warm)})
                    await asyncio.sleep(0)          # keep the socket responsive
            cursor = len(warm)
            await self._send(ws, {
                "type": "seeked",
                "sim_time": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "detections_replayed": cursor,
                "sites_known": len(self.router.registry.sites),
                "alerts_during_warmup": len(self.router.alerts),
            })

        # ---- stream --------------------------------------------------
        prev_sim: Optional[datetime] = None
        for row in rows[cursor:]:
            if self.stopped:
                break
            while self.paused and not self.stopped:
                await asyncio.sleep(0.05)
            if self.stopped:
                break

            sim = row["acq_datetime"]
            if prev_sim is not None:
                gap_sim = (sim - prev_sim).total_seconds()
                wait = gap_sim / self.cfg.speed
                if wait > self.cfg.max_gap_s:
                    # Say so rather than silently bending the clock.
                    await self._send(ws, {
                        "type": "clock",
                        "sim_time": sim.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "compressed_sim_seconds": round(gap_sim - self.cfg.max_gap_s
                                                        * self.cfg.speed, 1),
                        "note": "idle interval compressed by max_gap_s"})
                    wait = self.cfg.max_gap_s
                if wait > 0:
                    await asyncio.sleep(wait)
            prev_sim = sim

            audit = self.router.process(row)
            await self._emit(ws, row, audit)

            if self.emitted % STATS_EVERY == 0:
                await self._send(ws, self._live_stats(sim))

        await self._send(ws, {"type": "end", "emitted": self.emitted,
                              "alerts": self.alerts,
                              "registry_adds": self.registry_adds})

    # -----------------------------------------------------------------
    async def _emit(self, ws, row: Dict[str, Any], audit) -> None:
        self.emitted += 1
        sim = row["acq_datetime"].strftime("%Y-%m-%dT%H:%M:%SZ")

        if audit.outcome == OUTCOME_ALERT:
            self.alerts += 1
            await self._send(ws, {
                "type": "alert", "sim_time": sim,
                "detection": compact_detection(row),
                "alert": self.state.alert_payload(audit, full=True),
            })
            return

        if audit.outcome == OUTCOME_REGISTRY_ADD:
            self.registry_adds += 1
            sid = audit.values_observed.get("new_site_id")
            site = self.router.registry.sites.get(sid)
            from .spatial import site_feature
            await self._send(ws, {
                "type": "registry_add", "sim_time": sim,
                "detection": compact_detection(row),
                "site": site_feature(site) if site else None,
                "audit": audit.to_dict(),
            })
            return

        if not self.cfg.include_normal:
            return
        v = audit.values_observed
        await self._send(ws, {
            "type": "detection", "sim_time": sim,
            "detection": compact_detection(row),
            "outcome": audit.outcome,
            "site_id": v.get("site_id"),
            "site_class": v.get("site_class"),
            "z_score": v.get("z_score"),
            "reason": audit.reason,
        })

    def _live_stats(self, sim: datetime) -> Dict[str, Any]:
        reg = self.router.registry
        return {
            "type": "stats", "sim_time": sim.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "detections_processed": len(self.router.audits),
            "alerts": len(self.router.alerts),
            "sites_total": len(reg.sites),
            "sites_discovered": sum(1 for s in reg.sites.values() if s.source == "discovered"),
        }

    @staticmethod
    async def _send(ws, payload: Dict[str, Any]) -> None:
        await ws.send_text(json.dumps(payload, default=_jsonable))

    # -----------------------------------------------------------------
    def handle_control(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Presenter controls. A stage demo needs to be able to stop talking."""
        action = str(msg.get("action", "")).lower()
        if action == "pause":
            self.paused = True
        elif action == "resume":
            self.paused = False
        elif action == "stop":
            self.stopped = True
        elif action == "speed":
            try:
                self.cfg.speed = float(msg.get("value", self.cfg.speed))
                self.cfg.clamp()
            except (TypeError, ValueError):
                return {"type": "error", "message": "speed must be a number"}
        else:
            return {"type": "error", "message": "unknown action %r" % action}
        return {"type": "ack", "action": action, "paused": self.paused,
                "speed": self.cfg.speed}
