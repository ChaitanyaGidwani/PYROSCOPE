"""Request/response schemas.

GeoJSON responses are returned as plain dicts: modelling a FeatureCollection
in Pydantic buys nothing here and would only risk the response drifting from
the spec. Schemas are used where they earn their place -- validating analyst
input, and giving the OpenAPI page a real shape for the KPI payload.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AckRequest(BaseModel):
    analyst: str = Field(..., min_length=1, max_length=120,
                         description="Who acknowledged the alert.")
    note: str = Field("", max_length=2000,
                      description="Optional analyst note recorded in the audit trail.")


class AckState(BaseModel):
    acknowledged: bool
    acknowledged_at: Optional[str] = None
    analyst: Optional[str] = None
    note: Optional[str] = None


class AckResponse(BaseModel):
    alert_id: str
    ack: AckState
    reason: str


class HealthResponse(BaseModel):
    status: str
    ready: bool
    data_source: str = "SYNTHETIC"
    detections_loaded: int = 0
    alerts: int = 0
    sites: int = 0
    detail: Optional[str] = None


class WindowInfo(BaseModel):
    start: str
    end: str
    days: int


class StatsResponse(BaseModel):
    """KPI tiles. Every number here is measured on the synthetic replay."""
    data_source: str
    window: WindowInfo
    sites: Dict[str, Any]
    detections_processed: int
    alerts: Dict[str, Any]
    time_to_alert: Dict[str, Any]
    classifier: Dict[str, Any]
    false_alerts_on_routine: Optional[Dict[str, Any]] = None
    thresholds: Dict[str, Any]


class Bookmark(BaseModel):
    name: str
    label: str
    description: str
    seek: str
    incident_id: Optional[str] = None
    onset: Optional[str] = None
    site_id: Optional[str] = None
    centroid: Optional[List[float]] = None
