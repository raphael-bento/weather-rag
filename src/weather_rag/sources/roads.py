"""Road closures and work-zone events from US DOT WZDx v4 GeoJSON feeds (keyless).

The Theme 4 example query asks both for flash-flood likelihood and *"what road
closures are reported?"*. There is no single national keyless US road-closure
API (most state 511 APIs require registration/keys), so we integrate a keyless
state WZDx v4 feed from the US DOT WZDx Feed Registry — defaulting to Florida
DOT SunGuide (`https://api.depot.fdot.gov/wzdx-latest`), which covers watched
locations (Miami, Tampa) and exposes standard WZDx v4 GeoJSON features.

Each feature is normalised into a `WeatherEvent(source="road_event", ...)` with
coordinates (`lat`, `lon`) so Qdrant's existing geo-radius filter matches it to
nearby user queries without modifying the retriever.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import requests

from ..config import settings
from ..schema import WeatherEvent, parse_iso, to_iso, utcnow

log = logging.getLogger(__name__)

FDOT_WZDX_URL = "https://api.depot.fdot.gov/wzdx-latest"

IMPACT_TO_SEVERITY = {
    "all-lanes-closed": "Severe",
    "all-lanes-open": "Minor",
    "some-lanes-closed": "Moderate",
    "alternating-one-way": "Moderate",
    "some-lanes-closed-merge-left": "Moderate",
    "some-lanes-closed-merge-right": "Moderate",
    "all-lanes-closed-shift-left": "Severe",
    "all-lanes-closed-shift-right": "Severe",
}


class WZDxRoadsClient:
    """Polls a keyless WZDx v4 GeoJSON road-events feed."""

    def __init__(self, url: str = FDOT_WZDX_URL, session: requests.Session | None = None):
        self.url = url
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": settings.nws_user_agent, "Accept": "application/geo+json, application/json"})

    def fetch(self, timeout: float = 20.0) -> tuple[list[dict[str, Any]], datetime]:
        r = self.s.get(self.url, timeout=timeout)
        fetched = utcnow()
        r.raise_for_status()
        data = r.json()
        return data.get("features", []), fetched


def _geometry_point(geometry: dict | None) -> tuple[float | None, float | None]:
    """Extract a representative (lat, lon) from Point, MultiPoint, or LineString GeoJSON."""
    if not geometry:
        return None, None
    gtype = geometry.get("type")
    coords = geometry.get("coordinates")
    if not coords:
        return None, None
    if gtype == "Point" and len(coords) >= 2:
        return float(coords[1]), float(coords[0])
    if gtype in ("MultiPoint", "LineString"):
        pts = [c for c in coords if isinstance(c, (list, tuple)) and len(c) >= 2]
        if pts:
            lon = sum(float(p[0]) for p in pts) / len(pts)
            lat = sum(float(p[1]) for p in pts) / len(pts)
            return lat, lon
    return None, None


def _iso_or_none(s: str | None) -> str | None:
    if not s:
        return None
    try:
        return to_iso(parse_iso(s))
    except ValueError:
        return None


def feature_to_event(feature: dict[str, Any], ingest_time: datetime,
                     feed_name: str = "fdot_wzdx") -> WeatherEvent:
    props = feature.get("properties") or {}
    core = props.get("core_details") or {}
    fid = str(feature.get("id") or core.get("event_id") or "")
    if not fid:
        raise ValueError("WZDx feature missing id")

    roads = core.get("road_names") or []
    road_label = ", ".join(roads) if roads else "unspecified road"
    direction = core.get("direction") or "unknown direction"
    impact = props.get("vehicle_impact") or "unknown"
    severity = IMPACT_TO_SEVERITY.get(impact, "Moderate")
    event_type = core.get("event_type") or "road-event"
    desc = (core.get("description") or "").strip()
    source_org = core.get("data_source_id") or feed_name

    event_time_iso = (
        _iso_or_none(core.get("update_date"))
        or _iso_or_none(core.get("creation_date"))
        or _iso_or_none(props.get("start_date"))
        or to_iso(ingest_time)
    )
    valid_from = _iso_or_none(props.get("start_date"))
    valid_until = _iso_or_none(props.get("end_date"))
    lat, lon = _geometry_point(feature.get("geometry"))

    title = f"Road {event_type} ({impact}) on {road_label} ({direction})"
    parts = [
        f"Road closure / work-zone report — {road_label} ({direction}), impact: {impact}, severity: {severity}.",
        f"Source: {source_org}; updated {event_time_iso}; active {valid_from or 'n/a'} to {valid_until or 'n/a'}.",
    ]
    if desc:
        parts.append(desc)

    return WeatherEvent(
        event_id=f"road:{feed_name}:{fid}",
        source="road_event",
        event_time=event_time_iso,
        ingest_time=to_iso(ingest_time),
        title=title,
        text="\n\n".join(parts),
        valid_from=valid_from,
        valid_until=valid_until,
        zones=[],
        lat=lat,
        lon=lon,
        attrs={
            "event": f"Road {event_type}",
            "severity": severity,
            "vehicle_impact": impact,
            "road_names": roads,
            "direction": direction,
            "area_desc": road_label,
            "sender": source_org,
            "partition_key": f"road:{feed_name}:{roads[0] if roads else fid}",
        },
    )


def new_events(features: list[dict[str, Any]], ingest_time: datetime, seen: set[str],
               feed_name: str = "fdot_wzdx", closures_only: bool = True) -> Iterator[WeatherEvent]:
    """Yield road events not seen before (keyed by feature id + update_date).

    When `closures_only` is True (default), features with `vehicle_impact == "all-lanes-open"`
    are skipped so open roadways are not indexed or reported as road closures.
    """
    for f in features:
        props = f.get("properties") or {}
        if closures_only and props.get("vehicle_impact") == "all-lanes-open":
            continue
        fid = str(f.get("id") or "")
        upd = (props.get("core_details") or {}).get("update_date") or ""
        sig = f"{fid}|{upd}"
        if not fid or sig in seen:
            continue
        try:
            ev = feature_to_event(f, ingest_time, feed_name=feed_name)
        except (KeyError, ValueError) as e:
            log.warning("skipping malformed WZDx feature %s: %s", fid, e)
            continue
        seen.add(sig)
        yield ev
