"""NOAA / National Weather Service alerts (https://api.weather.gov, no API key).

`/alerts/active` returns every active CAP alert in the US as GeoJSON. Each alert
*version* has its own `id`; updates and cancellations point to the versions they
replace through `references` and, for versions that have already expired, through
the `expiredReferences` parameter. ~95% of alerts carry no polygon and are located
only by their UGC zone codes (`geocode.UGC`), which is why location matching in
this project is zone-based (see geo.py).
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Iterator

import requests

from ..config import settings
from ..partitioning import vtec_event_key
from ..schema import WeatherEvent, parse_iso, to_iso, utcnow

log = logging.getLogger(__name__)

ALERTS_URL = "https://api.weather.gov/alerts/active"
HISTORY_URL = "https://api.weather.gov/alerts"
_ALERT_OID = re.compile(r"2\.49\.0\.1\.840\.0\.[^,\s]+")


class NWSAlertsClient:
    """Polls /alerts/active using conditional requests (ETag) to avoid re-downloading unchanged data."""

    def __init__(self, session: requests.Session | None = None):
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": settings.nws_user_agent, "Accept": "application/geo+json"})
        self._etag: str | None = None

    def fetch(self) -> tuple[list[dict[str, Any]], datetime]:
        """Return (features, fetch_time). Empty list when the server says 304 Not Modified."""
        headers = {"If-None-Match": self._etag} if self._etag else {}
        r = self.s.get(ALERTS_URL, params={"status": "actual"}, headers=headers, timeout=20)
        fetched = utcnow()
        if r.status_code == 304:
            return [], fetched
        r.raise_for_status()
        self._etag = r.headers.get("ETag")
        return r.json().get("features", []), fetched

    def forget_etag(self) -> None:
        """Make the next `fetch` download the full feed again."""
        self._etag = None

    def fetch_cancellations(self, since: datetime) -> list[dict[str, Any]]:
        """Cancel messages sent after `since`. `/alerts/active` never contains them."""
        params = {"status": "actual", "message_type": "cancel", "limit": 500,
                  "start": since.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        features: list[dict[str, Any]] = []
        url = HISTORY_URL
        while url:
            r = self.s.get(url, params=params, timeout=20)
            r.raise_for_status()
            page = r.json()
            features += page.get("features", [])
            url = (page.get("pagination") or {}).get("next") if page.get("features") else None
            params = None   # the next-page link already carries them
        return features


def _centroid(geometry: dict | None) -> tuple[float | None, float | None]:
    """Mean of the outer-ring vertices of a (Multi)Polygon; good enough for a geo index point."""
    if not geometry:
        return None, None
    coords = geometry.get("coordinates") or []
    if geometry.get("type") == "Polygon":
        outer_rings = coords[:1]                       # [ring]
    elif geometry.get("type") == "MultiPolygon":
        outer_rings = [poly[0] for poly in coords]     # first ring of each polygon
    else:
        return None, None
    pts = [pt for ring in outer_rings for pt in ring]
    if not pts:
        return None, None
    lon = sum(p[0] for p in pts) / len(pts)
    lat = sum(p[1] for p in pts) / len(pts)
    return lat, lon


def _iso_or_none(s: str | None) -> str | None:
    return to_iso(parse_iso(s)) if s else None


def replaced_ids(p: dict[str, Any]) -> list[str]:
    """Ids of every alert version this message replaces, expired ones included."""
    ids = [r["identifier"] for r in p.get("references") or [] if r.get("identifier")]
    for entry in (p.get("parameters") or {}).get("expiredReferences") or []:
        ids += [f"urn:oid:{oid}" for oid in _ALERT_OID.findall(entry)]
    return list(dict.fromkeys(ids))


def feature_to_event(feature: dict[str, Any], ingest_time: datetime) -> WeatherEvent:
    p = feature["properties"]
    lat, lon = _centroid(feature.get("geometry"))
    vtec = list((p.get("parameters") or {}).get("VTEC") or [])
    expires = p.get("ends") or p.get("expires")
    title = p.get("headline") or f"{p.get('event')} for {p.get('areaDesc')}"

    # Body: header line with the structured fields + description + instructions.
    parts = [
        f"{p.get('event')} — severity {p.get('severity')}, urgency {p.get('urgency')}, certainty {p.get('certainty')}.",
        f"Issued by {p.get('senderName')} at {_iso_or_none(p.get('sent'))}; "
        f"in effect from {_iso_or_none(p.get('onset') or p.get('effective'))} until {_iso_or_none(expires)}.",
        f"Areas: {p.get('areaDesc')}.",
    ]
    if p.get("description"):
        parts.append(p["description"].strip())
    if p.get("instruction"):
        parts.append("PRECAUTIONARY/PREPAREDNESS ACTIONS: " + p["instruction"].strip())

    return WeatherEvent(
        event_id=f"nws:{p['id']}",
        source="nws_alert",
        event_time=to_iso(parse_iso(p["sent"])),
        ingest_time=to_iso(ingest_time),
        title=title,
        text="\n\n".join(parts),
        valid_from=_iso_or_none(p.get("onset") or p.get("effective")),
        valid_until=_iso_or_none(expires),
        zones=list((p.get("geocode") or {}).get("UGC", [])),
        lat=lat,
        lon=lon,
        attrs={
            "alert_id": p["id"],
            "event": p.get("event"),
            "severity": p.get("severity"),
            "urgency": p.get("urgency"),
            "certainty": p.get("certainty"),
            "message_type": p.get("messageType"),     # Alert | Update | Cancel
            "references": replaced_ids(p),
            "area_desc": p.get("areaDesc"),
            "sender": p.get("senderName"),
            "vtec": vtec,
            # Stable across all versions of this alert: the Kafka key (see partitioning.py).
            "vtec_key": vtec_event_key(vtec),
        },
    )


def new_events(features: list[dict], ingest_time: datetime, seen: set[str]) -> Iterator[WeatherEvent]:
    """Yield events for alert versions not seen before (mutates `seen`)."""
    for f in features:
        aid = f.get("properties", {}).get("id")
        if not aid or aid in seen:
            continue
        try:
            ev = feature_to_event(f, ingest_time)
        except (KeyError, ValueError) as e:
            log.warning("skipping malformed alert %s: %s", aid, e)
            continue
        seen.add(aid)
        yield ev
