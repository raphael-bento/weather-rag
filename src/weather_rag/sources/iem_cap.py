"""Iowa Environmental Mesonet (IEM) CAP v1.2 archive loader.

The live NWS `/alerts` API only retains the last 7 days of alerts. To replay a
real historical severe-weather day deterministically (for experiments and the
live defense demo), this module fetches and parses the keyless hourly NWS CAP
archive hosted by Iowa State University:

    https://mtarchive.geol.iastate.edu/YYYY/MM/DD/text/cap/YYYYMMDDHH_cap.txt

Each hourly text file is a concatenation of NOAAPort WMO-headed CAP v1.2 XML
`<alert>` documents. We filter to `<status>Actual</status>` (dropping NWS
KEEPALIVE / Test messages) and normalise every alert into the exact same
`WeatherEvent(source="nws_alert", ...)` format as `sources/nws.py`, so the
output JSONL can be fed directly into `python -m weather_rag replay`.
"""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import requests

from ..config import settings
from ..partitioning import vtec_event_key
from ..schema import WeatherEvent, parse_iso, to_iso, utcnow

log = logging.getLogger(__name__)

IEM_BASE_URL = "https://mtarchive.geol.iastate.edu"
CAP_NS = "urn:oasis:names:tc:emergency:cap:1.2"
_ALERT_RE = re.compile(r"<alert\b[^>]*>.*?</alert>", re.DOTALL)
_ALERT_OID = re.compile(r"2\.49\.0\.1\.840\.0\.[^,\s]+")


def _tag(name: str) -> str:
    return f"{{{CAP_NS}}}{name}"


def _text(elem: ET.Element | None, child: str) -> str | None:
    if elem is None:
        return None
    node = elem.find(_tag(child))
    if node is None:
        node = elem.find(child)
    if node is None or not node.text:
        return None
    val = node.text.strip()
    return val or None


def _findall(elem: ET.Element, child: str) -> list[ET.Element]:
    found = elem.findall(_tag(child))
    return found if found else elem.findall(child)


def _iso_or_none(s: str | None) -> str | None:
    return to_iso(parse_iso(s)) if s else None


def _parse_references(raw: str | None, expired_entries: Iterable[str] | None = None) -> list[str]:
    """Parse CAP v1.2 `<references>` plus `expiredReferences` parameter entries -> deduplicated ids."""
    refs: list[str] = []
    if raw:
        for token in raw.split():
            parts = token.split(",")
            if len(parts) >= 2 and parts[1]:
                refs.append(parts[1])
    for entry in expired_entries or []:
        refs.extend(f"urn:oid:{oid}" for oid in _ALERT_OID.findall(entry or ""))
    return list(dict.fromkeys(refs))


def _polygon_centroid(poly_text: str | None) -> tuple[float | None, float | None]:
    """Parse CAP `<polygon>` ('lat,lon lat,lon ...') -> mean (lat, lon)."""
    if not poly_text:
        return None, None
    lats, lons = [], []
    for pair in poly_text.split():
        if "," not in pair:
            continue
        try:
            lat_s, lon_s = pair.split(",", 1)
            lats.append(float(lat_s))
            lons.append(float(lon_s))
        except ValueError:
            continue
    if not lats:
        return None, None
    return sum(lats) / len(lats), sum(lons) / len(lons)


def iter_cap_alerts(raw_text: str) -> Iterator[str]:
    """Yield each `<alert>...</alert>` XML snippet from a concatenated IEM hourly file."""
    for m in _ALERT_RE.finditer(raw_text):
        yield m.group(0)


def parse_cap_xml(xml_text: str, ingest_time: datetime | None = None) -> WeatherEvent | None:
    """Convert one CAP v1.2 `<alert>` XML document into a `WeatherEvent`.

    Returns `None` for non-Actual alerts (e.g. NWS KEEPALIVE `Test` messages) or
    alerts missing an `<info>` block.
    """
    root = ET.fromstring(xml_text)
    status = _text(root, "status")
    if status != "Actual":
        return None

    alert_id = _text(root, "identifier")
    sent_raw = _text(root, "sent")
    if not alert_id or not sent_raw:
        return None

    infos = _findall(root, "info")
    if not infos:
        return None
    # Prefer English `<info>` block when multiple languages exist.
    info = next((i for i in infos if (_text(i, "language") or "en-US").lower().startswith("en")), infos[0])

    event = _text(info, "event") or "Weather Alert"
    severity = _text(info, "severity")
    urgency = _text(info, "urgency")
    certainty = _text(info, "certainty")
    sender_name = _text(info, "senderName")
    effective = _text(info, "effective")
    onset = _text(info, "onset")
    expires = _text(info, "expires")
    headline = _text(info, "headline")
    description = _text(info, "description")
    instruction = _text(info, "instruction")

    params: dict[str, list[str]] = {}
    for p in _findall(info, "parameter"):
        vn = _text(p, "valueName")
        val = _text(p, "value")
        if vn and val:
            params.setdefault(vn, []).append(val)

    # Extract UGC zone codes, area descriptions, and first polygon centroid across `<area>` blocks.
    zones: list[str] = []
    seen_zones: set[str] = set()
    area_descs: list[str] = []
    lat, lon = None, None
    for area in _findall(info, "area"):
        ad = _text(area, "areaDesc")
        if ad:
            area_descs.append(ad)
        for gc in _findall(area, "geocode"):
            if _text(gc, "valueName") == "UGC":
                code = _text(gc, "value")
                if code and code not in seen_zones:
                    seen_zones.add(code)
                    zones.append(code)
        if lat is None:
            lat, lon = _polygon_centroid(_text(area, "polygon"))

    area_desc = "; ".join(area_descs) if area_descs else None
    valid_until_raw = (params.get("eventEndingTime") or [None])[0] or expires
    sent_iso = to_iso(parse_iso(sent_raw))
    valid_from_iso = _iso_or_none(onset or effective)
    valid_until_iso = _iso_or_none(valid_until_raw)
    title = headline or f"{event} for {area_desc or 'US'}"

    parts = [
        f"{event} — severity {severity}, urgency {urgency}, certainty {certainty}.",
        f"Issued by {sender_name} at {sent_iso}; in effect from {valid_from_iso} until {valid_until_iso}.",
        f"Areas: {area_desc}.",
    ]
    if description:
        parts.append(description)
    if instruction:
        parts.append("PRECAUTIONARY/PREPAREDNESS ACTIONS: " + instruction)

    # Use `sent` as `ingest_time` by default so historical replays preserve true inter-arrival spacing.
    ing_iso = to_iso(ingest_time) if ingest_time is not None else sent_iso

    vtec = list(params.get("VTEC") or [])
    refs = _parse_references(_text(root, "references"), params.get("expiredReferences"))

    attrs: dict = {
        "alert_id": alert_id,
        "event": event,
        "severity": severity,
        "urgency": urgency,
        "certainty": certainty,
        "message_type": _text(root, "msgType"),
        "references": refs,
        "area_desc": area_desc,
        "sender": sender_name,
        "vtec": vtec,
        "vtec_key": vtec_event_key(vtec),
    }
    if "flashFloodDamageThreat" in params:
        attrs["flash_flood_damage_threat"] = params["flashFloodDamageThreat"][0]
    if "flashFloodDetection" in params:
        attrs["flash_flood_detection"] = params["flashFloodDetection"][0]

    return WeatherEvent(
        event_id=f"nws:{alert_id}",
        source="nws_alert",
        event_time=sent_iso,
        ingest_time=ing_iso,
        title=title,
        text="\n\n".join(parts),
        valid_from=valid_from_iso,
        valid_until=valid_until_iso,
        zones=zones,
        lat=lat,
        lon=lon,
        attrs=attrs,
    )


def parse_iem_file(raw_text: str, ingest_time: datetime | None = None) -> list[WeatherEvent]:
    """Parse all `Actual` CAP alerts from a raw IEM hourly text file."""
    events: list[WeatherEvent] = []
    for snippet in iter_cap_alerts(raw_text):
        try:
            ev = parse_cap_xml(snippet, ingest_time=ingest_time)
        except (ET.ParseError, ValueError) as e:
            log.warning("skipping malformed CAP XML block: %s", e)
            continue
        if ev is not None:
            events.append(ev)
    return events


def iem_hour_url(date_str: str, hour: int) -> str:
    """Build the IEM mtarchive URL for `date_str` ('YYYY-MM-DD') and UTC `hour` (0..23)."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    ymd = dt.strftime("%Y%m%d")
    return f"{IEM_BASE_URL}/{dt:%Y}/{dt:%m}/{dt:%d}/text/cap/{ymd}{hour:02d}_cap.txt"


def fetch_iem_hour(date_str: str, hour: int, session: requests.Session | None = None,
                   timeout: float = 30.0) -> list[WeatherEvent]:
    """Download and parse one UTC hour of NWS CAP alerts from IEM."""
    s = session or requests.Session()
    url = iem_hour_url(date_str, hour)
    headers = {"User-Agent": f"Mozilla/5.0 ({settings.nws_user_agent})"}
    r = s.get(url, headers=headers, timeout=timeout)
    if r.status_code == 404:
        log.warning("IEM archive missing %s (404)", url)
        return []
    r.raise_for_status()
    return parse_iem_file(r.text)


def fetch_iem_day(date_str: str, hours: Iterable[int] = range(24),
                  out_path: Path | None = None, delay_s: float = 0.5) -> list[WeatherEvent]:
    """Download a full day (or subset of UTC hours) from IEM, deduplicate, sort, and optionally save JSONL."""
    session = requests.Session()
    seen: set[str] = set()
    events: list[WeatherEvent] = []
    hour_list = list(hours)
    for idx, hr in enumerate(hour_list):
        hour_events = fetch_iem_hour(date_str, hr, session=session)
        added = 0
        for ev in hour_events:
            if ev.event_id not in seen:
                seen.add(ev.event_id)
                events.append(ev)
                added += 1
        log.info("IEM %s %02dZ: %d actual alerts (%d new)", date_str, hr, len(hour_events), added)
        if delay_s > 0 and idx + 1 < len(hour_list):
            time.sleep(delay_s)

    events.sort(key=lambda e: parse_iso(e.event_time))

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for ev in events:
                f.write(ev.to_json().decode("utf-8") + "\n")
        log.info("wrote %d events to %s", len(events), out_path)
    return events
