"""Operational Streamlit Dashboard for Real-Time Severe Weather Advisory (P2O4).

Run locally (from inside `weather-rag/`):
    streamlit run app/streamlit_app.py

Supports two modes:
  1. Live Kafka + Qdrant: connects to the running streaming pipeline, reads live
     Qdrant index stats, injects real canary probes into Kafka, and replays IEM
     historical storm files into Kafka on demand.
  2. Storm Replay Mode (fallback when Docker/Qdrant is stopped): loads recorded
     JSONL streams (`data/samples/*.jsonl`), retimes events relative to now, and
     mirrors the recency-weighted scoring formula so the UI remains fully usable
     offline.
"""
from __future__ import annotations

import html
import logging
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from weather_rag.config import load_locations, settings
from weather_rag.schema import WeatherEvent, parse_iso, to_iso, utcnow
from weather_rag.sources.openmeteo import THRESHOLD_SOURCES

SAMPLES_DIR = ROOT / "data" / "samples"
STORMS_DIR = ROOT / "data" / "storms"

SEVERITY_SCORE = {"Extreme": 1.0, "Severe": 0.75, "Moderate": 0.5, "Minor": 0.25, "Unknown": 0.1}

SEVERITY_COLORS_RGB = {
    "Extreme": [153, 27, 27, 220],
    "Severe": [185, 28, 28, 210],
    "Moderate": [180, 83, 9, 205],
    "Minor": [29, 78, 216, 185],
    "Road": [15, 118, 110, 210],
    "Nowcast": [71, 85, 105, 170],
    "Unknown": [100, 116, 139, 160],
}

SEVERITY_BADGE_CSS = {
    "Extreme": ("#7F1D1D", "#FEE2E2"),
    "Severe": ("#991B1B", "#FEF2F2"),
    "Moderate": ("#92400E", "#FEF3C7"),
    "Minor": ("#1E40AF", "#DBEAFE"),
    "Road": ("#115E59", "#CCFBF1"),
    "Nowcast": ("#334155", "#F1F5F9"),
    "Unknown": ("#475569", "#F1F5F9"),
}

# Verified active-alert hotspots from the recorded samples + watched cities
DEMO_SCENARIOS = [
    {"label": "Central Florida — Flood Warning + FDOT Road Closures", "lat": 28.5383, "lon": -81.3792, "place": "Central Florida (Orlando / Volusia, FL)"},
    {"label": "Johnson County, IN — Active Flood Warning", "lat": 39.4800, "lon": -86.0600, "place": "Johnson County, IN"},
    {"label": "Madison County, AL — Active Flood Warning", "lat": 34.6480, "lon": -86.4620, "place": "Madison County, AL"},
    {"label": "Sarasota / Tampa Bay, FL — FDOT Road Closures", "lat": 27.3364, "lon": -82.5307, "place": "Sarasota, FL"},
    {"label": "Houston, TX (Watched City)", "lat": 29.7604, "lon": -95.3698, "place": "Houston, TX"},
    {"label": "Miami, FL (Watched City)", "lat": 25.7617, "lon": -80.1918, "place": "Miami, FL"},
]

PRESET_QUERIES = [
    (
        "Flash flood + road closures",
        "What is the likelihood of a flash flood in my neighborhood in the next 30 minutes, and what road closures are reported?",
    ),
    (
        "Active warnings & actions",
        "What severe weather or flood warnings are currently active here, and what precautionary actions should I take?",
    ),
    (
        "Rain & wind nowcast",
        "What precipitation totals and wind gusts are forecast in the next 2 hours?",
    ),
]


@dataclass
class DemoHit:
    text: str
    title: str
    source: str
    event_id: str
    event_time: str
    valid_until: str | None
    age_s: float
    cosine: float
    recency: float
    severity: float
    score: float
    payload: dict


@dataclass
class DemoAnswer:
    text: str
    backend: str
    model: str | None
    generate_ms: float


# --- Styling (clean operational UI, restrained palette) -----------------------

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .status-live { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .status-replay { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
    .risk-banner {
        padding: 14px 18px;
        border-radius: 6px;
        border-left: 4px solid;
        margin-bottom: 1rem;
    }
    .risk-high { background: #FEF2F2; border-color: #B91C1C; color: #7F1D1D; }
    .risk-moderate { background: #FFFBEB; border-color: #B45309; color: #78350F; }
    .risk-low { background: #F8FAFC; border-color: #334155; color: #1E293B; }
    .risk-title { font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; }
    .risk-body { font-size: 0.95rem; margin-top: 6px; line-height: 1.55; color: #0F172A; white-space: pre-line; }
    .badge {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 3px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .ev-meta { font-size: 0.8rem; color: #475569; margin-bottom: 6px; }
    div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 10px 14px;
    }
</style>
"""


# --- Helpers ------------------------------------------------------------------

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", (text or "").lower()))


def _badge_html(label: str, key: str) -> str:
    fg, bg = SEVERITY_BADGE_CSS.get(key, ("#334155", "#F1F5F9"))
    return f'<span class="badge" style="color:{fg};background:{bg};">{html.escape(label)}</span>'


def _format_age(age_s: float) -> str:
    if age_s < 90:
        return f"{age_s:.0f}s ago"
    if age_s < 5400:
        return f"{age_s / 60:.1f} min ago"
    return f"{age_s / 3600:.1f} h ago"


def check_live_qdrant() -> dict | None:
    try:
        from qdrant_client import models
        from weather_rag.vector_store import VectorStore

        store = VectorStore()
        if not store.c.collection_exists(store.name):
            return None
        total = store.count()
        counts = {}
        for src in ("nws_alert", "openmeteo_nowcast", "road_event"):
            counts[src] = store.c.count(
                store.name,
                exact=True,
                count_filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=src))]
                ),
            ).count
        newest_pts = store.c.scroll(
            store.name,
            limit=1,
            with_payload=["event_time", "title", "source"],
            order_by=models.OrderBy(key="event_time_ts", direction=models.Direction.DESC),
        )[0]
        newest = newest_pts[0].payload if newest_pts else None
        return {"points": total, "counts": counts, "newest": newest, "collection": store.name}
    except Exception as exc:  # noqa: BLE001
        log.debug("Qdrant unavailable: %s", exc)
        return None


def fetch_active_qdrant_map_points(now: datetime | None = None) -> list[dict]:
    """Scroll every currently active event (chunk 0) from Qdrant for the live map.

    Uses `retriever.build_filter` so expired, superseded, and Past/ended alerts are
    excluded while older still-active warnings (beyond the newest 500 chunks) are
    always included.
    """
    try:
        from qdrant_client import models
        from weather_rag.retriever import build_filter
        from weather_rag.vector_store import VectorStore

        store = VectorStore()
        flt = build_filter(now or utcnow(), window_min=60.0, zones=None, lat=None, lon=None, radius_km=0.0)
        flt.must.append(models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0)))
        fields = [
            "event_id", "source", "title", "severity", "area_desc",
            "event_time", "location", "vehicle_impact", "message_type",
        ]
        out: list[dict] = []
        offset = None
        while True:
            pts, offset = store.c.scroll(
                store.name,
                scroll_filter=flt,
                limit=500,
                offset=offset,
                with_payload=fields,
            )
            out.extend(p.payload for p in pts if p.payload)
            if offset is None:
                break
        return out
    except Exception as exc:  # noqa: BLE001
        log.debug("Failed to scroll active Qdrant map points: %s", exc)
        return []


def fetch_recent_qdrant_points(limit: int = 120) -> list[dict]:
    try:
        from qdrant_client import models
        from weather_rag.vector_store import VectorStore

        store = VectorStore()
        pts = store.c.scroll(
            store.name,
            limit=limit,
            with_payload=True,
            order_by=models.OrderBy(key="event_time_ts", direction=models.Direction.DESC),
        )[0]
        return [p.payload for p in pts if p.payload]
    except Exception as exc:  # noqa: BLE001
        log.debug("Failed to scroll Qdrant points: %s", exc)
        return []


@st.cache_data(show_spinner=False)
def load_jsonl_files(file_paths: tuple[str, ...]) -> list[WeatherEvent]:
    events: list[WeatherEvent] = []
    seen: set[str] = set()
    for p_str in file_paths:
        p = Path(p_str)
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    ev = WeatherEvent.from_json(line)
                    if ev.event_id not in seen:
                        seen.add(ev.event_id)
                        events.append(ev)
                except (ValueError, TypeError, KeyError) as exc:
                    log.debug("Skipping malformed JSONL line in %s: %s", p.name, exc)
                    continue
    events.sort(key=lambda e: parse_iso(e.event_time), reverse=True)
    return events


def retime_to_now(events: list[WeatherEvent], now: datetime) -> list[WeatherEvent]:
    """Shift recorded stream timestamps per source so the latest events are ~1 min old."""
    if not events:
        return []
    newest_by_src: dict[str, datetime] = {}
    for e in events:
        t = parse_iso(e.event_time)
        if e.source not in newest_by_src or t > newest_by_src[e.source]:
            newest_by_src[e.source] = t

    out: list[WeatherEvent] = []
    for e in events:
        delta = (now - timedelta(minutes=1)) - newest_by_src[e.source]

        def sh(s: str | None, shift: timedelta = delta) -> str | None:
            return to_iso(parse_iso(s) + shift) if s else None

        out.append(
            WeatherEvent(
                event_id=e.event_id,
                source=e.source,
                event_time=sh(e.event_time) or e.event_time,
                ingest_time=sh(e.ingest_time) or e.ingest_time,
                title=e.title,
                text=e.text,
                valid_from=sh(e.valid_from),
                valid_until=sh(e.valid_until),
                zones=list(e.zones),
                lat=e.lat,
                lon=e.lon,
                attrs=dict(e.attrs),
            )
        )
    return out


def filter_active_events(events: list[WeatherEvent], now: datetime,
                         window_min: float = 60.0) -> list[WeatherEvent]:
    """Filter offline replay events to match live retriever semantics:
    drop future events, replaced (superseded) alerts, Cancel / Past ended notices,
    and expired alerts/road events.
    """
    cutoff_future = now + timedelta(seconds=60)
    cutoff_nowcast = now - timedelta(minutes=window_min)

    # First pass: collect every alert version replaced by any event visible at `now`.
    replaced_ids: set[str] = set()
    visible: list[WeatherEvent] = []
    for e in events:
        if parse_iso(e.event_time) > cutoff_future:
            continue
        visible.append(e)
        if e.source == "nws_alert":
            for ref in e.attrs.get("references") or []:
                if ref:
                    replaced_ids.add(ref)

    active: list[WeatherEvent] = []
    for e in visible:
        if e.source == "nws_alert":
            aid = e.attrs.get("alert_id")
            if aid and aid in replaced_ids:
                continue
            if e.attrs.get("urgency") == "Past" or e.attrs.get("message_type") == "Cancel":
                continue
            if "HAS EXPIRED" in (e.title or "").upper():
                continue
            if e.valid_until and parse_iso(e.valid_until) < now:
                continue
        elif e.source == "road_event":
            if e.attrs.get("vehicle_impact") == "all-lanes-open" or "(all-lanes-open)" in (e.title or "").lower():
                continue
            if e.valid_until and parse_iso(e.valid_until) < now:
                continue
        elif e.source == "openmeteo_nowcast":
            still_valid = bool(e.valid_until and parse_iso(e.valid_until) >= now)
            recent = parse_iso(e.event_time) >= cutoff_nowcast
            if not (still_valid or recent):
                continue
        active.append(e)
    return active


_US_STATE_NAMES = {
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas", "CA": "california",
    "CO": "colorado", "CT": "connecticut", "DE": "delaware", "FL": "florida", "GA": "georgia",
    "HI": "hawaii", "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa",
    "KS": "kansas", "KY": "kentucky", "LA": "louisiana", "ME": "maine", "MD": "maryland",
    "MA": "massachusetts", "MI": "michigan", "MN": "minnesota", "MS": "mississippi", "MO": "missouri",
    "MT": "montana", "NE": "nebraska", "NV": "nevada", "NH": "new hampshire", "NJ": "new jersey",
    "NM": "new mexico", "NY": "new york", "NC": "north carolina", "ND": "north dakota", "OH": "ohio",
    "OK": "oklahoma", "OR": "oregon", "PA": "pennsylvania", "RI": "rhode island", "SC": "south carolina",
    "SD": "south dakota", "TN": "tennessee", "TX": "texas", "UT": "utah", "VT": "vermont",
    "VA": "virginia", "WA": "washington", "WV": "west virginia", "WI": "wisconsin", "WY": "wyoming",
    "DC": "district of columbia",
}
_GENERIC_PLACE_WORDS = {
    "county", "watched", "city", "united", "states", "central", "north", "south", "east", "west",
    "northern", "southern", "eastern", "western", "coastal", "inland", "bay", "area", "metro",
}


def _parse_place_filter(place_name: str | None) -> tuple[str | None, list[str]]:
    """Extract (2-letter US state code, specific city/county phrases) from a display name."""
    if not place_name:
        return None, []
    state_code: str | None = None
    for code in re.findall(r"\b([A-Z]{2})\b", place_name):
        if code in _US_STATE_NAMES:
            state_code = code
    state_full = _US_STATE_NAMES.get(state_code or "", "")

    phrases: list[str] = []
    for seg in re.split(r"[,/()—\-]+", place_name):
        words = [
            w for w in re.findall(r"[a-z]+", seg.lower())
            if w not in _GENERIC_PLACE_WORDS
            and w != (state_code or "").lower()
            and w != state_full
            and w not in _US_STATE_NAMES.values()
        ]
        if words:
            phrases.append(" ".join(words))
    return state_code, list(dict.fromkeys(phrases))


def _matches_replay_location(ev: WeatherEvent, lat: float, lon: float,
                             state_code: str | None, place_phrases: list[str],
                             radius_km: float) -> bool:
    """Match an event to the queried location without cross-state false positives.

    - Geolocated events (nowcasts, road closures, polygon alerts): matched strictly by
      Haversine distance <= `radius_km`.
    - Zone-only NWS alerts (no lat/lon): require both a matching US state (via UGC zone
      prefix or state code/name) AND a specific county/city phrase match.
    """
    if ev.lat is not None and ev.lon is not None:
        return _haversine_km(lat, lon, ev.lat, ev.lon) <= radius_km

    if not place_phrases:
        return False

    area_raw = f"{ev.attrs.get('area_desc') or ''} {ev.title}"
    area_low = area_raw.lower()
    if state_code:
        in_state_zone = any(z.upper().startswith(state_code) for z in ev.zones)
        in_state_text = bool(
            re.search(rf"\b{state_code}\b", area_raw)
            or _US_STATE_NAMES[state_code] in area_low
        )
        if not (in_state_zone or in_state_text):
            return False

    return any(re.search(rf"\b{re.escape(phrase)}\b", area_low) for phrase in place_phrases)


def replay_retrieve(
    question: str,
    events: list[WeatherEvent],
    now: datetime,
    lat: float | None,
    lon: float | None,
    place_name: str | None,
    k: int,
    half_life_min: float,
    w_sem: float,
    w_rec: float,
    w_sev: float,
    radius_km: float,
) -> list[DemoHit]:
    events = filter_active_events(events, now)
    q_tokens = _tokenize(question)
    state_code, place_phrases = _parse_place_filter(place_name)
    hits: list[DemoHit] = []

    for ev in events:
        if lat is not None and lon is not None and not _matches_replay_location(
            ev, lat, lon, state_code, place_phrases, radius_km
        ):
            continue

        ev_dt = parse_iso(ev.event_time)
        age_s = max(0.0, (now - ev_dt).total_seconds())
        recency = math.pow(2.0, -(age_s / 60.0) / max(half_life_min, 1.0))

        doc_tokens = _tokenize(f"{ev.title} {ev.text}")
        overlap = len(q_tokens & doc_tokens)
        sim = overlap / math.sqrt(max(len(q_tokens), 1) * max(min(len(doc_tokens), 55), 1))
        sim = min(1.0, sim * 1.45)

        if ev.source == "openmeteo_nowcast":
            sev = 0.5 if ev.attrs.get("hazard_flags") else 0.1
        else:
            sev = SEVERITY_SCORE.get(ev.attrs.get("severity") or "Unknown", 0.1)

        score = w_sem * sim + w_rec * recency + w_sev * sev
        payload = {
            "event_id": ev.event_id,
            "source": ev.source,
            "title": ev.title,
            "text": f"[{ev.title}]\n{ev.text}",
            "event_time": ev.event_time,
            "event_time_ts": int(ev_dt.timestamp()),
            "valid_until": ev.valid_until,
            "severity": ev.attrs.get("severity"),
            "event": ev.attrs.get("event"),
            "message_type": ev.attrs.get("message_type"),
            "area_desc": ev.attrs.get("area_desc") or ev.attrs.get("location_name"),
            "hazard_flags": ev.attrs.get("hazard_flags") or [],
            "vehicle_impact": ev.attrs.get("vehicle_impact"),
            "synthetic": ev.attrs.get("synthetic"),
            "location": {"lat": ev.lat, "lon": ev.lon} if ev.lat is not None and ev.lon is not None else None,
        }
        hits.append(
            DemoHit(
                text=payload["text"],
                title=ev.title,
                source=ev.source,
                event_id=ev.event_id,
                event_time=ev.event_time,
                valid_until=ev.valid_until,
                age_s=age_s,
                cosine=sim,
                recency=recency,
                severity=sev,
                score=score,
                payload=payload,
            )
        )

    hits.sort(key=lambda h: h.score, reverse=True)
    top = hits[:k]
    if lat is None or lon is None:
        return top

    # Mirror PR 12 (retriever.py): keep alert ranking unchanged, and append the nearest
    # city's newest nowcast (1) and the 2 closest road closures when not already present.
    def _dist(h: DemoHit, base_lat: float = lat, base_lon: float = lon) -> float:
        loc = h.payload.get("location")
        if not loc:
            return float("inf")
        return _haversine_km(base_lat, base_lon, float(loc["lat"]), float(loc["lon"]))

    # Keep only the newest nowcast per location before picking the closest one.
    newest_nc_by_area: dict[str | None, DemoHit] = {}
    for h in hits:
        if h.source == "openmeteo_nowcast" and h.payload.get("location"):
            area = h.payload.get("area_desc")
            prev = newest_nc_by_area.get(area)
            if prev is None or h.payload["event_time_ts"] > prev.payload["event_time_ts"]:
                newest_nc_by_area[area] = h
    nearby_nowcasts = sorted(newest_nc_by_area.values(), key=_dist)[:1]

    road_candidates = [h for h in hits if h.source == "road_event" and h.payload.get("location") and not _is_open_road(h)]
    nearby_roads = sorted(road_candidates, key=_dist)[:2]

    newest_ids = {h.payload.get("area_desc"): h.event_id for h in nearby_nowcasts}
    top = [
        h for h in top
        if h.source != "openmeteo_nowcast" or newest_ids.get(h.payload.get("area_desc"), h.event_id) == h.event_id
    ]
    have = {h.event_id for h in top}
    return top + [h for h in nearby_nowcasts + nearby_roads if h.event_id not in have]


def _extract_precautions(hits: list) -> list[str]:
    actions: list[str] = []
    seen: set[str] = set()
    for i, h in enumerate(hits, 1):
        if "PRECAUTIONARY/PREPAREDNESS ACTIONS:" in h.text:
            part = h.text.split("PRECAUTIONARY/PREPAREDNESS ACTIONS:", 1)[1].strip()
            clean = " ".join(part.split())
            if len(clean) > 220:
                clean = clean[:220].rsplit(" ", 1)[0] + "..."
            key = clean[:60].lower()
            if clean and key not in seen:
                seen.add(key)
                actions.append(f"{clean} [{i}]")
    return actions[:2]


def _extract_nowcast_summary(text: str) -> str:
    body = " ".join(text.split("\n", 1)[-1].split())
    if "Per 15-min step:" in body:
        body = body.split("Per 15-min step:", 1)[0].strip()
    return body


def _is_test_probe(hit) -> bool:
    p = hit.payload or {}
    return (
        bool(p.get("synthetic"))
        or (hit.event_id or "").startswith("nws:test-probe-")
        or (hit.title or "").upper().startswith("TEST PROBE")
    )


def _is_open_road(hit) -> bool:
    p = hit.payload or {}
    return (
        p.get("vehicle_impact") == "all-lanes-open"
        or "(all-lanes-open)" in (hit.title or "").lower()
    )


def _structured_extractive_answer(hits: list, now: datetime, place: str | None) -> DemoAnswer:
    if not hits:
        return DemoAnswer(
            text=(
                f"**As of {now:%H:%M} UTC — {place or 'Selected Location'}**\n\n"
                "- **Overall Status:** No active weather warnings, recent forecasts, or road closures found here."
            ),
            backend="extractive",
            model=None,
            generate_ms=0.0,
        )

    newest = max(hits, key=lambda h: h.event_time)
    newest_hhmm = parse_iso(newest.event_time).strftime("%H:%M")

    # Deduplicate hits by event_id so the summary stays concise
    alerts, roads, nowcasts = [], [], []
    seen_eids: set[str] = set()
    for i, h in enumerate(hits, 1):
        if h.event_id in seen_eids:
            continue
        seen_eids.add(h.event_id)
        if h.source == "nws_alert":
            alerts.append((i, h))
        elif h.source == "road_event":
            if not _is_open_road(h):
                roads.append((i, h))
        elif h.source == "openmeteo_nowcast":
            nowcasts.append((i, h))

    risk_label, _ = assess_risk(hits)
    lines = [
        f"**As of {newest_hhmm} UTC — Live Weather & Road Summary for {place or 'Selected Area'}**",
        f"- **Risk Level:** {risk_label}",
    ]

    if alerts:
        lines.append("- **Active Weather Alerts:**")
        shown_alerts = list(alerts[:3])
        shown_ids = {h.event_id for _, h in shown_alerts}
        for pair in alerts[3:]:
            if _is_test_probe(pair[1]) and pair[1].event_id not in shown_ids:
                shown_alerts.append(pair)
        for i, h in shown_alerts:
            sev = h.payload.get("severity") or "Info"
            if _is_test_probe(h):
                lines.append(f"  - **[TEST] {h.title}** ({sev}, {_format_age(h.age_s)}) [{i}]")
            else:
                ev_name = h.payload.get("event") or h.title
                area = h.payload.get("area_desc")
                area_str = f" — {area}" if area and area.lower() not in ev_name.lower() else ""
                lines.append(f"  - **{ev_name}** ({sev}, {_format_age(h.age_s)}){area_str} [{i}]")
    else:
        lines.append("- **Active Weather Alerts:** None currently active in this search area.")

    if nowcasts:
        i, h = nowcasts[0]
        lines.append(f"- **Next 2 Hours Forecast [{i}]:** {_extract_nowcast_summary(h.text)}")

    if roads:
        lines.append("- **Road Closures & Work Zones:**")
        for i, h in roads[:2]:
            lines.append(f"  - {h.title} ({_format_age(h.age_s)}) [{i}]")
    else:
        lines.append("- **Road Closures:** None reported nearby (live keyless road feed currently covers Florida only).")

    actions = _extract_precautions(hits)
    if actions:
        lines.append("- **Recommended Safety Actions:** " + " ".join(actions))

    return DemoAnswer(text="\n".join(lines), backend="extractive", model=None, generate_ms=0.0)


def generate_advisory(question: str, hits: list, now: datetime, place: str | None, backend: str,
                      lat: float | None = None, lon: float | None = None):
    if backend == "anthropic":
        try:
            from weather_rag.generator import generate
            from weather_rag.geo import time_zone
            return generate(question, hits, now, place=place, backend="anthropic",
                            tz=time_zone(lat, lon))
        except Exception as exc:  # noqa: BLE001
            log.debug("Anthropic backend unavailable, falling back to extractive: %s", exc)
    return _structured_extractive_answer(hits, now, place)


def assess_risk(hits: list) -> tuple[str, str]:
    """Return (label, css_class) derived strictly from retrieved evidence."""
    real_sevs = {(h.payload.get("severity") or "") for h in hits if h.source == "nws_alert" and not _is_test_probe(h)}
    test_sevs = {(h.payload.get("severity") or "") for h in hits if h.source == "nws_alert" and _is_test_probe(h)}
    has_test = bool(test_sevs)
    flags = [f for h in hits for f in (h.payload.get("hazard_flags") or [])]
    has_road_closure = any(h.source == "road_event" and not _is_open_road(h) for h in hits)

    real_high = "Extreme" in real_sevs or "Severe" in real_sevs or any("flash flood" in f.lower() for f in flags)
    test_high = "Extreme" in test_sevs or "Severe" in test_sevs

    if real_high and has_test:
        return "High Hazard Risk — Active Severe Alert (includes TEST probe)", "risk-high"
    if real_high:
        return "High Hazard Risk — Active Severe Alert", "risk-high"
    if test_high:
        return "TEST — Synthetic Severe Alert Probe Active", "risk-high"
    if "Moderate" in real_sevs or flags or has_road_closure:
        suffix = " (includes TEST probe)" if has_test else ""
        return f"Moderate Advisory / Active Road Impact{suffix}", "risk-moderate"
    if has_test:
        return "TEST — Synthetic Alert Probe Active", "risk-moderate"
    return "Low Hazard Risk — No Severe Alerts Retrieved", "risk-low"


def build_map_dataframe_from_qdrant(payloads: list[dict]) -> pd.DataFrame:
    rows = []
    seen_ids: set[str] = set()
    for p in payloads:
        eid = p.get("event_id")
        if not eid or eid in seen_ids:
            continue
        loc = p.get("location")
        if not loc or loc.get("lat") is None or loc.get("lon") is None:
            continue
        seen_ids.add(eid)
        src = p.get("source") or "nws_alert"
        if src == "road_event":
            if p.get("vehicle_impact") == "all-lanes-open" or "(all-lanes-open)" in (p.get("title") or "").lower():
                continue
            cat, radius = "Road", 9000
        elif src == "openmeteo_nowcast":
            cat, radius = "Nowcast", 12000
        else:
            if p.get("message_type") == "Cancel":
                continue
            cat = p.get("severity") or "Unknown"
            radius = 22000 if cat in ("Extreme", "Severe") else 14000
        rows.append(
            {
                "lat": float(loc["lat"]),
                "lon": float(loc["lon"]),
                "title": (p.get("title") or "")[:90],
                "source": src,
                "category": cat,
                "area": p.get("area_desc") or "-",
                "time": p.get("event_time") or "-",
                "color": SEVERITY_COLORS_RGB.get(cat, SEVERITY_COLORS_RGB["Unknown"]),
                "radius": radius,
            }
        )
    return pd.DataFrame(rows)


def build_map_dataframe(events: list[WeatherEvent]) -> pd.DataFrame:
    rows = []
    for e in events:
        if e.lat is None or e.lon is None:
            continue
        if e.source == "road_event":
            cat = "Road"
            radius = 9000
        elif e.source == "openmeteo_nowcast":
            cat = "Nowcast"
            radius = 12000
        else:
            cat = e.attrs.get("severity") or "Unknown"
            radius = 22000 if cat in ("Extreme", "Severe") else 14000
        rows.append(
            {
                "lat": float(e.lat),
                "lon": float(e.lon),
                "title": e.title[:90],
                "source": e.source,
                "category": cat,
                "area": e.attrs.get("area_desc") or e.attrs.get("location_name") or "-",
                "time": e.event_time,
                "color": SEVERITY_COLORS_RGB.get(cat, SEVERITY_COLORS_RGB["Unknown"]),
                "radius": radius,
            }
        )
    return pd.DataFrame(rows)


def render_map(df: pd.DataFrame, focus_lat: float | None, focus_lon: float | None, radius_km: float) -> None:
    layers = []
    if not df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=df,
                get_position="[lon, lat]",
                get_fill_color="color",
                get_radius="radius",
                radius_min_pixels=5,
                radius_max_pixels=20,
                pickable=True,
                stroked=True,
                get_line_color=[255, 255, 255, 180],
                line_width_min_pixels=1,
            )
        )

    if focus_lat is not None and focus_lon is not None:
        focus_df = pd.DataFrame([{"lat": focus_lat, "lon": focus_lon, "title": "Query Location", "source": "user", "category": "Selected", "area": f"{radius_km:.0f} km radius", "time": "now"}])
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=focus_df,
                get_position="[lon, lat]",
                get_fill_color=[15, 23, 42, 28],
                get_line_color=[15, 23, 42, 200],
                get_radius=radius_km * 1000,
                stroked=True,
                line_width_min_pixels=2,
            )
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=focus_df,
                get_position="[lon, lat]",
                get_fill_color=[15, 23, 42, 255],
                get_radius=4000,
                radius_min_pixels=6,
                radius_max_pixels=10,
            )
        )
        view = pdk.ViewState(latitude=focus_lat, longitude=focus_lon, zoom=6.2, pitch=0)
    else:
        view = pdk.ViewState(latitude=38.5, longitude=-96.0, zoom=3.3, pitch=0)

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view,
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={
            "html": "<b>{title}</b><br/>Source: {source} ({category})<br/>Area: {area}<br/>Time: {time}",
            "style": {"backgroundColor": "#0F172A", "color": "#F8FAFC", "fontSize": "12px"},
        },
    )
    st.pydeck_chart(deck, use_container_width=True)


def render_hits_list(hits: list, key_prefix: str = "") -> None:
    if not hits:
        st.info("No matching alerts, nowcasts, or road closures within the active spatial/temporal filter.")
        return
    for i, h in enumerate(hits, 1):
        if h.source == "road_event":
            cat_key = "Road"
            src_label = "Road Closure"
        elif h.source == "openmeteo_nowcast":
            cat_key = "Nowcast"
            src_label = "15-min Nowcast"
        else:
            cat_key = h.payload.get("severity") or "Unknown"
            src_label = f"NWS · {cat_key}"

        header = f"[{i}] {h.title}  —  {_format_age(h.age_s)}  (score {h.score:.3f})"
        with st.expander(header, expanded=(i == 1 and key_prefix == "main")):
            badges = _badge_html(src_label, cat_key) + _badge_html(f"age {_format_age(h.age_s)}", "Nowcast")
            st.markdown(badges, unsafe_allow_html=True)
            st.markdown(
                f'<div class="ev-meta">Event ID: <code>{html.escape(h.event_id)}</code> · '
                f'Issued: <code>{html.escape(h.event_time)}</code> · '
                f'Valid until: <code>{html.escape(h.valid_until or "n/a")}</code></div>',
                unsafe_allow_html=True,
            )
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.caption(f"Final Score: **{h.score:.3f}**")
            sc2.caption(f"Text Match: **{h.cosine:.3f}**")
            sc3.caption(f"Freshness: **{h.recency:.3f}**")
            sc4.caption(f"Severity: **{h.severity:.2f}**")
            st.text(h.text)


def inject_live_kafka_canary(place_name: str, lat: float, lon: float) -> dict:
    """Publish a real synthetic canary alert to Kafka and time until Qdrant retrieves it."""
    import importlib.util
    import random

    from weather_rag import geo
    from weather_rag.kafka_io import EventProducer
    from weather_rag.retriever import RetrievalParams, Retriever

    spec = importlib.util.spec_from_file_location("freshness_canary", ROOT / "scripts" / "freshness_canary.py")
    assert spec is not None and spec.loader is not None
    fc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fc)
    answer_mentions_probe = fc.answer_mentions_probe
    build_canary_event = fc.build_canary_event

    zones = geo.zones_for_point(lat, lon)
    token = f"LIVE-{random.randint(1000, 9999)}"
    ev = build_canary_event(0, token, place_name, lat, lon, zones, now=utcnow())
    producer = EventProducer()
    retriever = Retriever()
    q = f"What flash flood warnings or test probes are active in {place_name}?"

    t0 = time.perf_counter()
    producer.send(settings.topic_alerts, ev)
    producer.flush()

    retrieved_s = None
    rank = None
    deadline = t0 + 20.0
    while time.perf_counter() < deadline:
        hits = retriever.retrieve(q, lat=lat, lon=lon, zones=zones, now=utcnow(), params=RetrievalParams(k=8))
        ids = [h.event_id for h in hits]
        if ev.event_id in ids:
            retrieved_s = time.perf_counter() - t0
            rank = ids.index(ev.event_id) + 1
            ans = generate_advisory(q, hits, utcnow(), place_name, backend="extractive")
            return {
                "ok": True,
                "token": token,
                "event_id": ev.event_id,
                "retrieved_s": round(retrieved_s, 3),
                "rank": rank,
                "mentioned": answer_mentions_probe(ans.text, token),
            }
        time.sleep(0.15)
    return {"ok": False, "token": token, "event_id": ev.event_id, "retrieved_s": None, "rank": None, "mentioned": False}


# --- Main App -----------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Severe Weather Streaming RAG", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "injected_events" not in st.session_state:
        st.session_state["injected_events"] = []
    if "query_text" not in st.session_state:
        st.session_state["query_text"] = PRESET_QUERIES[0][1]

    live_qdrant = check_live_qdrant()
    locations = load_locations()

    # --- Header bar ------------------------------------------------------------
    h_left, h_right = st.columns([3, 1])
    with h_left:
        st.markdown("### Real-Time Severe Weather Advisory")
        st.caption("Streaming RAG over Apache Kafka & Qdrant · M2 Data Science, IP Paris (Project 2 · Theme 4)")
    with h_right:
        if live_qdrant:
            st.markdown(
                '<div style="text-align:right;margin-top:8px;">'
                '<span class="status-pill status-live">● LIVE KAFKA + QDRANT</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align:right;margin-top:8px;">'
                '<span class="status-pill status-replay">● STORM REPLAY MODE (DOCKER OFFLINE)</span></div>',
                unsafe_allow_html=True,
            )

    # --- Sidebar ---------------------------------------------------------------
    with st.sidebar:
        st.subheader("Pipeline & Dataset")
        mode_choices = ["Live Kafka + Qdrant", "Storm Replay (Recorded Streams)"]
        default_mode_idx = 0 if live_qdrant else 1
        mode = st.radio(
            "Execution mode",
            mode_choices,
            index=default_mode_idx,
            disabled=(live_qdrant is None),
            help="Start Docker Desktop (`docker compose up -d`) and `python -m weather_rag index` to unlock Live Kafka + Qdrant mode.",
        )

        available_files = sorted(
            list(SAMPLES_DIR.glob("*.jsonl")) + (list(STORMS_DIR.glob("*.jsonl")) if STORMS_DIR.exists() else [])
        )
        file_map = {p.name: str(p) for p in available_files}
        selected_names = st.multiselect(
            "Recorded streams",
            list(file_map.keys()),
            default=list(file_map.keys()),
        )
        selected_paths = tuple(file_map[n] for n in selected_names)

        st.divider()
        st.subheader("Location")
        loc_mode = st.radio("Selection", ["Demo Hotspots", "Watched US Cities", "Custom Lat / Lon", "Nationwide (All US)"])
        lat: float | None = None
        lon: float | None = None
        place_name: str | None = None

        if loc_mode == "Demo Hotspots":
            labels = [s["label"] for s in DEMO_SCENARIOS]
            choice = st.selectbox("Active-hazard hotspot", labels, index=0)
            sc = next(s for s in DEMO_SCENARIOS if s["label"] == choice)
            lat, lon, place_name = sc["lat"], sc["lon"], sc["place"]
        elif loc_mode == "Watched US Cities":
            city_map = {f"{l.name}": l for l in locations}
            cname = st.selectbox("City", list(city_map.keys()), index=0)
            loc = city_map[cname]
            lat, lon, place_name = loc.lat, loc.lon, loc.name
        elif loc_mode == "Custom Lat / Lon":
            lat = st.number_input("Latitude", value=28.5383, format="%.4f")
            lon = st.number_input("Longitude", value=-81.3792, format="%.4f")
            place_name = f"{lat:.3f}, {lon:.3f}"
        else:
            place_name = "United States"

        radius_km = st.slider("Search radius (km)", min_value=20, max_value=250, value=100, step=10)

        st.divider()
        st.subheader("Freshness Priority")
        half_life_min = st.slider(
            "Freshness decay half-life (min)",
            min_value=5,
            max_value=120,
            value=round(settings.recency_half_life_min),
            step=5,
        )
        w_rec = st.slider(
            "Freshness weight",
            min_value=0.0,
            max_value=0.8,
            value=float(settings.w_recency),
            step=0.05,
        )
        w_sev = float(settings.w_severity)
        w_sem = round(max(0.0, 1.0 - w_rec - w_sev), 2)
        st.caption(
            f"Ranking mix (default from config.py: `100%/0%/0%`): "
            f"`{round(w_sem * 100)}%` text match + `{round(w_rec * 100)}%` freshness + `{round(w_sev * 100)}%` severity"
        )
        top_k = st.slider("Number of sources to retrieve", min_value=3, max_value=10, value=5)
        compare_label = (
            "Compare: Default (Similarity Only) vs. Recency-Boosted (30%)"
            if w_rec == 0.0
            else "Compare: With Freshness vs. Similarity Only (0%)"
        )
        compare_alt = st.checkbox(compare_label, value=True)

        st.divider()
        st.subheader("Answer Mode")
        backend = st.selectbox("Mode", ["extractive", "anthropic"], index=0)

    # Load replay events + session-injected canary events (filter expired & replaced alerts)
    now = utcnow()
    base_events = retime_to_now(load_jsonl_files(selected_paths), now)
    injected = st.session_state["injected_events"]
    all_replay_events = filter_active_events(list(injected) + base_events, now)

    # --- Top Telemetry Strip ---------------------------------------------------
    m1, m2, m3, m4 = st.columns(4)
    if mode == "Live Kafka + Qdrant" and live_qdrant:
        m1.metric("Total Documents Indexed", live_qdrant["points"])
        m2.metric("Official Weather Alerts", live_qdrant["counts"].get("nws_alert", 0))
        m3.metric("City Forecasts / Road Closures", f"{live_qdrant['counts'].get('openmeteo_nowcast', 0)} / {live_qdrant['counts'].get('road_event', 0)}")
        newest_ev = live_qdrant.get("newest")
        if newest_ev and newest_ev.get("event_time"):
            newest_age = max(0.0, (now - parse_iso(newest_ev["event_time"])).total_seconds())
            m4.metric("Latest Update Received", _format_age(newest_age))
        else:
            m4.metric("Latest Update Received", "n/a")
    else:
        n_severe = sum(1 for e in all_replay_events if (e.attrs.get("severity") in ("Extreme", "Severe")))
        n_roads = sum(1 for e in all_replay_events if e.source == "road_event")
        newest_age = min((max(0.0, (now - parse_iso(e.event_time)).total_seconds()) for e in all_replay_events), default=0.0)
        m1.metric("Loaded Events", len(all_replay_events))
        m2.metric("Severe Weather Alerts", n_severe)
        m3.metric("Road Closures", n_roads)
        m4.metric("Latest Update", _format_age(newest_age) if all_replay_events else "n/a")

    # --- Main Workspace Tabs ---------------------------------------------------
    tab_console, tab_stream, tab_sources = st.tabs([
        "Live Map & Weather Assistant",
        "Live Data Stream & Speed Test",
        "Data Sources & Safety Rules",
    ])

    # ================= TAB 1: LIVE MAP & WEATHER ASSISTANT =====================
    with tab_console:
        map_col, ctrl_col = st.columns([1.35, 1.0], gap="large")

        with map_col:
            st.markdown("#### Live Weather Alerts & Road Closures Map")
            if mode == "Live Kafka + Qdrant" and live_qdrant:
                live_pts = fetch_active_qdrant_map_points(now=now)
                map_df = build_map_dataframe_from_qdrant(live_pts)
            else:
                map_df = build_map_dataframe(all_replay_events)
            render_map(map_df, lat, lon, radius_km=float(radius_km))
            st.caption("Map colors: Red = Severe alert · Orange = Moderate alert · Blue = Minor alert · Teal = Road closure · Gray = City forecast")

        with ctrl_col:
            st.markdown("#### Ask the Weather Assistant")
            st.caption(f"Location: **{place_name}**" + (f" (`{lat:.3f}, {lon:.3f}` · radius `{radius_km} km`)" if lat is not None else ""))

            p_cols = st.columns(len(PRESET_QUERIES))
            for col, (short_lbl, full_q) in zip(p_cols, PRESET_QUERIES):
                if col.button(short_lbl, use_container_width=True):
                    st.session_state["query_text"] = full_q

            question = st.text_area("Question", key="query_text", height=85, label_visibility="collapsed")
            ask_clicked = st.button("Get Live Answer", type="primary", use_container_width=True)

        if ask_clicked or question.strip():
            query_now = utcnow()
            t0 = time.perf_counter()
            alt_w_rec = 0.3 if w_rec == 0.0 else 0.0
            alt_w_sem = round(max(0.0, 1.0 - alt_w_rec - w_sev), 2)
            if mode == "Live Kafka + Qdrant" and live_qdrant:
                from weather_rag.retriever import RetrievalParams, Retriever
                retriever = Retriever()
                prm_main = RetrievalParams(k=top_k, radius_km=float(radius_km), half_life_min=float(half_life_min), w_sem=w_sem, w_rec=w_rec, w_sev=w_sev)
                hits_main = retriever.retrieve(question, lat=lat, lon=lon, now=query_now, params=prm_main)
                ret_ms = (time.perf_counter() - t0) * 1000
                hits_alt = []
                if compare_alt:
                    prm_alt = RetrievalParams(k=top_k, radius_km=float(radius_km), half_life_min=float(half_life_min), w_sem=alt_w_sem, w_rec=alt_w_rec, w_sev=w_sev)
                    hits_alt = retriever.retrieve(question, lat=lat, lon=lon, now=query_now, params=prm_alt)
            else:
                hits_main = replay_retrieve(
                    question, all_replay_events, query_now, lat, lon, place_name,
                    k=top_k, half_life_min=float(half_life_min), w_sem=w_sem, w_rec=w_rec, w_sev=w_sev, radius_km=float(radius_km),
                )
                ret_ms = (time.perf_counter() - t0) * 1000
                hits_alt = []
                if compare_alt:
                    hits_alt = replay_retrieve(
                        question, all_replay_events, query_now, lat, lon, place_name,
                        k=top_k, half_life_min=float(half_life_min), w_sem=alt_w_sem, w_rec=alt_w_rec, w_sev=w_sev, radius_km=float(radius_km),
                    )

            ans = generate_advisory(question, hits_main, query_now, place_name, backend=backend, lat=lat, lon=lon)
            risk_label, risk_cls = assess_risk(hits_main)

            st.divider()
            st.markdown(
                f'<div class="risk-banner {risk_cls}">'
                f'<div class="risk-title">{html.escape(risk_label)} · Mode: {html.escape(ans.backend)}'
                f'{(" (" + html.escape(ans.model) + ")") if ans.model else ""}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(ans.text)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Search Time", f"{ret_ms:.1f} ms")
            k2.metric("Answer Time", f"{ans.generate_ms:.0f} ms")
            k3.metric("Sources Used", len(hits_main))
            newest_main = min((h.age_s for h in hits_main), default=None)
            k4.metric("Freshest Source Age", _format_age(newest_main) if newest_main is not None else "n/a")

            if compare_alt:
                c_left, c_right = st.columns(2, gap="medium")
                with c_left:
                    mean_main = (sum(h.age_s for h in hits_main) / len(hits_main) / 60.0) if hits_main else 0.0
                    left_title = (
                        f"Default Ranking — Similarity Only (avg age `{mean_main:.1f} min`)"
                        if w_rec == 0.0
                        else f"Recency-Weighted — {round(w_rec * 100)}% Freshness (avg age `{mean_main:.1f} min`)"
                    )
                    st.markdown(f"#### {left_title}")
                    render_hits_list(hits_main, key_prefix="main")
                with c_right:
                    mean_alt = (sum(h.age_s for h in hits_alt) / len(hits_alt) / 60.0) if hits_alt else 0.0
                    right_title = (
                        f"Recency-Boosted — 30% Freshness (avg age `{mean_alt:.1f} min`)"
                        if alt_w_rec > 0.0
                        else f"Similarity Only — Ignores Time (avg age `{mean_alt:.1f} min`)"
                    )
                    st.markdown(f"#### {right_title}")
                    render_hits_list(hits_alt, key_prefix="norec")
            else:
                st.markdown("#### Sources Used for This Answer")
                render_hits_list(hits_main, key_prefix="main")

    # ================= TAB 2: LIVE DATA STREAM & SPEED TEST ====================
    with tab_stream:
        st.markdown("#### Live Speed Test (Send a Test Alert Through Kafka)")
        st.caption(
            "Sends a synthetic test Flash Flood Warning into Kafka right now and measures how fast it travels "
            "through Kafka → Indexer → Qdrant → Assistant Answer."
        )

        col_inj, col_rep = st.columns(2, gap="large")
        with col_inj:
            probe_lat = lat if lat is not None else 28.5383
            probe_lon = lon if lon is not None else -81.3792
            probe_place = place_name or "Central Florida"

            if st.button(f"Send Test Flood Alert into Kafka ({probe_place})", type="primary", use_container_width=True):
                if mode == "Live Kafka + Qdrant" and live_qdrant:
                    with st.spinner("Producing to Kafka `weather.alerts` and polling Qdrant..."):
                        res = inject_live_kafka_canary(probe_place, probe_lat, probe_lon)
                    if res["ok"]:
                        st.success(
                            f"Canary `{res['token']}` indexed & retrieved in **{res['retrieved_s']} s** "
                            f"(rank **#{res['rank']}**, mentioned in answer: `{res['mentioned']}`)."
                        )
                    else:
                        st.error(
                            f"Canary `{res['token']}` timed out after 20 s. Verify `python -m weather_rag index` is running."
                        )
                else:
                    import random
                    token = f"PROBE-{random.randint(1000, 9999)}"
                    now_inj = utcnow()
                    ev = WeatherEvent(
                        event_id=f"nws:test-probe-{token}",
                        source="nws_alert",
                        event_time=to_iso(now_inj),
                        ingest_time=to_iso(now_inj),
                        title=f"TEST PROBE Flash Flood Warning [{token}] for {probe_place}",
                        text=(
                            f"TEST PROBE — Flash Flood Warning ({token}) — severity Severe, urgency Immediate, certainty Observed.\n\n"
                            f"Issued at {to_iso(now_inj)} for {probe_place}. Localized flash flooding and road closures reported on Main St. "
                            f"PRECAUTIONARY/PREPAREDNESS ACTIONS: Move to higher ground immediately."
                        ),
                        valid_from=to_iso(now_inj),
                        valid_until=to_iso(now_inj + timedelta(minutes=30)),
                        zones=[],
                        lat=probe_lat,
                        lon=probe_lon,
                        attrs={
                            "alert_id": f"test-probe-{token}",
                            "event": "Flash Flood Warning",
                            "severity": "Severe",
                            "area_desc": probe_place,
                            "synthetic": True,
                        },
                    )
                    st.session_state["injected_events"].insert(0, ev)
                    st.success(
                        f"Injected `{token}` into the active replay buffer at `age = 0 s`. "
                        f"Switch to **Advisory Console & Map** to see it jump to rank #1."
                    )

            if st.session_state["injected_events"] and st.button(
                "Clear injected replay probes", use_container_width=True
            ):
                st.session_state["injected_events"] = []
                st.rerun()

        with col_rep:
            if mode == "Live Kafka + Qdrant" and live_qdrant:
                storm_file = SAMPLES_DIR / "iem_20261201_sample.jsonl"
                if st.button("Replay IEM Storm Archive into Kafka (82 alerts, max speed)", use_container_width=True):
                    from weather_rag.producers import replay
                    with st.spinner("Replaying IEM CAP archive into Kafka..."):
                        stats = replay([storm_file], speed=0.0, retime=True)
                    st.success(f"Published {stats['events']} events in {stats['seconds']} s ({stats['events_per_s']} events/s).")
                if st.button("Refresh Live Qdrant Metrics", use_container_width=True):
                    st.rerun()
            else:
                st.info(
                    "**To enable live Kafka + Qdrant streaming on Windows:**\n"
                    "1. Open **Docker Desktop**\n"
                    "2. Run `docker compose up -d`\n"
                    "3. Run `python -m weather_rag init` then `python -m weather_rag index`\n"
                    "4. Refresh this page — Live mode activates automatically."
                )

        st.divider()
        st.markdown("#### Latest Events Stored in Database")
        if mode == "Live Kafka + Qdrant" and live_qdrant:
            pts = fetch_recent_qdrant_points(limit=100)
            st.caption(f"Showing latest **{len(pts)}** indexed chunks from Qdrant (sorted newest first).")
            if pts:
                stream_df = pd.DataFrame(
                    [
                        {
                            "event_time": p.get("event_time"),
                            "source": p.get("source"),
                            "severity": p.get("severity") or "-",
                            "title": (p.get("title") or "")[:90],
                            "area": (p.get("area_desc") or "-")[:45],
                        }
                        for p in pts
                    ]
                )
                st.dataframe(stream_df, use_container_width=True, hide_index=True)
        else:
            f1, f2 = st.columns([2, 2])
            all_sources = sorted({e.source for e in all_replay_events})
            src_sel = f1.multiselect("Filter source", all_sources, default=all_sources)
            kw = f2.text_input("Filter text / area", placeholder="e.g. Flood, Florida, SR-72")

            filtered = [
                e for e in all_replay_events
                if e.source in src_sel and (not kw or kw.lower() in (e.title + " " + (e.attrs.get("area_desc") or "")).lower())
            ][:100]

            stream_df = pd.DataFrame(
                [
                    {
                        "age": _format_age(max(0.0, (now - parse_iso(e.event_time)).total_seconds())),
                        "source": e.source,
                        "severity": e.attrs.get("severity") or "-",
                        "title": e.title[:95],
                        "area": (e.attrs.get("area_desc") or e.attrs.get("location_name") or "-")[:45],
                        "coords": f"{e.lat:.2f}, {e.lon:.2f}" if e.lat is not None else "zone-only",
                    }
                    for e in filtered
                ]
            )
            st.dataframe(stream_df, use_container_width=True, hide_index=True)

    # ================= TAB 3: DATA SOURCES & SAFETY RULES ======================
    with tab_sources:
        st.markdown("#### Where the Data Comes From")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Source": "NOAA / NWS Active Alerts", "Type": "Live Poller (30 s, ETag)", "Auth": "Keyless (User-Agent)", "Scope": "US nationwide CAP v1.2 alerts", "Module": "sources/nws.py"},
                    {"Source": "Open-Meteo 15-min Nowcast", "Type": "Live Poller (5 min)", "Auth": "Keyless", "Scope": "16 watched US cities (NOAA HRRR)", "Module": "sources/openmeteo.py"},
                    {"Source": "IEM CAP Archive Loader", "Type": "Historical Replay Loader", "Auth": "Keyless", "Scope": "Hourly NWS CAP archives (mtarchive)", "Module": "sources/iem_cap.py"},
                    {"Source": "Florida DOT WZDx v4", "Type": "Live Road Closures Feed", "Auth": "Keyless", "Scope": "Florida state road closures & work zones", "Module": "sources/roads.py"},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Official Weather Danger Thresholds")
        thresh_rows = [
            {
                "Parameter": k,
                "Threshold": v["value"],
                "Standard Equivalent": v.get("hourly_equivalent") or v.get("imperial_equivalent"),
                "Official Reference": v["source"],
            }
            for k, v in THRESHOLD_SOURCES.items()
        ]
        st.dataframe(pd.DataFrame(thresh_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
