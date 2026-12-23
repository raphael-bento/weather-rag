"""Streamlit defense demo UI for Real-Time Severe Weather Advisory (P2O4).

Run locally:
    streamlit run app/streamlit_app.py

Works in two modes:
  1. Live (Qdrant): connects to the running Kafka -> Qdrant pipeline and uses the
     real `Retriever` + `generate` (Claude or extractive).
  2. Offline Storm Replay: loads recorded JSONL datasets (`data/samples/*.jsonl`
     including IEM CAP storm archives and FDOT WZDx road closures) in memory,
     retimes them to "now", and applies the same recency-weighted scoring formula
     so the demo is guaranteed to work even without Docker or internet access.
"""
from __future__ import annotations

import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from weather_rag.config import load_locations, settings
from weather_rag.schema import WeatherEvent, parse_iso, to_iso, utcnow

SEVERITY = {"Extreme": 1.0, "Severe": 0.75, "Moderate": 0.5, "Minor": 0.25, "Unknown": 0.1}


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


def _extractive_fallback(hits: list, now: datetime, place: str | None) -> DemoAnswer:
    if not hits:
        text = f"As of {now:%H:%M} UTC, no active NWS alert, nowcast, or road event matches {place or 'this query'}."
    else:
        newest = max(hits, key=lambda h: h.event_time)
        newest_hhmm = parse_iso(newest.event_time).strftime("%H:%M")
        bullets = []
        for i, h in enumerate(hits[:5], 1):
            hhmm = parse_iso(h.event_time).strftime("%H:%M")
            body = " ".join(h.text.split("\n", 1)[-1].split())
            snippet = body if len(body) <= 220 else body[:220].rsplit(" ", 1)[0] + " ..."
            bullets.append(f"[{i}] {h.title} (issued {hhmm} UTC): {snippet}")
        text = f"As of {newest_hhmm} UTC, the most relevant live updates are:\n" + "\n".join(bullets)
    return DemoAnswer(text=text, backend="extractive", model=None, generate_ms=0.0)


def _generate_answer(question: str, hits: list, now: datetime, place: str | None, backend: str):
    try:
        from weather_rag.generator import generate
        return generate(question, hits, now, place=place, backend=backend)
    except ModuleNotFoundError:
        return _extractive_fallback(hits, now, place)

SAMPLES_DIR = ROOT / "data" / "samples"
STORMS_DIR = ROOT / "data" / "storms"

PRESET_QUESTIONS = [
    "What is the likelihood of a flash flood in my neighborhood in the next 30 minutes, and what road closures are reported?",
    "Are there any active severe weather or flood warnings right now, and what precautions should I take?",
    "What are the current wind gusts and heavy rain risks in the next 2 hours?",
    "What road closures or lane blockages are currently reported nearby?",
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


@st.cache_data(show_spinner=False)
def load_offline_events(file_paths: tuple[str, ...]) -> list[WeatherEvent]:
    events: list[WeatherEvent] = []
    for p_str in file_paths:
        p = Path(p_str)
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        events.append(WeatherEvent.from_json(line))
                    except Exception:
                        continue
    events.sort(key=lambda e: parse_iso(e.event_time), reverse=True)
    return events


def _retime_events(events: list[WeatherEvent], now: datetime) -> list[WeatherEvent]:
    """Shift sample timestamps so the newest event is ~1 minute old (simulating a live stream)."""
    if not events:
        return []
    newest_t = max(parse_iso(e.event_time) for e in events)
    delta = (now - timedelta(minutes=1)) - newest_t
    out: list[WeatherEvent] = []
    for e in events:
        def sh(s: str | None) -> str | None:
            return to_iso(parse_iso(s) + delta) if s else None

        out.append(WeatherEvent(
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
        ))
    return out


def offline_retrieve(question: str, events: list[WeatherEvent], now: datetime,
                     lat: float | None, lon: float | None, place_name: str | None,
                     k: int, half_life_min: float, w_sem: float, w_rec: float,
                     w_sev: float, radius_km: float = 80.0) -> list[DemoHit]:
    """Lightweight offline retriever mirroring `retriever.py` for zero-dependency demo reliability."""
    q_tokens = _tokenize(question)
    place_tokens = _tokenize(place_name or "")
    hits: list[DemoHit] = []

    for ev in events:
        if lat is not None and lon is not None:
            loc_match = False
            if ev.lat is not None and ev.lon is not None:
                loc_match = _haversine_km(lat, lon, ev.lat, ev.lon) <= radius_km
            if not loc_match and place_tokens:
                area_text = f"{ev.title} {ev.attrs.get('area_desc') or ''} {ev.attrs.get('location_name') or ''}"
                if place_tokens & _tokenize(area_text):
                    loc_match = True
            if not loc_match:
                continue

        ev_dt = parse_iso(ev.event_time)
        age_s = max(0.0, (now - ev_dt).total_seconds())
        recency = math.pow(2.0, -(age_s / 60.0) / max(half_life_min, 1.0))

        doc_tokens = _tokenize(f"{ev.title} {ev.text}")
        overlap = len(q_tokens & doc_tokens)
        sim = overlap / math.sqrt(max(len(q_tokens), 1) * max(min(len(doc_tokens), 60), 1))
        sim = min(1.0, sim * 1.4)

        if ev.source == "openmeteo_nowcast":
            sev = 0.5 if ev.attrs.get("hazard_flags") else 0.1
        else:
            sev = SEVERITY.get(ev.attrs.get("severity") or "Unknown", 0.1)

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
        }
        hits.append(DemoHit(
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
        ))

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:k]


def check_qdrant_status() -> dict | None:
    try:
        from weather_rag.vector_store import VectorStore
        s = VectorStore()
        if not s.c.collection_exists(s.name):
            return None
        return {"points": s.count(), "collection": s.name, "url": settings.qdrant_url}
    except Exception:
        return None


def main() -> None:
    st.set_page_config(page_title="Real-Time Severe Weather RAG", page_icon="⛈️", layout="wide")
    st.title("⛈️ Real-Time Severe Weather Advisory (Streaming RAG)")
    st.caption("Kafka + Qdrant + Recency-Weighted Retrieval — M2 Data Science, IP Paris (Project 2 · Theme 4)")

    qdrant_info = check_qdrant_status()
    locations = load_locations()
    loc_by_label = {f"{l.name} ({l.lat:.2f}, {l.lon:.2f})": l for l in locations}

    # --- Sidebar configuration -------------------------------------------------
    with st.sidebar:
        st.header("Pipeline Mode")
        mode_options = ["Offline Storm Replay (samples)"]
        if qdrant_info:
            mode_options.insert(0, "Live Qdrant Index")
        mode = st.radio("Data backend", mode_options)
        if qdrant_info:
            st.success(f"Qdrant online: {qdrant_info['points']} points in `{qdrant_info['collection']}`")
        else:
            st.info("Qdrant offline — using built-in Storm Replay mode (100% self-contained).")

        st.divider()
        st.header("Location")
        loc_mode = st.radio("Select location", ["Watched US City", "Custom lat/lon", "All US (no geo filter)"])
        lat: float | None = None
        lon: float | None = None
        place_name: str | None = None
        if loc_mode == "Watched US City":
            chosen = st.selectbox("City", list(loc_by_label.keys()), index=0)
            loc = loc_by_label[chosen]
            lat, lon, place_name = loc.lat, loc.lon, loc.name
        elif loc_mode == "Custom lat/lon":
            lat = st.number_input("Latitude", value=29.7604, format="%.4f")
            lon = st.number_input("Longitude", value=-95.3698, format="%.4f")
            place_name = f"{lat:.3f}, {lon:.3f}"
        else:
            place_name = "United States"

        st.divider()
        st.header("Temporal Retrieval")
        half_life_min = st.slider("Recency half-life (min)", min_value=5, max_value=120, value=30, step=5)
        w_rec = st.slider("Recency weight (w_rec)", min_value=0.0, max_value=0.8, value=0.3, step=0.05)
        w_sev = 0.1
        w_sem = round(max(0.0, 1.0 - w_rec - w_sev), 2)
        st.caption(f"Effective weights: `w_sem={w_sem:.2f}`, `w_rec={w_rec:.2f}`, `w_sev={w_sev:.2f}`")
        top_k = st.slider("Top-k evidence chunks", min_value=3, max_value=10, value=5)

        st.divider()
        st.header("Answer Generator")
        backend = st.selectbox("Backend", ["extractive", "anthropic"], index=0)

    # Discover sample/storm JSONL files for offline mode and stream viewer
    available_files = sorted(
        list(SAMPLES_DIR.glob("*.jsonl")) + (list(STORMS_DIR.glob("*.jsonl")) if STORMS_DIR.exists() else [])
    )
    selected_files = tuple(str(p) for p in available_files)

    tab_ask, tab_stream = st.tabs(["Ask Advisory Assistant", "Live / Replayed Event Stream"])

    with tab_ask:
        preset = st.selectbox("Preset questions (optional)", ["(custom)"] + PRESET_QUESTIONS)
        default_q = PRESET_QUESTIONS[0] if preset == "(custom)" else preset
        question = st.text_input("Your weather question", value=default_q)
        run_btn = st.button("Ask Advisor", type="primary")

        if run_btn and question.strip():
            now = utcnow()
            t0 = time.perf_counter()
            if mode == "Live Qdrant Index":
                from weather_rag.retriever import RetrievalParams, Retriever
                prm = RetrievalParams(k=top_k, half_life_min=float(half_life_min),
                                      w_sem=w_sem, w_rec=w_rec, w_sev=w_sev)
                hits = Retriever().retrieve(question, lat=lat, lon=lon, now=now, params=prm)
            else:
                raw_events = load_offline_events(selected_files)
                retimed = _retime_events(raw_events, now)
                hits = offline_retrieve(
                    question, retimed, now, lat=lat, lon=lon, place_name=place_name,
                    k=top_k, half_life_min=float(half_life_min),
                    w_sem=w_sem, w_rec=w_rec, w_sev=w_sev,
                )
            retrieve_ms = (time.perf_counter() - t0) * 1000

            ans = _generate_answer(question, hits, now, place=place_name, backend=backend)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Retrieve latency", f"{retrieve_ms:.1f} ms")
            c2.metric("Generate latency", f"{ans.generate_ms:.0f} ms")
            c3.metric("Retrieved hits", len(hits))
            if hits:
                newest_min = min(h.age_s for h in hits) / 60.0
                c4.metric("Newest evidence age", f"{newest_min:.1f} min")
            else:
                c4.metric("Newest evidence age", "n/a")

            st.subheader(f"Advisory Answer ({ans.backend}{f' · {ans.model}' if ans.model else ''})")
            st.markdown(ans.text)

            st.subheader("Cited Sources & Timestamps")
            if not hits:
                st.warning("No matching alerts, nowcasts, or road events found for this location/window.")
            for i, h in enumerate(hits, 1):
                sev_label = h.payload.get("severity") or "Info"
                age_min = h.age_s / 60.0
                with st.expander(
                    f"[{i}] {h.title}  |  source={h.source}  |  severity={sev_label}  |  "
                    f"age={age_min:.1f} min  |  score={h.score:.3f}",
                    expanded=(i <= 2),
                ):
                    st.caption(
                        f"Event ID: `{h.event_id}` · Issued: `{h.event_time}` · "
                        f"Valid until: `{h.valid_until or 'n/a'}` · "
                        f"Score breakdown: sim=`{h.cosine:.3f}`, recency=`{h.recency:.3f}`, severity=`{h.severity:.2f}`"
                    )
                    st.text(h.text)

    with tab_stream:
        st.subheader("Recorded / Storm Replay Event Stream")
        raw_events = load_offline_events(selected_files)
        st.caption(f"Loaded **{len(raw_events)}** events from {len(available_files)} JSONL file(s): "
                   + ", ".join(f"`{p.name}`" for p in available_files))
        src_filter = st.multiselect(
            "Filter by source",
            sorted({e.source for e in raw_events}),
            default=sorted({e.source for e in raw_events}),
        )
        filtered = [e for e in raw_events if e.source in src_filter][:50]
        rows = [
            {
                "event_time": e.event_time,
                "source": e.source,
                "severity": e.attrs.get("severity") or "-",
                "title": e.title[:95],
                "zones": ", ".join(e.zones[:3]),
                "coords": f"{e.lat:.2f}, {e.lon:.2f}" if e.lat is not None else "-",
            }
            for e in filtered
        ]
        st.dataframe(rows, use_container_width=True)


if __name__ == "__main__":
    main()
