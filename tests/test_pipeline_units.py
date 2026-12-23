"""Unit tests that need no Kafka, no Qdrant server and no network.

Fixtures are real API responses captured on 2026-12-07 (the Open-Meteo one is
edited to contain a heavy-rain burst so the hazard rules are exercised).
"""
import json
from datetime import timedelta
from pathlib import Path

import pytest
from qdrant_client import models

from weather_rag.chunking import chunk_event, split_text
from weather_rag.config import Location
from weather_rag.retriever import RetrievalParams, build_filter, rerank
from weather_rag.schema import WeatherEvent, parse_iso, utcnow
from weather_rag.sources import nws, openmeteo
from weather_rag.vector_store import VectorStore, point_id

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def nws_features():
    return json.loads((FIX / "nws_features.json").read_text(encoding="utf-8"))


def test_nws_feature_to_event(nws_features):
    ev = nws.feature_to_event(nws_features[0], utcnow())
    p = nws_features[0]["properties"]
    assert ev.event_id == f"nws:{p['id']}"
    assert ev.source == "nws_alert"
    assert ev.zones == p["geocode"]["UGC"]
    assert ev.attrs["message_type"] == "Update"
    assert ev.attrs["references"] and all(ev.attrs["references"])
    assert parse_iso(ev.event_time) == parse_iso(p["sent"])
    assert ev.lat is None  # zone-only alert


def test_nws_centroid_for_polygon_alert(nws_features):
    ev = nws.feature_to_event(nws_features[1], utcnow())
    assert ev.lat is not None and -90 <= ev.lat <= 90 and -180 <= ev.lon <= 180


def test_nws_new_events_dedup(nws_features):
    seen: set[str] = set()
    first = list(nws.new_events(nws_features, utcnow(), seen))
    again = list(nws.new_events(nws_features, utcnow(), seen))
    assert len(first) == 2 and again == []


def test_schema_roundtrip(nws_features):
    ev = nws.feature_to_event(nws_features[0], utcnow())
    assert WeatherEvent.from_json(ev.to_json()) == ev


def test_schema_rejects_bad_events():
    with pytest.raises(ValueError):
        WeatherEvent(event_id="x", source="twitter", event_time="2026-01-01T00:00:00Z", ingest_time="", title="", text="t")
    with pytest.raises(ValueError):
        WeatherEvent(event_id="x", source="nws_alert", event_time="yesterday", ingest_time="", title="", text="t")


def test_openmeteo_hazard_rules():
    payload = json.loads((FIX / "openmeteo_houston.json").read_text(encoding="utf-8"))
    loc = Location("houston", "Houston, TX", 29.7604, -95.3698)
    ev = openmeteo.to_event(loc, payload, ["TXZ213"], utcnow())
    assert ev.attrs["precip_next30_mm"] == pytest.approx(12.5)
    assert "thunderstorms forecast" in ev.attrs["hazard_flags"]
    assert any("flash flooding" in f for f in ev.attrs["hazard_flags"])
    assert ev.event_id.startswith("openmeteo:houston:")
    assert parse_iso(ev.valid_until) - parse_iso(ev.valid_from) == timedelta(hours=2)


def test_chunking_respects_limit_and_keeps_header(nws_features):
    ev = nws.feature_to_event(nws_features[0], utcnow())
    chunks = chunk_event(ev, max_chars=300)
    assert len(chunks) >= 2
    assert all(c.startswith(f"[{ev.title}]") for c in chunks)
    assert all(len(c) <= 300 + len(ev.title) + 3 for c in chunks)


def test_split_text_hard_cuts_huge_sentence():
    parts = split_text("x" * 2500, max_chars=1000)
    assert [len(p) for p in parts] == [1000, 1000, 500]


def test_point_ids_are_deterministic():
    assert point_id("nws:a", 0) == point_id("nws:a", 0) != point_id("nws:a", 1)


def _scored(event_id, event_time_ts, score, source="nws_alert", severity="Moderate", area="A"):
    payload = {"text": "t", "title": event_id, "source": source, "event_id": event_id,
               "event_time": "2026-12-07T12:00:00Z", "event_time_ts": event_time_ts,
               "severity": severity, "area_desc": area, "hazard_flags": []}
    return models.ScoredPoint(id=1, version=0, score=score, payload=payload)


def test_rerank_prefers_recent_when_similarity_ties():
    now = utcnow()
    t = int(now.timestamp())
    pts = [_scored("old", t - 3 * 3600, 0.8), _scored("new", t - 60, 0.8)]
    hits = rerank(pts, now, RetrievalParams(k=2, w_sem=0.6, w_rec=0.3, w_sev=0.1))
    assert [h.event_id for h in hits] == ["new", "old"]
    assert hits[0].recency > 0.95 and hits[1].recency < 0.02


def test_default_ranking_of_alerts_ignores_age_and_severity():
    now = utcnow()
    t = int(now.timestamp())
    pts = [_scored("new", t - 60, 0.7, severity="Extreme"), _scored("old", t - 6 * 3600, 0.8, severity="Minor")]
    assert [h.event_id for h in rerank(pts, now, RetrievalParams(k=2))] == ["old", "new"]


def test_nowcasts_keep_their_recency_weight():
    now = utcnow()
    t = int(now.timestamp())
    pts = [_scored("n1", t - 3600, 0.75, source="openmeteo_nowcast", area="A"),
           _scored("n2", t - 60, 0.7, source="openmeteo_nowcast", area="B")]
    hits = rerank(pts, now, RetrievalParams(k=2))
    assert [h.event_id for h in hits] == ["n2", "n1"]
    assert hits[1].score == pytest.approx(0.6 * 0.75 + 0.3 * 0.25 + 0.1 * 0.1, abs=1e-3)


def test_rerank_keeps_only_latest_nowcast_per_location():
    now = utcnow()
    t = int(now.timestamp())
    pts = [_scored("nc1", t - 900, 0.9, source="openmeteo_nowcast", severity=None),
           _scored("nc2", t - 60, 0.7, source="openmeteo_nowcast", severity=None)]
    assert [h.event_id for h in rerank(pts, now, RetrievalParams(k=5))] == ["nc2"]


def test_rerank_caps_chunks_per_event():
    now = utcnow()
    t = int(now.timestamp())
    pts = [_scored("a", t, 0.9 - i * 0.01) for i in range(4)]
    assert len(rerank(pts, now, RetrievalParams(k=10, max_chunks_per_event=2))) == 2


def test_filter_has_location_time_and_supersession_clauses():
    f = build_filter(utcnow(), 60, ["TXZ213"], 29.7, -95.3, 40)
    assert f.must_not and len(f.must) == 3


def test_build_payload_without_coordinates(nws_features):
    ev = nws.feature_to_event(nws_features[0], utcnow())
    p = VectorStore.build_payload(ev, "chunk", 0, 1, "2026-12-07T00:00:00Z")
    assert "location" not in p and p["superseded"] is False and p["zones"] == ev.zones
