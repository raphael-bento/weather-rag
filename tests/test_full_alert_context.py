"""The LLM gets whole alerts and local times (embedded Qdrant, no network)."""
import json
from types import SimpleNamespace

import pytest
import requests
from qdrant_client import QdrantClient, models
from test_ended_alerts import alert, at

from weather_rag import generator, geo
from weather_rag.generator import format_context
from weather_rag.retriever import Hit, RetrievalParams, Retriever
from weather_rag.schema import parse_iso
from weather_rag.vector_store import VectorStore, point_id

NY = "America/New_York"


@pytest.fixture
def search():
    store = VectorStore(QdrantClient(":memory:"), "t")
    store.ensure_collection(2)
    r = Retriever.__new__(Retriever)
    r.store, r.embedder = store, SimpleNamespace(embed_query=lambda q: [1.0, 0.0])

    def run(chunks, k=5):
        for name, texts in chunks.items():
            e = alert(name, 0)
            store.upsert([models.PointStruct(
                id=point_id(e.event_id, i), vector=[1.0, 0.1 * (len(texts) - i)],
                payload=store.build_payload(e, f"[{name}]\n{t}", i, len(texts), e.ingest_time))
                for i, t in enumerate(texts)])
        return r.retrieve("q", zones=["TXZ213"], now=at(10), params=RetrievalParams(k=k))
    return run


def hit(text, source="nws_alert", issued="2026-12-24T18:15:00.000Z", until="2026-12-25T05:00:00.000Z", **payload):
    return Hit(text=text, title="t", source=source, event_id="e", event_time=issued, valid_until=until, age_s=60,
               cosine=1, recency=1, severity=1, score=1, payload=payload)


NOW = parse_iso("2026-12-24T18:21:00Z")


def test_the_llm_gets_every_chunk_in_order_when_the_last_one_is_found(search):
    hits = search({"a1": ["river name", "impacts", "next statement at midnight"]}, k=1)
    assert hits[0].text == "[a1]\nnext statement at midnight"
    assert hits[0].full_text == "[a1]\nriver name\n\nimpacts\n\nnext statement at midnight"
    assert hits[0].full_text in format_context(hits, at(10))


def test_alerts_are_not_mixed_and_one_chunk_alerts_are_unchanged(search):
    hits = search({"a1": ["one", "two"], "a2": ["alone"], "a3": ["three", "four"]}, k=9)
    full = {h.title: h.full_text for h in hits}
    assert sorted(v for v in full.values() if v) == ["[a1]\none\n\ntwo", "[a3]\nthree\n\nfour"]
    assert "[a2]\nalone" in format_context(hits, at(10))


def test_an_alert_found_twice_is_written_once_and_keeps_its_numbers(search):
    hits = search({"a1": ["river name", "impacts", "closing"]})
    assert len(hits) == 2
    text = format_context(hits, at(10))
    assert text.count("river name") == 1
    assert text.startswith("[1] (") and "\n\n[2] (" in text and text.endswith("Same alert as [1].")


def test_nowcast_times_are_local_also_after_midnight_utc():
    text = ("[Nowcast Orlando, FL 23:45 UTC: heavy rain]\nvalid 23:45–01:45 UTC. gusts 43 km/h. "
            "Per 15-min step: 23:45 0.5 mm; 00:00 2.4 mm; 01:30 6.2 mm")
    out = format_context([hit(text, "openmeteo_nowcast", "2026-12-24T23:45:00.000Z", "2026-12-25T01:45:00.000Z")], NOW, NY)
    assert "[Nowcast Orlando, FL 6:45 PM EST: heavy rain]" in out
    assert "valid 6:45 PM–8:45 PM EST. gusts 43 km/h" in out
    assert "6:45 PM 0.5 mm; 7:00 PM 2.4 mm; 8:30 PM 6.2 mm" in out
    assert "issued 23:45 UTC (6:45 PM EST)" in out


def test_alert_times_are_local_and_the_nws_wording_is_kept():
    text = "[Flood Warning issued December 24 at 11:45AM EST]\nuntil 2026-12-25T05:00:00.000Z. At 10:30 AM EST the stage"
    out = format_context([hit(text)], NOW, NY)
    assert "until 2026-12-25 12:00 AM EST. At 10:30 AM EST the stage" in out
    assert "issued December 24 at 11:45AM EST" in out
    assert "valid until 2026-12-25 05:00 UTC (2026-12-25 12:00 AM EST)" in out


def test_summer_time_and_another_zone():
    out = format_context([hit("until 2026-07-01T17:00:00Z", issued="2026-07-01T12:05:00Z", until=None)], NOW, "America/Chicago")
    assert "until 2026-07-01 12:00 PM CDT" in out and "issued 12:05 UTC (7:05 AM CDT)" in out


def test_without_a_time_zone_the_times_stay_in_utc():
    out = format_context([hit("until 2026-12-25T05:00:00.000Z")], NOW)
    assert "until 2026-12-25T05:00:00.000Z" in out and "issued 18:15 UTC (1 min ago)" in out


def test_the_model_receives_the_local_time(monkeypatch):
    sent = []
    monkeypatch.setattr(generator, "call_claude", lambda message, *a: sent.append(message))
    generator.generate("q", [hit("x")], NOW, "Orlando", backend="anthropic", tz=NY)
    assert "Current time: 2026-12-24 18:21:00 UTC (2026-12-24 1:21 PM EST, the user's local time)" in sent[0]
    assert "issued 18:15 UTC (1:15 PM EST)" in sent[0]


@pytest.fixture
def points(monkeypatch, tmp_path):
    monkeypatch.setattr(geo, "_cache_path", lambda: tmp_path / "points.json")
    (tmp_path / "points.json").write_text(json.dumps({"28.0000,-81.0000": {"zones": ["FLZ045"]}}))
    api = SimpleNamespace(calls=0, offline=False)

    def get(url, **kw):
        api.calls += 1
        if api.offline:
            raise requests.ConnectionError
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"properties": {
            "forecastZone": "x/FLZ045", "timeZone": NY}})
    monkeypatch.setattr(geo.requests, "get", get)
    return api


def test_an_old_cache_entry_gets_its_time_zone_once(points):
    assert geo.time_zone(28, -81) == NY and geo.time_zone(28, -81) == NY
    assert points.calls == 1


def test_offline_the_zones_of_an_old_cache_entry_still_work(points):
    points.offline = True
    assert geo.zones_for_point(28, -81) == ["FLZ045"]
    assert geo.time_zone(28, -81) is None and geo.time_zone(29, -81) is None
    assert geo.time_zone(None, None) is None
