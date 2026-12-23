"""Ended alerts must not be retrieved (embedded in-memory Qdrant, no network)."""
from datetime import datetime, timedelta, timezone

import pytest
from qdrant_client import QdrantClient, models

from weather_rag.retriever import build_filter
from weather_rag.schema import WeatherEvent, to_iso
from weather_rag.sources import nws
from weather_rag.vector_store import VectorStore, point_id

T0 = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
OID = "2.49.0.1.840.0."


def at(minutes):
    return T0 + timedelta(minutes=minutes)


def alert(name, sent, refs=(), expired_refs=(), urgency="Expected", ends=600, kind="Alert"):
    entries = [f"w-nws.webmaster@noaa.gov,urn:oid:{OID}{r},{to_iso(T0)}" for r in expired_refs]
    return nws.feature_to_event({"geometry": None, "properties": {
        "id": f"urn:oid:{OID}{name}", "event": "Wind Advisory", "headline": name, "description": "text",
        "sent": to_iso(at(sent)), "ends": to_iso(at(ends)), "expires": to_iso(at(ends)), "urgency": urgency,
        "severity": "Moderate", "certainty": "Likely", "messageType": kind, "areaDesc": "A",
        "geocode": {"UGC": ["TXZ213"]}, "references": [{"identifier": f"urn:oid:{OID}{r}"} for r in refs],
        "parameters": {"expiredReferences": [" ".join(entries)]} if entries else {}}}, at(sent))


def nowcast(name, sent, ends):
    return WeatherEvent(event_id=name, source="openmeteo_nowcast", event_time=to_iso(at(sent)),
                        ingest_time=to_iso(at(sent)), title=name, text="text", valid_until=to_iso(at(ends)),
                        zones=["TXZ213"], attrs={"location_name": "A"})


@pytest.fixture
def store():
    s = VectorStore(QdrantClient(":memory:"), "t")
    s.ensure_collection(2)
    return s


def index(store, *events):
    store.upsert([models.PointStruct(id=point_id(e.event_id, i), vector=[1.0, 0.0],
                                     payload=store.build_payload(e, "text", i, 2, e.ingest_time))
                  for e in events for i in range(2)])
    store.apply_supersession(list(events))


def visible(store, minutes, **kw):
    flt = build_filter(at(minutes), 60, ["TXZ213"], None, None, 40, **kw)
    return {p.payload["title"] for p in store.search([1.0, 0.0], flt, 100)}


def test_past_notice_is_hidden_but_still_replaces(store):
    index(store, alert("a", 0))
    index(store, alert("cancel", 30, refs=["a"], urgency="Past", kind="Cancel"))
    assert visible(store, 20) == {"a"}
    assert visible(store, 40) == set()


def test_expired_references_replace(store):
    index(store, alert("a", 0), alert("b", 0), alert("c", 0))
    index(store, alert("d", 30, refs=["a"], expired_refs=["b", "c"]))
    assert visible(store, 40) == {"d"}


def test_grace_period_is_for_nowcasts_only(store):
    index(store, alert("a", 0, ends=10), nowcast("n", 0, 10))
    assert visible(store, 5) == {"a", "n"}
    assert visible(store, 30) == {"n"}
    assert visible(store, 90) == set()


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1)])
def test_first_replacement_time_wins_in_any_order(store, order):
    chain = [alert("a", 0), alert("b", 30, refs=["a"]), alert("c", 60, refs=["b"], expired_refs=["a"])]
    for i in order:
        index(store, chain[i])
    assert [visible(store, m) for m in (20, 40, 70)] == [{"a"}, {"b"}, {"c"}]


def test_replayed_alert_stays_replaced(store):
    index(store, alert("a", 0))
    index(store, alert("b", 30, refs=["a"]))
    index(store, alert("a", 0))
    assert visible(store, 40) == {"b"}


def test_replacement_and_old_version_swap_at_the_same_moment(store):
    index(store, alert("a", 0), alert("b", 30, refs=["a"]))
    assert visible(store, 29.5) == {"b"}
    assert visible(store, 29.5, clock_skew_s=0) == {"a"}
    assert visible(store, 30, clock_skew_s=0) == {"b"}
