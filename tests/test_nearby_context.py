"""Forecasts and road closures near the user are not pushed out by alerts (embedded Qdrant, no network)."""
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models
from test_ended_alerts import alert, at

from weather_rag.generator import format_context
from weather_rag.retriever import RetrievalParams, Retriever
from weather_rag.schema import WeatherEvent, to_iso
from weather_rag.vector_store import VectorStore, point_id

LAT, LON = 28.54, -81.38
KM = 1 / 111.2                       # degrees of latitude
ALERT, OTHER = [1.0, 0.0], [0.6, 0.8]


def place(source, name, km, sent=0, ends=600, area=None):
    return WeatherEvent(event_id=name, source=source, event_time=to_iso(at(sent)), ingest_time=to_iso(at(sent)),
                        title=name, text="text", valid_until=to_iso(at(ends)), lat=LAT + km * KM, lon=LON,
                        attrs={"location_name": area})


def nowcast(name, km, area="Orlando", **kw):
    return place("openmeteo_nowcast", name, km, area=area, **kw)


def road(name, km, **kw):
    return place("road_event", name, km, **kw)


@pytest.fixture
def search(monkeypatch):
    store = VectorStore(QdrantClient(":memory:"), "t")
    store.ensure_collection(2)
    r = Retriever.__new__(Retriever)
    r.store, r.embedder = store, SimpleNamespace(embed_query=lambda q: ALERT)

    def run(*events, lat=LAT, lon=LON, minutes=10, k=5, **kw):
        events = [*(alert(f"alert{i}", 0) for i in range(8)), *events]
        store.upsert([models.PointStruct(id=point_id(e.event_id, i), vector=vector(e),
                                         payload=store.build_payload(e, "text", i, 2, e.ingest_time))
                      for e in events for i in range(2)])
        return r.retrieve("q", lat=lat, lon=lon, zones=["TXZ213"], now=at(minutes),
                          params=RetrievalParams(k=k, **{"radius_km": 100, **kw}))
    return run


def vector(e):
    if e.source == "nws_alert":
        return [1.0, 0.05 * int(e.title[-1])]
    return ALERT if "best match" in e.title else OTHER


def added(hits):
    return [h.title for h in hits if h.source != "nws_alert"]


def test_forecast_and_two_nearest_roads_are_added_after_the_alerts(search):
    without = search(nearby_nowcasts=0, nearby_roads=0)
    hits = search(nowcast("rain", 5), road("far", 80), road("near", 10), road("middle", 40))
    assert [h.event_id for h in hits[:5]] == [h.event_id for h in without]
    assert [h.source for h in hits[:5]] == ["nws_alert"] * 5
    assert added(hits) == ["rain", "near", "middle"]


def test_nothing_is_added_from_outside_the_radius(search):
    assert added(search(nowcast("rain", 150), road("away", 150))) == []


def test_ended_roads_old_nowcasts_and_open_roads_are_left_out(search):
    hits = search(road("ended", 5, ends=5), road("Road work-zone (all-lanes-open) on I4", 6), road("closed", 50),
                  nowcast("old", 5, sent=0, ends=15), minutes=90)
    assert added(hits) == ["closed"]


def test_newest_forecast_of_the_nearest_city(search):
    hits = search(nowcast("other city", 60, area="Tampa", sent=9), nowcast("older", 5, sent=0), nowcast("newer", 5, sent=8))
    assert added(hits) == ["newer"]


def test_an_older_forecast_in_the_ranked_hits_is_replaced(search):
    hits = search(nowcast("older, best match", 5, sent=0), nowcast("newer", 5, sent=8), k=1, nowcast_weights=(1, 1, 0))
    assert added(hits) == ["newer"]


def test_an_event_already_found_is_not_added_twice(search):
    hits = search(nowcast("older", 5, sent=0), nowcast("newer", 5, sent=8), road("near", 10), k=30)
    chunks = [(h.event_id, h.payload["chunk_index"]) for h in hits]
    assert {*added(hits)} == {"near", "newer"}
    assert len(chunks) == len(set(chunks))


def test_without_coordinates_nothing_is_added(search):
    assert added(search(nowcast("rain", 5), road("near", 10), lat=None, lon=None)) == []


def test_a_road_is_not_called_a_nowcast_in_the_prompt(search):
    text = format_context(search(road("near", 10), nowcast("rain", 5)), at(10))
    assert "(Road report; " in text and "(Nowcast; " in text


def warning(name, km, **kw):
    e = alert(name, 0, **kw)
    e.lat, e.lon = LAT + km * KM, LON
    return e


def warnings_added(hits, k=5):
    return [h.title for h in hits[k:]]


def test_the_two_nearest_alerts_are_added_after_the_ranked_ones(search):
    without = search(nearby_alerts=0)
    hits = search(warning("far9", 80), warning("town9", 1), warning("next9", 20))
    assert [h.event_id for h in hits[:5]] == [h.event_id for h in without]
    assert warnings_added(hits) == ["town9", "next9"]


def test_added_alerts_come_before_the_forecast_and_the_roads(search):
    hits = search(warning("town9", 1), nowcast("rain", 5), road("near", 10))
    assert warnings_added(hits) == ["town9", "rain", "near"]


def test_ended_replaced_and_distant_alerts_are_not_added(search):
    hits = search(warning("ended9", 1, ends=5), warning("past9", 2, urgency="Past"), warning("away9", 150),
                  warning("valid9", 30))
    assert warnings_added(hits) == ["valid9"]


def test_a_near_alert_already_ranked_is_not_added_twice(search):
    hits = search(warning("best0", 1), warning("next9", 20))
    assert [h.title for h in hits].count("best0") <= 2 and "best0" in [h.title for h in hits[:5]]
    assert warnings_added(hits) == ["next9"]


def test_an_added_alert_has_its_full_text(search):
    town = next(h for h in search(warning("town9", 1)) if h.title == "town9")
    assert town.full_text == "text\n\ntext"


def test_the_nearest_alert_is_found_among_many(search):
    crowd = [warning(f"crowd{i}-0", 50 + i / 10) for i in range(150)]
    assert warnings_added(search(*crowd, warning("town9", 1)))[0] == "town9"


def test_without_coordinates_no_alert_is_added(search):
    assert len(search(warning("town9", 1), lat=None, lon=None)) == 5
