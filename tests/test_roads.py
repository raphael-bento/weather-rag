"""Unit tests for the WZDx road-closures normaliser and Open-Meteo threshold citations."""
from __future__ import annotations

from weather_rag.schema import WeatherEvent, utcnow
from weather_rag.sources import openmeteo, roads

SAMPLE_WZDX_FEATURE = {
    "id": "1892686:em:event:District 1",
    "type": "Feature",
    "geometry": {"type": "MultiPoint", "coordinates": [[-82.490749, 27.269204]]},
    "properties": {
        "start_date": "2026-09-22T10:03:42.0284315+00:00",
        "end_date": "2027-09-22T10:03:42.0284315+00:00",
        "vehicle_impact": "all-lanes-closed",
        "core_details": {
            "data_source_id": "Florida DOT SunGuide",
            "event_type": "work-zone",
            "road_names": ["SR-72/ Clark Rd"],
            "direction": "westbound",
            "description": "Road closed in Sarasota county going Westbound on SR-72.",
            "creation_date": "2026-09-22T10:03:42.0284315+00:00",
            "update_date": "2026-12-23T18:54:42.5772074+00:00",
        },
    },
}


def test_wzdx_feature_to_event():
    ev = roads.feature_to_event(SAMPLE_WZDX_FEATURE, utcnow())
    assert ev.source == "road_event"
    assert ev.event_id == "road:fdot_wzdx:1892686:em:event:District 1"
    assert ev.attrs["severity"] == "Severe"
    assert ev.attrs["vehicle_impact"] == "all-lanes-closed"
    assert ev.lat is not None and abs(ev.lat - 27.269204) < 1e-5
    assert ev.lon is not None and abs(ev.lon - (-82.490749)) < 1e-5
    assert "SR-72" in ev.title and "Sarasota" in ev.text
    assert WeatherEvent.from_json(ev.to_json()) == ev


def test_wzdx_new_events_dedup():
    seen: set[str] = set()
    first = list(roads.new_events([SAMPLE_WZDX_FEATURE], utcnow(), seen))
    again = list(roads.new_events([SAMPLE_WZDX_FEATURE], utcnow(), seen))
    assert len(first) == 1 and again == []


def test_wzdx_new_events_skips_all_lanes_open():
    open_feat = {
        "id": "open-999",
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [-81.38, 28.54]},
        "properties": {
            "vehicle_impact": "all-lanes-open",
            "core_details": {
                "road_names": ["I4"],
                "direction": "eastbound",
                "update_date": "2026-12-23T21:00:00Z",
            },
        },
    }
    evs = list(roads.new_events([open_feat, SAMPLE_WZDX_FEATURE], utcnow(), set()))
    assert len(evs) == 1
    assert evs[0].attrs["vehicle_impact"] == "all-lanes-closed"


def test_orlando_in_locations_yaml():
    from weather_rag.config import load_locations
    ids = {loc.id for loc in load_locations()}
    assert "orlando" in ids


def test_openmeteo_threshold_sources_documented():
    for key in ("heavy_rain_mm_per_15min", "flash_flood_mm_per_30min", "damaging_gust_kmh"):
        assert key in openmeteo.THRESHOLD_SOURCES
        assert openmeteo.THRESHOLD_SOURCES[key]["source"]


def test_road_event_supported_in_producers_and_replay():
    from pathlib import Path

    from weather_rag.producers import TOPIC_BY_SOURCE, load_recordings, run_roads

    assert "road_event" in TOPIC_BY_SOURCE
    assert callable(run_roads)
    sample = Path(__file__).resolve().parents[1] / "data" / "samples" / "roads_fdot_sample.jsonl"
    events = load_recordings([sample])
    assert len(events) > 0
    assert all(ev.source in TOPIC_BY_SOURCE for ev in events)
