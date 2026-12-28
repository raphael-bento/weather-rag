"""Unit tests verifying offline demo filtering drops expired and replaced alerts."""
from __future__ import annotations

import importlib.util
import sys
from datetime import timedelta
from pathlib import Path

from weather_rag.schema import WeatherEvent, to_iso, utcnow

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
_spec = importlib.util.spec_from_file_location("streamlit_app", APP_PATH)
assert _spec is not None and _spec.loader is not None
_app = importlib.util.module_from_spec(_spec)
sys.modules["streamlit_app"] = _app
_spec.loader.exec_module(_app)

DemoHit = _app.DemoHit
_structured_extractive_answer = _app._structured_extractive_answer
assess_risk = _app.assess_risk
build_map_dataframe_from_qdrant = _app.build_map_dataframe_from_qdrant
check_live_qdrant = _app.check_live_qdrant
fetch_active_qdrant_map_points = _app.fetch_active_qdrant_map_points
fetch_recent_qdrant_points = _app.fetch_recent_qdrant_points
filter_active_events = _app.filter_active_events
replay_retrieve = _app.replay_retrieve


def _alert(alert_id: str, event_dt, valid_until_dt, msg_type: str = "Alert",
           urgency: str = "Immediate", references: list[str] | None = None,
           title: str | None = None) -> WeatherEvent:
    return WeatherEvent(
        event_id=f"nws:{alert_id}",
        source="nws_alert",
        event_time=to_iso(event_dt),
        ingest_time=to_iso(event_dt),
        title=title or f"Alert {alert_id}",
        text=f"Body for {alert_id}",
        valid_from=to_iso(event_dt),
        valid_until=to_iso(valid_until_dt),
        zones=["TXZ213"],
        attrs={
            "alert_id": alert_id,
            "event": "Flood Warning",
            "severity": "Severe",
            "urgency": urgency,
            "message_type": msg_type,
            "references": references or [],
        },
    )


def test_filter_active_events_drops_expired_replaced_and_ended():
    now = utcnow()
    active_keep = _alert("active-1", now - timedelta(minutes=10), now + timedelta(minutes=50))
    expired = _alert("expired-1", now - timedelta(hours=3), now - timedelta(minutes=5))
    replaced = _alert("old-1", now - timedelta(minutes=40), now + timedelta(minutes=20))
    updater = _alert(
        "new-2", now - timedelta(minutes=5), now + timedelta(minutes=55),
        msg_type="Update", references=["old-1"],
    )
    cancelled = _alert(
        "cancel-3", now - timedelta(minutes=2), now + timedelta(minutes=30),
        msg_type="Cancel", references=["active-cancel-target"],
    )
    cancel_target = _alert("active-cancel-target", now - timedelta(minutes=20), now + timedelta(minutes=40))
    past_ended = _alert(
        "past-4", now - timedelta(minutes=3), now + timedelta(minutes=30),
        msg_type="Update", urgency="Past", title="Flood Warning HAS EXPIRED",
    )

    out = filter_active_events(
        [active_keep, expired, replaced, updater, cancelled, cancel_target, past_ended],
        now=now,
    )
    kept_ids = {e.attrs["alert_id"] for e in out}
    assert kept_ids == {"active-1", "new-2"}


def test_test_probe_shown_in_banner_and_answer_with_code():
    now = utcnow()
    token = "LIVE-9403"
    probe_hit = DemoHit(
        text="TEST PROBE body",
        title=f"TEST PROBE Flash Flood Warning [{token}] for Orlando, FL",
        source="nws_alert",
        event_id=f"nws:test-probe-{token}-0",
        event_time=to_iso(now),
        valid_until=to_iso(now + timedelta(minutes=30)),
        age_s=1.0,
        cosine=0.9,
        recency=1.0,
        severity=0.75,
        score=0.9,
        payload={"event": "Flash Flood Warning", "severity": "Severe", "area_desc": "Orlando, FL", "synthetic": True},
    )
    banner, cls = assess_risk([probe_hit])
    assert "TEST" in banner and cls == "risk-high"

    ans = _structured_extractive_answer([probe_hit], now=now, place="Orlando, FL")
    assert "TEST" in ans.text
    assert token in ans.text


def test_all_lanes_open_roads_excluded_from_closures():
    now = utcnow()
    open_road_ev = WeatherEvent(
        event_id="road:fdot_wzdx:open-1",
        source="road_event",
        event_time=to_iso(now),
        ingest_time=to_iso(now),
        title="Road work-zone (all-lanes-open) on I4 (eastbound)",
        text="All lanes open on I4.",
        valid_from=to_iso(now - timedelta(hours=1)),
        valid_until=to_iso(now + timedelta(hours=5)),
        attrs={"vehicle_impact": "all-lanes-open", "severity": "Minor"},
    )
    closed_road_ev = WeatherEvent(
        event_id="road:fdot_wzdx:closed-1",
        source="road_event",
        event_time=to_iso(now),
        ingest_time=to_iso(now),
        title="Road work-zone (some-lanes-closed) on SR-60 (eastbound)",
        text="Some lanes closed on SR-60.",
        valid_from=to_iso(now - timedelta(hours=1)),
        valid_until=to_iso(now + timedelta(hours=5)),
        attrs={"vehicle_impact": "some-lanes-closed", "severity": "Moderate"},
    )
    active = filter_active_events([open_road_ev, closed_road_ev], now=now)
    assert [e.event_id for e in active] == ["road:fdot_wzdx:closed-1"]

    open_hit = DemoHit(
        text="All lanes open on I4.",
        title=open_road_ev.title,
        source="road_event",
        event_id=open_road_ev.event_id,
        event_time=open_road_ev.event_time,
        valid_until=open_road_ev.valid_until,
        age_s=60.0,
        cosine=0.8,
        recency=0.9,
        severity=0.25,
        score=0.8,
        payload={"vehicle_impact": "all-lanes-open", "severity": "Minor"},
    )
    ans = _structured_extractive_answer([open_hit], now=now, place="Orlando, FL")
    assert "all-lanes-open" not in ans.text
    assert "None reported nearby" in ans.text


def test_qdrant_offline_returns_none_without_crashing():
    # With Docker/Qdrant stopped (or unreachable), helpers must cleanly fall back.
    res = check_live_qdrant()
    assert res is None or isinstance(res, dict)
    pts = fetch_recent_qdrant_points(limit=5)
    assert isinstance(pts, list)
    map_pts = fetch_active_qdrant_map_points()
    assert isinstance(map_pts, list)


def test_build_map_dataframe_from_qdrant_keeps_active_and_skips_cancel_and_open_roads():
    df = build_map_dataframe_from_qdrant([
        {"event_id": "nws:ff1", "source": "nws_alert", "title": "Flood Warning", "severity": "Severe",
         "message_type": "Alert", "location": {"lat": 28.98, "lon": -81.40}},
        {"event_id": "nws:c1", "source": "nws_alert", "title": "Cancelled", "severity": "Severe",
         "message_type": "Cancel", "location": {"lat": 28.90, "lon": -81.30}},
        {"event_id": "road:open", "source": "road_event", "title": "Road (all-lanes-open)",
         "vehicle_impact": "all-lanes-open", "location": {"lat": 28.54, "lon": -81.38}},
        {"event_id": "road:closed", "source": "road_event", "title": "Road (some-lanes-closed)",
         "vehicle_impact": "some-lanes-closed", "location": {"lat": 28.55, "lon": -81.39}},
    ])
    assert set(df["title"]) == {"Flood Warning", "Road (some-lanes-closed)"}


def test_replay_retrieve_appends_nearest_nowcast_and_two_closest_roads():
    now = utcnow()
    # 3 high-scoring flash flood alerts fill k=2, pushing out nowcast and roads from top-k
    alerts = [
        WeatherEvent(
            event_id=f"nws:ff-{i}",
            source="nws_alert",
            event_time=to_iso(now - timedelta(minutes=5 + i)),
            ingest_time=to_iso(now - timedelta(minutes=5 + i)),
            title=f"Flash Flood Warning {i} for Orlando, FL",
            text="Flash flood warning heavy rain flooding imminent in Orlando.",
            valid_from=to_iso(now - timedelta(minutes=10)),
            valid_until=to_iso(now + timedelta(hours=2)),
            lat=28.54,
            lon=-81.38,
            attrs={"alert_id": f"ff-{i}", "event": "Flash Flood Warning", "severity": "Severe", "area_desc": "Orlando, FL"},
        )
        for i in range(3)
    ]
    nowcast_near = WeatherEvent(
        event_id="openmeteo:orlando:new",
        source="openmeteo_nowcast",
        event_time=to_iso(now - timedelta(minutes=2)),
        ingest_time=to_iso(now - timedelta(minutes=2)),
        title="Nowcast Orlando, FL: dry",
        text="15-minute nowcast for Orlando. Precipitation next 30 min: 0.0 mm.",
        valid_from=to_iso(now - timedelta(minutes=2)),
        valid_until=to_iso(now + timedelta(hours=2)),
        lat=28.5383,
        lon=-81.3792,
        attrs={"location_name": "Orlando, FL", "hazard_flags": []},
    )
    roads = [
        WeatherEvent(
            event_id=f"road:fdot:r{i}",
            source="road_event",
            event_time=to_iso(now - timedelta(minutes=10)),
            ingest_time=to_iso(now - timedelta(minutes=10)),
            title=f"Road work-zone (some-lanes-closed) on SR-{i} (eastbound)",
            text=f"Lane closed on SR-{i}.",
            valid_from=to_iso(now - timedelta(hours=1)),
            valid_until=to_iso(now + timedelta(hours=5)),
            lat=28.54 + i * 0.05,
            lon=-81.38,
            attrs={"vehicle_impact": "some-lanes-closed", "severity": "Moderate", "area_desc": f"SR-{i}"},
        )
        for i in range(3)
    ]
    hits = replay_retrieve(
        "flash flood warning Orlando",
        alerts + [nowcast_near] + roads,
        now=now,
        lat=28.5383,
        lon=-81.3792,
        place_name="Orlando, FL",
        k=2,
        half_life_min=30.0,
        w_sem=1.0,
        w_rec=0.0,
        w_sev=0.0,
        radius_km=100.0,
    )
    # First 2 stay the ranked alerts; appended: 1 nearest nowcast + 2 closest roads
    assert [h.source for h in hits[:2]] == ["nws_alert", "nws_alert"]
    assert "openmeteo:orlando:new" in [h.event_id for h in hits]
    road_ids = [h.event_id for h in hits if h.source == "road_event"]
    assert road_ids == ["road:fdot:r0", "road:fdot:r1"]


def test_replay_retrieve_does_not_match_hawaii_or_miami_for_orlando():
    now = utcnow()
    hawaii_surf = WeatherEvent(
        event_id="nws:hi-surf-1",
        source="nws_alert",
        event_time=to_iso(now - timedelta(minutes=5)),
        ingest_time=to_iso(now - timedelta(minutes=5)),
        title="High Surf Warning for Central Oahu",
        text="High Surf Warning for Central Oahu, Hawaii.",
        valid_from=to_iso(now - timedelta(minutes=10)),
        valid_until=to_iso(now + timedelta(hours=3)),
        zones=["HIZ012"],
        attrs={"alert_id": "hi-surf-1", "event": "High Surf Warning", "severity": "Severe", "area_desc": "Central Oahu"},
    )
    miami_nc = WeatherEvent(
        event_id="openmeteo:miami:1",
        source="openmeteo_nowcast",
        event_time=to_iso(now - timedelta(minutes=2)),
        ingest_time=to_iso(now - timedelta(minutes=2)),
        title="Nowcast Miami, FL: clear sky",
        text="15-minute nowcast for Miami, FL.",
        valid_from=to_iso(now - timedelta(minutes=2)),
        valid_until=to_iso(now + timedelta(hours=2)),
        lat=25.7617,
        lon=-80.1918,
        attrs={"location_name": "Miami, FL", "hazard_flags": []},
    )
    orlando_nc = WeatherEvent(
        event_id="openmeteo:orlando:1",
        source="openmeteo_nowcast",
        event_time=to_iso(now - timedelta(minutes=2)),
        ingest_time=to_iso(now - timedelta(minutes=2)),
        title="Nowcast Orlando, FL: heavy rain",
        text="15-minute nowcast for Orlando, FL.",
        valid_from=to_iso(now - timedelta(minutes=2)),
        valid_until=to_iso(now + timedelta(hours=2)),
        lat=28.5383,
        lon=-81.3792,
        attrs={"location_name": "Orlando, FL", "hazard_flags": ["heavy rain rates forecast"]},
    )
    volusia_zone_alert = WeatherEvent(
        event_id="nws:fl-volusia-1",
        source="nws_alert",
        event_time=to_iso(now - timedelta(minutes=5)),
        ingest_time=to_iso(now - timedelta(minutes=5)),
        title="Flood Watch for Volusia County",
        text="Flood Watch for Volusia County, FL.",
        valid_from=to_iso(now - timedelta(minutes=10)),
        valid_until=to_iso(now + timedelta(hours=3)),
        zones=["FLZ141"],
        attrs={"alert_id": "fl-volusia-1", "event": "Flood Watch", "severity": "Severe", "area_desc": "Coastal Volusia"},
    )

    hits = replay_retrieve(
        "What is the likelihood of a flash flood in the next 30 minutes?",
        [hawaii_surf, miami_nc, orlando_nc, volusia_zone_alert],
        now=now,
        lat=28.5383,
        lon=-81.3792,
        place_name="Central Florida (Orlando / Volusia, FL)",
        k=5,
        half_life_min=30.0,
        w_sem=1.0,
        w_rec=0.0,
        w_sev=0.0,
        radius_km=100.0,
    )
    ids = {h.event_id for h in hits}
    assert "nws:hi-surf-1" not in ids
    assert "openmeteo:miami:1" not in ids
    assert "openmeteo:orlando:1" in ids
    assert "nws:fl-volusia-1" in ids


def test_sample_nowcast_file_includes_orlando():
    sample = Path(__file__).resolve().parents[1] / "data" / "samples" / "openmeteo_nowcast_sample.jsonl"
    evs = [WeatherEvent.from_json(line) for line in sample.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e.attrs.get("location_id") == "orlando" for e in evs)


def test_real_severe_alert_banner_says_active_severe_alert_nearby():
    now = utcnow()
    river_flood = DemoHit(
        text="Flood Warning for river basin.",
        title="Flood Warning for Seminole, FL",
        source="nws_alert",
        event_id="nws:river-1",
        event_time=to_iso(now),
        valid_until=to_iso(now + timedelta(hours=3)),
        age_s=60.0,
        cosine=0.85,
        recency=0.95,
        severity=0.75,
        score=0.85,
        payload={"event": "Flood Warning", "severity": "Severe", "area_desc": "Seminole, FL"},
    )
    banner, cls = assess_risk([river_flood])
    assert banner == "Active Severe Alert Nearby"
    assert cls == "risk-high"
    assert "HIGH HAZARD RISK" not in banner.upper()
