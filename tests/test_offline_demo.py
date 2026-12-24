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
filter_active_events = _app.filter_active_events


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
