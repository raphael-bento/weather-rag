"""Unit tests verifying offline demo filtering drops expired and replaced alerts."""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

from weather_rag.schema import WeatherEvent, to_iso, utcnow

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from streamlit_app import filter_active_events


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
