"""Producer restart (issue 3): alert versions already published are not re-sent."""
import json

from weather_rag.producers import SeenAlerts
from weather_rag.sources import nws
from weather_rag.schema import utcnow


def test_restart_resumes_from_saved_state(tmp_path):
    path = tmp_path / "state" / "nws_seen.json"
    first = SeenAlerts(path)
    first.ids.update({"a1", "a2"})
    first.save()
    assert SeenAlerts(path).ids == {"a1", "a2"}


def test_save_forgets_alerts_no_longer_in_the_feed(tmp_path):
    s = SeenAlerts(tmp_path / "seen.json")
    s.ids.update({"a1", "a2", "a3"})
    s.save(active_ids={"a2", "a3", "a4"})
    assert json.loads((tmp_path / "seen.json").read_text()) == ["a2", "a3"]


def test_unmodified_feed_keeps_state(tmp_path):
    s = SeenAlerts(tmp_path / "seen.json")
    s.ids.update({"a1"})
    s.save(active_ids=set())          # HTTP 304 returns no features: nothing is forgotten
    assert SeenAlerts(tmp_path / "seen.json").ids == {"a1"}


def test_unreadable_or_disabled_state_starts_empty(tmp_path):
    bad = tmp_path / "seen.json"
    bad.write_text("{not json")
    assert SeenAlerts(bad).ids == set()
    bad.write_text('["a1"]')
    assert SeenAlerts(bad, enabled=False).ids == set()     # --resend-active


def test_restarted_producer_publishes_only_new_versions(tmp_path):
    fixtures = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "nws_features.json")
                          .read_text(encoding="utf-8"))
    path = tmp_path / "seen.json"
    run1 = SeenAlerts(path)
    assert len(list(nws.new_events(fixtures[:1], utcnow(), run1.ids))) == 1
    run1.save()
    run2 = SeenAlerts(path)                                  # producer restarted
    assert [e.attrs["alert_id"] for e in nws.new_events(fixtures, utcnow(), run2.ids)] == \
           [fixtures[1]["properties"]["id"]]
