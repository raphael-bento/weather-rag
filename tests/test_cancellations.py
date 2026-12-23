"""The live producer also publishes Cancel messages, which /alerts/active never contains."""
from datetime import datetime, timedelta, timezone

import pytest
import requests

from weather_rag import producers
from weather_rag.sources import nws

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)


def feature(name, kind="Alert", refs=()):
    return {"geometry": None, "properties": {
        "id": name, "event": "Gale Warning", "headline": name, "description": "text", "sent": NOW.isoformat(),
        "expires": (NOW + timedelta(hours=5)).isoformat(), "messageType": kind, "areaDesc": "A",
        "urgency": "Past" if kind == "Cancel" else "Expected", "references": [{"identifier": r} for r in refs]}}


class FakeNWS:
    def __init__(self, polls):
        self.polls, self.asked, self.forgot = list(polls), [], 0

    def fetch(self):
        self.now, active, self.cancels = self.polls.pop(0)
        if not self.polls:
            producers._stop = True
        return active, self.now

    def fetch_cancellations(self, since):
        self.asked.append(self.now - since)
        if isinstance(self.cancels, Exception):
            raise self.cancels
        return self.cancels

    def forget_etag(self):
        self.forgot += 1


class FakeKafka:
    def __init__(self, fail_first=False):
        self.sent, self.failed, self.fail = [], 0, fail_first

    def send(self, topic, ev):
        self.sent.append(ev.attrs["alert_id"])

    def flush(self):
        if self.fail:
            self.fail, self.failed = False, self.failed + 1
        return 0


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(producers, "_install_sigint", lambda: None)
    monkeypatch.setattr(producers, "_sleep", lambda s: None)
    seen, clock = producers.SeenAlerts, producers.CancellationClock
    monkeypatch.setattr(producers, "SeenAlerts", lambda enabled=True: seen(tmp_path / "seen.json", enabled))
    monkeypatch.setattr(producers, "CancellationClock", lambda resume=True: clock(tmp_path / "clock.txt", resume))

    def go(polls, fail_first=False):
        client, kafka = FakeNWS(polls), FakeKafka(fail_first)
        monkeypatch.setattr(producers, "_stop", False)
        monkeypatch.setattr(producers.nws, "NWSAlertsClient", lambda: client)
        monkeypatch.setattr(producers, "EventProducer", lambda: kafka)
        producers.run_alerts(record=False)
        return client, kafka.sent
    return go


m = lambda minutes: NOW + timedelta(minutes=minutes)
A, B, CANCEL = feature("a"), feature("b"), feature("c", "Cancel", ["a"])


def test_cancel_messages_are_published_once(run):
    client, sent = run([(m(0), [A, B], []), (m(1), [B], [CANCEL]), (m(2), [B], [CANCEL]), (m(3), [], [CANCEL])])
    assert sent == ["a", "b", "c"]
    assert client.asked == [timedelta(hours=24)] + [timedelta(minutes=11)] * 3


def test_restart_does_not_repeat_and_covers_the_downtime(run):
    run([(m(0), [B], [CANCEL])])
    client, sent = run([(m(300), [B], [CANCEL])])
    assert sent == [] and client.asked == [timedelta(minutes=310)]


def test_failed_cancel_poll_keeps_alerts_flowing_and_is_retried(run):
    client, sent = run([(m(0), [A], []), (m(5), [A, B], requests.ConnectionError()), (m(9), [B], [CANCEL])])
    assert sent == ["a", "b", "c"]
    assert client.asked[2] == timedelta(minutes=19)


def test_unacknowledged_messages_are_sent_again(run):
    client, sent = run([(m(0), [A], [CANCEL]), (m(1), [A], [CANCEL])], fail_first=True)
    assert sent == ["a", "c", "a", "c"]
    assert client.forgot == 1 and client.asked[1] == timedelta(hours=24)


def test_downtime_longer_than_the_api_history(tmp_path):
    clock = producers.CancellationClock(tmp_path / "c.txt")
    clock.advance(NOW - timedelta(days=30))
    assert producers.CancellationClock(tmp_path / "c.txt").since(NOW) == NOW - timedelta(days=7)


def test_all_pages_are_read():
    pages = {nws.HISTORY_URL: {"features": [1, 2], "pagination": {"next": "p2"}},
             "p2": {"features": [3], "pagination": {"next": "p3"}}, "p3": {"features": [], "pagination": {"next": "p4"}}}

    class Session:
        headers = {}
        calls = []

        def get(self, url, params=None, timeout=None):
            self.calls.append((url, params))
            r = requests.Response()
            r.status_code, r.json = 200, lambda: pages[url]
            return r
    s = Session()
    assert nws.NWSAlertsClient(s).fetch_cancellations(NOW) == [1, 2, 3]
    assert s.calls[0][1]["start"] == "2026-12-23T12:00:00Z" and s.calls[1] == ("p2", None)
