"""Replay re-timing (issue 1) and run separation with --id-suffix (issue 4). No Kafka needed."""
from datetime import timedelta

import pytest

from weather_rag.producers import prepare_for_replay
from weather_rag.schema import WeatherEvent, parse_iso, to_iso, utcnow


def _recorded(i, ingest, source_delay=timedelta(seconds=30), refs=()):
    """An alert fetched at `ingest`, issued `source_delay` earlier, valid for 2 h."""
    issued = ingest - source_delay
    return WeatherEvent(
        event_id=f"nws:a{i}", source="nws_alert", event_time=to_iso(issued), ingest_time=to_iso(ingest),
        title="t", text="t", valid_from=to_iso(issued), valid_until=to_iso(issued + timedelta(hours=2)),
        attrs={"alert_id": f"a{i}", "references": list(refs), "vtec_key": "vtec:KLWX.FF.W.0012"})


@pytest.mark.parametrize("speed", [1, 10, 100])
def test_replay_never_dates_events_in_the_future(speed):
    t0 = parse_iso("2026-12-07T12:00:00Z")
    recorded = [_recorded(i, t0 + timedelta(minutes=10 * i)) for i in range(6)]   # one alert every 10 min
    wall0 = parse_iso(to_iso(utcnow()))                                             # timestamps keep ms precision
    for ev in recorded:
        sent_at = wall0 + (parse_iso(ev.ingest_time) - t0) / speed                # when replay sends it
        out = prepare_for_replay(ev, sent_at)
        assert parse_iso(out.event_time) <= sent_at                                 # never in the future
        assert parse_iso(out.ingest_time) == sent_at
        assert sent_at - parse_iso(out.event_time) == timedelta(seconds=30)        # source delay kept
        assert parse_iso(out.valid_until) - parse_iso(out.valid_from) == timedelta(hours=2)


def test_replay_without_retime_keeps_original_times():
    t0 = parse_iso("2026-12-07T12:00:00Z")
    ev = _recorded(1, t0)
    original = ev.event_time
    out = prepare_for_replay(ev, utcnow(), retime=False)
    assert out.event_time == original


def test_id_suffix_separates_alert_chains_between_runs():
    t0 = parse_iso("2026-12-07T12:00:00Z")
    ev = prepare_for_replay(_recorded(2, t0, refs=["a1"]), utcnow(), id_suffix="-run2")
    assert ev.event_id == "nws:a2-run2"
    assert ev.attrs["alert_id"] == "a2-run2"
    assert ev.attrs["references"] == ["a1-run2"]          # supersedes run 2's a1, not run 1's
    assert ev.attrs["vtec_key"] == "vtec:KLWX.FF.W.0012-run2"


def test_no_suffix_leaves_ids_untouched():
    ev = prepare_for_replay(_recorded(2, parse_iso("2026-12-07T12:00:00Z"), refs=["a1"]), utcnow())
    assert (ev.event_id, ev.attrs["alert_id"], ev.attrs["references"]) == ("nws:a2", "a2", ["a1"])
