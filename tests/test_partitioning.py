"""Kafka partition keys (issue 2): stable per alert chain, well spread over partitions."""
import json
from collections import Counter
from pathlib import Path

import pytest

from weather_rag.partitioning import KeyResolver, murmur2, partition_for, vtec_event_key
from weather_rag.schema import WeatherEvent, utcnow
from weather_rag.sources import nws

FIX = Path(__file__).parent / "fixtures"
SAMPLE = Path(__file__).parents[1] / "data" / "samples" / "nws_alerts_sample.jsonl"


def _alert(alert_id, refs=(), event="Small Craft Advisory", vtec=None):
    attrs = {"alert_id": alert_id, "references": list(refs), "event": event}
    if vtec:
        attrs["vtec_key"] = vtec_event_key(vtec)
    return WeatherEvent(event_id=f"nws:{alert_id}", source="nws_alert", event_time="2026-12-07T12:00:00Z",
                        ingest_time="2026-12-07T12:00:01Z", title="t", text="t", attrs=attrs)


@pytest.mark.parametrize("data, java_int", [
    # Test vectors of Kafka's Java client (Utils.murmur2), as signed ints.
    (b"21", -973932308),
    (b"foobar", -790332482),
    (b"a-little-bit-long-string", -985981536),
    (b"a-little-bit-longer-string", -1486304829),
    (b"lkjh234lh9fiuh90y23oiuhsafujhadof229phr9h19h89h8", -58897971),
    (b"abc", 479470107),
])
def test_murmur2_matches_java_client(data, java_int):
    assert murmur2(data) == java_int & 0xFFFFFFFF


def test_vtec_key_parses_fixture_and_ignores_timestamps():
    feature = json.loads((FIX / "nws_features.json").read_text(encoding="utf-8"))[0]
    ev = nws.feature_to_event(feature, utcnow())
    assert ev.attrs["vtec"] == ["/O.CON.PHFO.FW.W.0001.000000T0000Z-261209T0400Z/"]
    assert ev.attrs["vtec_key"] == "vtec:PHFO.FW.W.0001"
    # NEW and a later EXT of the same event (different times) share one key
    assert (vtec_event_key(["/O.NEW.KLWX.FF.W.0012.261215T0100Z-261215T0300Z/"])
            == vtec_event_key(["/O.EXT.KLWX.FF.W.0012.000000T0000Z-261215T0500Z/"])
            == "vtec:KLWX.FF.W.0012")


def test_vtec_key_follows_the_live_event_on_upgrade():
    upgrade = ["/O.UPG.KBOX.WS.A.0003.261216T0000Z-261217T0000Z/", "/O.NEW.KBOX.WS.W.0005.261216T0000Z-261217T0000Z/"]
    assert vtec_event_key(upgrade) == "vtec:KBOX.WS.W.0005"
    assert vtec_event_key([]) is None and vtec_event_key(None) is None and vtec_event_key(["garbage"]) is None


def test_entity_key_is_stable_across_alert_versions_without_vtec():
    r = KeyResolver("entity")
    k1 = r.key(_alert("a1"))
    k2 = r.key(_alert("a2", refs=["a1"]))
    k3 = r.key(_alert("a3", refs=["a2"]))          # references only the previous version
    assert k1 == k2 == k3 == "a1"
    assert r.key(_alert("b1")) == "b1"              # another alert starts its own chain


def test_entity_key_prefers_vtec():
    r = KeyResolver("entity")
    vtec = ["/O.CON.PHFO.FW.W.0001.000000T0000Z-261209T0400Z/"]
    assert r.key(_alert("x9", refs=["x1"], vtec=vtec)) == "vtec:PHFO.FW.W.0001"


def test_event_type_strategy_reproduces_legacy_key():
    assert KeyResolver("event_type").key(_alert("a1", event="Gale Warning")) == "Gale Warning"
    with pytest.raises(ValueError):
        KeyResolver("random")


def test_nowcast_key_is_location_for_both_strategies():
    ev = WeatherEvent(event_id="openmeteo:houston:2026-12-07T12:00:00.000Z", source="openmeteo_nowcast",
                      event_time="2026-12-07T12:00:00Z", ingest_time="2026-12-07T12:00:01Z", title="t", text="t",
                      attrs={"partition_key": "houston"})
    assert KeyResolver("entity").key(ev) == KeyResolver("event_type").key(ev) == "houston"


def _partition_counts(strategy, n=3):
    r = KeyResolver(strategy)
    events = [WeatherEvent.from_json(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line]
    return Counter(partition_for(r.key(ev), n) for ev in events), len(events)


def test_entity_key_removes_the_hot_partition_on_the_sample():
    before, total = _partition_counts("event_type")
    after, _ = _partition_counts("entity")
    assert max(before.values()) >= 385                       # all Small Craft Advisories in one partition
    assert max(after.values()) / total < 0.40                # perfect balance would be 1/3
    assert len(after) == 3
