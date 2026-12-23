"""Kafka partition keys (issue 2, experiment 4).

Kafka sends every message with the same key to the same partition, and only
guarantees order inside a partition. The key must therefore

* be **stable across the versions of one real-world entity**, so an NWS alert
  and its later Updates are read in order by the indexer (supersession relies
  on it), and
* have **high cardinality**, so the load spreads over all partitions.

The original key was the alert's event type ("Small Craft Advisory"): stable,
but with ~30 values, and 385 of the 692 sample alerts shared one value, so one
partition received more than half of the traffic (a "hot" partition).

Strategies, chosen with the PARTITION_KEY environment variable or `--partition-key`:

``entity`` (default)
    NWS alert -> the VTEC event (office.phenomenon.significance.ETN), which NWS
    keeps identical across every Alert/Update/Cancel of one hazard. Alerts
    without VTEC (statements, some non-weather products) inherit the key of
    the version they reference, or start a new chain with their own id.
    Nowcast -> the location id.
``event_type``
    Legacy behaviour, kept only to reproduce the "before" side of experiment 4.

NWS alert ids are NOT stable: each version gets a new `id`, so the plain id
would split one alert's versions across partitions.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Iterable

from .schema import WeatherEvent

STRATEGIES = ("entity", "event_type")

# P-VTEC: /k.aaa.cccc.pp.s.####.yymmddThhnnZ-yymmddThhnnZ/
#   k product class, aaa action, cccc office, pp phenomenon, s significance, #### event tracking number
_VTEC = re.compile(r"/[OTEX]\.([A-Z]{3})\.([A-Z]{4})\.([A-Z0-9]{2})\.([A-Z])\.(\d{4})\.")
# Actions that close an event. When one product both ends an event and starts
# another (e.g. a watch upgraded to a warning), the key follows the live event.
_CLOSING = {"CAN", "EXP", "UPG"}


def vtec_event_key(vtec: Iterable[str] | None) -> str | None:
    """Stable event key from the VTEC strings of an alert, or None if it has none."""
    found: list[tuple[bool, str]] = []
    for s in vtec or []:
        m = _VTEC.search(s or "")
        if m:
            action, office, phen, sig, etn = m.groups()
            found.append((action in _CLOSING, f"vtec:{office}.{phen}.{sig}.{etn}"))
    if not found:
        return None
    found.sort(key=lambda t: t[0])  # live events first; stable sort keeps NWS order otherwise
    return found[0][1]


class KeyResolver:
    """Computes the Kafka key of each event; remembers alert chains seen so far.

    The memory only matters for alerts without VTEC, whose Updates reference the
    earlier versions by id. It is bounded (oldest entries are forgotten first).
    """

    def __init__(self, strategy: str = "entity", max_chains: int = 100_000):
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown partition key strategy {strategy!r}; choose one of {STRATEGIES}")
        self.strategy = strategy
        self.max_chains = max_chains
        self._chain: OrderedDict[str, str] = OrderedDict()

    def key(self, ev: WeatherEvent) -> str:
        if ev.source != "nws_alert":
            return ev.attrs.get("partition_key") or ev.event_id  # nowcast: one key per location
        if self.strategy == "event_type":
            return ev.attrs.get("event") or "nws"

        alert_id = ev.attrs.get("alert_id") or ev.event_id
        refs = sorted(r for r in ev.attrs.get("references") or [] if r)
        key = (ev.attrs.get("vtec_key")
               or next((self._chain[r] for r in refs if r in self._chain), None)
               or (refs[0] if refs else alert_id))
        self._remember(alert_id, key)
        return key

    def _remember(self, alert_id: str, key: str) -> None:
        self._chain[alert_id] = key
        self._chain.move_to_end(alert_id)
        while len(self._chain) > self.max_chains:
            self._chain.popitem(last=False)


def murmur2(data: bytes) -> int:
    """Kafka's murmur2 hash (same as the Java client's `Utils.murmur2`), as an unsigned 32-bit int."""
    m, r = 0x5BD1E995, 24
    length = len(data)
    h = (0x9747B28C ^ length) & 0xFFFFFFFF
    for i in range(length // 4):
        k = int.from_bytes(data[4 * i:4 * i + 4], "little")
        k = (k * m) & 0xFFFFFFFF
        k ^= k >> r
        k = (k * m) & 0xFFFFFFFF
        h = ((h * m) & 0xFFFFFFFF) ^ k
    tail, rest = length & ~3, length % 4
    if rest == 3:
        h ^= data[tail + 2] << 16
    if rest >= 2:
        h ^= data[tail + 1] << 8
    if rest >= 1:
        h ^= data[tail]
        h = (h * m) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * m) & 0xFFFFFFFF
    h ^= h >> 15
    return h


def partition_for(key: str, num_partitions: int) -> int:
    """Partition chosen by the producer for `key` (librdkafka `murmur2_random`, same as Java's default)."""
    return (murmur2(key.encode("utf-8")) & 0x7FFFFFFF) % num_partitions
