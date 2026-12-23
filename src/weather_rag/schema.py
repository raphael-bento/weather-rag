"""The single event format carried on every Kafka topic.

Producers normalise each source (NWS alert, Open-Meteo nowcast, ...) into a
`WeatherEvent`; the indexer only ever sees this format. Adding a new source is
therefore just a new producer.

Timestamps (all UTC, ISO-8601) used by the latency/freshness metrics:
    event_time   when the source says the event happened (alert `sent`, nowcast slot)
    ingest_time  when our producer fetched it from the API
    (produced_at, consumed_at, indexed_at are added along the pipeline, see metrics.py)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

SOURCES = ("nws_alert", "openmeteo_nowcast", "road_event")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(s: str) -> datetime:
    """Parse ISO-8601 with 'Z' or an offset; naive strings are taken as UTC."""
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass
class WeatherEvent:
    event_id: str                    # stable id: same id => same document (idempotent indexing)
    source: str                      # one of SOURCES
    event_time: str                  # ISO UTC
    ingest_time: str                 # ISO UTC
    title: str                       # one-line summary, also used as chunk header
    text: str                        # full body to chunk and embed
    valid_from: str | None = None    # ISO UTC, start of validity (alert effective / nowcast start)
    valid_until: str | None = None   # ISO UTC, end of validity (alert expires / nowcast end)
    zones: list[str] = field(default_factory=list)   # NWS UGC codes (e.g. TXZ213, TXC201)
    lat: float | None = None
    lon: float | None = None
    attrs: dict[str, Any] = field(default_factory=dict)  # source-specific metadata (severity, ...)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")
        if not self.event_id or not self.text:
            raise ValueError("event_id and text are required")
        parse_iso(self.event_time)  # validates format

    # --- (de)serialisation for Kafka ----------------------------------------
    def to_json(self) -> bytes:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_json(cls, raw: bytes | str) -> "WeatherEvent":
        return cls(**json.loads(raw))

    @property
    def key(self) -> str:
        """Kafka partition key: all versions of the same alert / location go to one partition (ordering)."""
        return self.attrs.get("partition_key", self.event_id)
