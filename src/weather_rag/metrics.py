"""Append-only JSONL metric logs, analysed later by the benchmark scripts.

data/metrics/indexing.jsonl  one line per indexed event:
    event_time -> ingest_time -> produced_at -> consumed_at -> indexed_at
    => source_delay   = ingest_time - event_time   (how late the API exposes the event)
       pipeline_lat   = indexed_at - ingest_time    (our system: Kafka + chunk + embed + upsert)
       e2e_lat        = indexed_at - event_time     ("event to indexed" in the brief)
data/metrics/queries.jsonl   one line per question:
    retrieve_ms, generate_ms, total_ms, freshness of the retrieved context
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from .config import settings

_lock = threading.Lock()


class MetricsLog:
    def __init__(self, name: str):
        settings.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.path: Path = settings.metrics_dir / f"{name}.jsonl"
        self._f = self.path.open("a", encoding="utf-8")

    def write(self, record: dict) -> None:
        with _lock:
            self._f.write(json.dumps(record, separators=(",", ":")) + "\n")
            self._f.flush()

    def close(self) -> None:
        self._f.close()
