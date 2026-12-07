"""Qdrant vector store: collection schema, idempotent upserts, filtered search, retention.

Why Qdrant: fast concurrent writes with immediate visibility of new points (no
batch re-index), and payload indexes for the filters this project needs on every
query: zone codes (keyword), time (integer epoch seconds), superseded (bool) and
location (geo).

Every chunk is one point. The point id is uuid5(event_id#chunk_index): replaying
a message (at-least-once delivery, crash recovery, `replay`) overwrites the same
points instead of creating duplicates.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime

from qdrant_client import QdrantClient, models

from .config import settings
from .schema import WeatherEvent, parse_iso

log = logging.getLogger(__name__)

FAR_FUTURE_TS = 4_102_444_800  # 2100-01-01, for events without an expiry


def point_id(event_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{event_id}#{chunk_index}"))


def ts(iso: str | None, default: int | None = None) -> int | None:
    return int(parse_iso(iso).timestamp()) if iso else default


def make_client() -> QdrantClient:
    if settings.qdrant_url == "local":   # embedded mode, no Docker needed (tests, quick experiments)
        path = settings.data_dir / "qdrant_local"
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path))
    return QdrantClient(url=settings.qdrant_url, timeout=30)


class VectorStore:
    def __init__(self, client: QdrantClient | None = None, collection: str | None = None):
        self.c = client or make_client()
        self.name = collection or settings.qdrant_collection

    # --- schema ---------------------------------------------------------------
    def ensure_collection(self, dim: int, recreate: bool = False) -> None:
        if recreate and self.c.collection_exists(self.name):
            self.c.delete_collection(self.name)
        if self.c.collection_exists(self.name):
            return
        self.c.create_collection(
            self.name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        indexes = {
            "zones": models.PayloadSchemaType.KEYWORD,
            "source": models.PayloadSchemaType.KEYWORD,
            "alert_id": models.PayloadSchemaType.KEYWORD,
            "references": models.PayloadSchemaType.KEYWORD,
            "event_id": models.PayloadSchemaType.KEYWORD,
            "event_time_ts": models.PayloadSchemaType.INTEGER,
            "valid_until_ts": models.PayloadSchemaType.INTEGER,
            "superseded": models.PayloadSchemaType.BOOL,
            "location": models.PayloadSchemaType.GEO,
        }
        for field, schema in indexes.items():
            self.c.create_payload_index(self.name, field_name=field, field_schema=schema)
        log.info("created collection %s (dim=%d)", self.name, dim)

    # --- writes ---------------------------------------------------------------
    @staticmethod
    def build_payload(ev: WeatherEvent, chunk: str, i: int, n: int, indexed_at: str) -> dict:
        a = ev.attrs
        payload = {
            "event_id": ev.event_id,
            "chunk_index": i,
            "n_chunks": n,
            "text": chunk,
            "title": ev.title,
            "source": ev.source,
            "event_time": ev.event_time,
            "event_time_ts": ts(ev.event_time),
            "ingest_time": ev.ingest_time,
            "indexed_at": indexed_at,
            "valid_from": ev.valid_from,
            "valid_until": ev.valid_until,
            "valid_until_ts": ts(ev.valid_until, FAR_FUTURE_TS),
            "zones": ev.zones,
            "superseded": False,
            # flattened source metadata used by filters / ranking / prompts
            "alert_id": a.get("alert_id"),
            "references": a.get("references", []),
            "event": a.get("event"),
            "severity": a.get("severity"),
            "urgency": a.get("urgency"),
            "certainty": a.get("certainty"),
            "message_type": a.get("message_type"),
            "area_desc": a.get("area_desc") or a.get("location_name"),
            "hazard_flags": a.get("hazard_flags"),
        }
        if ev.lat is not None and ev.lon is not None:
            payload["location"] = {"lat": ev.lat, "lon": ev.lon}
        return payload

    def upsert(self, points: list[models.PointStruct]) -> None:
        if points:
            self.c.upsert(self.name, points=points, wait=True)

    def _mark_superseded(self, alert_ids: set[str]) -> None:
        if alert_ids:
            self.c.set_payload(self.name, payload={"superseded": True}, points=models.Filter(
                must=[models.FieldCondition(key="alert_id", match=models.MatchAny(any=sorted(alert_ids)))]))

    def apply_supersession(self, events: list[WeatherEvent]) -> int:
        """NWS Update/Cancel messages list the alert versions they replace in `references`.

        For a micro-batch of already-upserted alerts, mark as superseded
          (a) every version referenced by an alert of the batch, and
          (b) every alert of the batch that is referenced by an already indexed newer
              version (out-of-order delivery across partitions, or replays).
        At most 2-3 Qdrant calls per batch. Returns the number of alert ids marked.
        """
        alerts = [e for e in events if e.source == "nws_alert"]
        referenced = {r for e in alerts for r in e.attrs.get("references", []) if r}
        batch_ids = {e.attrs["alert_id"] for e in alerts if e.attrs.get("alert_id")}
        late = set()
        if batch_ids:
            newer, _ = self.c.scroll(self.name, limit=10_000, with_payload=["references"], scroll_filter=models.Filter(
                must=[models.FieldCondition(key="references", match=models.MatchAny(any=sorted(batch_ids)))]))
            late = batch_ids & {r for p in newer for r in (p.payload or {}).get("references", [])}
        self._mark_superseded(referenced | late)
        return len(referenced | late)

    def prune(self, now: datetime, keep_hours: float = 24) -> None:
        """Retention: drop chunks that are both expired and older than `keep_hours`."""
        cutoff = int(now.timestamp() - keep_hours * 3600)
        self.c.delete(self.name, points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="valid_until_ts", range=models.Range(lt=cutoff)),
            models.FieldCondition(key="event_time_ts", range=models.Range(lt=cutoff)),
        ])))

    # --- reads ----------------------------------------------------------------
    def search(self, vector: list[float], flt: models.Filter | None, limit: int) -> list[models.ScoredPoint]:
        return self.c.query_points(self.name, query=vector, query_filter=flt, limit=limit,
                                   with_payload=True).points

    def count(self) -> int:
        return self.c.count(self.name, exact=True).count
