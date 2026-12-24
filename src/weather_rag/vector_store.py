"""Qdrant vector store: collection schema, idempotent upserts, filtered search, retention.

Why Qdrant: fast concurrent writes with immediate visibility of new points (no
batch re-index), and payload indexes for the filters this project needs on every
query: zone codes (keyword), time and replacement time (integer epoch seconds),
urgency (keyword) and location (geo).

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
            "superseded_at_ts": models.PayloadSchemaType.INTEGER,
            "urgency": models.PayloadSchemaType.KEYWORD,
            "chunk_index": models.PayloadSchemaType.INTEGER,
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

    def full_texts(self, n_chunks: dict[str, int]) -> dict[str, str]:
        """The chunks of each event joined in order, with the title line only once."""
        ids = [point_id(e, i) for e, n in n_chunks.items() for i in range(n)]
        points = self.c.retrieve(self.name, ids=ids, with_payload=["event_id", "chunk_index", "text"]) if ids else []
        out: dict[str, str] = {}
        for p in sorted((pt.payload for pt in points), key=lambda p: p["chunk_index"]):
            done = out.get(p["event_id"])
            out[p["event_id"]] = f"{done}\n\n{p['text'].split(chr(10), 1)[-1]}" if done else p["text"]
        return out

    def _replacement_times(self, alert_ids: set[str]) -> dict[str, int]:
        """For each id, the send time of the first indexed alert that replaces it."""
        times: dict[str, int] = {}
        flt = models.Filter(must=[
            models.FieldCondition(key="references", match=models.MatchAny(any=sorted(alert_ids))),
            models.FieldCondition(key="chunk_index", match=models.MatchValue(value=0))])
        offset = None
        while True:
            newer, offset = self.c.scroll(self.name, limit=1000, offset=offset, scroll_filter=flt,
                                          with_payload=["references", "event_time_ts"])
            for pt in newer:
                sent = pt.payload["event_time_ts"]
                for r in alert_ids.intersection(pt.payload["references"]):
                    times[r] = min(sent, times.get(r, sent))
            if offset is None:
                return times

    def apply_supersession(self, events: list[WeatherEvent]) -> int:
        """NWS Update/Cancel messages list the alert versions they replace in `references`.

        For a micro-batch of already-upserted alerts, mark as superseded
          (a) every version referenced by an alert of the batch, and
          (b) every alert of the batch that is referenced by an already indexed newer
              version (out-of-order delivery across partitions, or replays).
        `superseded_at_ts` keeps the time of the first replacement, so a query about a
        past moment still sees the versions that were live then.
        Returns the number of alert ids marked.
        """
        alerts = [e for e in events if e.source == "nws_alert"]
        ids = {r for e in alerts for r in e.attrs.get("references", []) if r}
        ids |= {e.attrs["alert_id"] for e in alerts if e.attrs.get("alert_id")}
        if not ids:
            return 0
        times = self._replacement_times(ids)
        by_time: dict[int, list[str]] = {}
        for alert_id, sent in times.items():
            by_time.setdefault(sent, []).append(alert_id)
        if by_time:
            self.c.batch_update_points(self.name, wait=True, update_operations=[
                models.SetPayloadOperation(set_payload=models.SetPayload(
                    payload={"superseded": True, "superseded_at_ts": sent},
                    filter=models.Filter(must=[
                        models.FieldCondition(key="alert_id", match=models.MatchAny(any=sorted(group)))])))
                for sent, group in by_time.items()])
        return len(times)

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
