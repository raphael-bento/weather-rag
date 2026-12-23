"""Streaming indexer: Kafka -> chunk -> embed -> Qdrant, continuously.

Loop (micro-batches):
  1. consume up to `batch_size` messages (or whatever arrived within 0.5 s)
  2. parse; malformed messages go to the dead-letter topic instead of crashing the job
  3. chunk every event, embed all chunks of the batch in one call (batching amortises ONNX overhead)
  4. upsert into Qdrant (wait=True: points are searchable when the call returns)
  5. mark superseded alert versions (NWS Update/Cancel)
  6. commit Kafka offsets  <- only now: a crash before this point replays the batch (at-least-once),
                              and deterministic point ids make the replay harmless
  7. log per-event latencies to data/metrics/indexing.jsonl
"""
from __future__ import annotations

import logging
import os
import signal
import time

from confluent_kafka import KafkaError, KafkaException, Producer
from qdrant_client import models

from .chunking import chunk_event
from .config import settings
from .embeddings import get_embedder
from .kafka_io import make_consumer
from .metrics import MetricsLog
from .schema import WeatherEvent, parse_iso, to_iso, utcnow
from .vector_store import VectorStore, point_id

log = logging.getLogger(__name__)


def _header(msg, name: str) -> str | None:
    for k, v in msg.headers() or []:
        if k == name:
            return v.decode()
    return None


def _seconds(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    return round((parse_iso(b) - parse_iso(a)).total_seconds(), 3)


def _commit(consumer) -> bool:
    """Synchronous commit that survives a lost group membership.

    A commit fails when the consumer was out of its group for too long (machine asleep,
    a batch slower than max.poll.interval.ms, broker restart). The batch is already in
    Qdrant; its offsets are simply not committed, so after the rebalance the batch is
    read again and re-written to the same point ids. Crashing here would lose nothing
    either, but would stop the indexer for no reason.
    """
    try:
        consumer.commit(asynchronous=False)
        return True
    except KafkaException as e:
        if e.args[0].code() == KafkaError._NO_OFFSET:   # nothing new to commit
            return True
        log.warning("offset commit failed (%s): batch will be re-read after rebalance", e.args[0].str())
        return False


def run(batch_size: int = 64, group_id: str | None = None, from_beginning: bool = True,
        max_events: int | None = None, idle_exit_s: float | None = None) -> None:
    stop = False

    def handler(signum, frame):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, handler)

    embedder = get_embedder()
    store = VectorStore()
    store.ensure_collection(embedder.dim)
    consumer = make_consumer([settings.topic_alerts, settings.topic_nowcast], group_id, from_beginning)
    dlq = Producer({"bootstrap.servers": settings.kafka_bootstrap})
    metrics = MetricsLog("indexing")
    # Fault injection for scripts/fault_tolerance.py: crash (like kill -9) right after the
    # N-th batch is in Qdrant but before its offsets are committed. Unset in normal runs.
    crash_after = int(os.environ.get("INDEXER_FAULT_AFTER_UPSERT_BATCH", "0"))
    batches = 0

    total, window_n, window_t0 = 0, 0, time.monotonic()
    last_msg, last_prune = time.monotonic(), 0.0
    log.info("indexer started (group=%s, batch=%d)", group_id or settings.indexer_group, batch_size)
    try:
        while not stop:
            msgs = consumer.consume(num_messages=batch_size, timeout=0.5)
            now_mono = time.monotonic()
            if not msgs:
                if idle_exit_s and now_mono - last_msg > idle_exit_s:
                    log.info("idle for %.0f s, exiting", idle_exit_s)
                    break
                continue
            last_msg = now_mono
            consumed_at = to_iso(utcnow())

            events: list[tuple[WeatherEvent, str | None]] = []
            for m in msgs:
                if m.error():
                    if m.error().code() != KafkaError._PARTITION_EOF:
                        log.error("consumer error: %s", m.error())
                    continue
                try:
                    events.append((WeatherEvent.from_json(m.value()), _header(m, "produced_at")))
                except (ValueError, TypeError) as e:
                    log.warning("bad message at %s[%d]@%d -> DLQ: %s", m.topic(), m.partition(), m.offset(), e)
                    dlq.produce(settings.topic_dlq, value=m.value(), key=m.key(),
                                headers={"error": str(e)[:500].encode(), "origin": m.topic().encode()})
            dlq.poll(0)
            if not events:
                _commit(consumer)
                continue

            # chunk + embed (one embedding call per micro-batch)
            t0 = time.perf_counter()
            chunked = [(ev, prod, chunk_event(ev)) for ev, prod in events]
            texts = [c for _, _, chunks in chunked for c in chunks]
            vectors = embedder.embed_documents(texts)
            embed_ms = (time.perf_counter() - t0) * 1000

            # build points and upsert
            t1 = time.perf_counter()
            written_at = to_iso(utcnow())  # stored in the payload; exact latencies go to the metrics log
            points, vi = [], 0
            for ev, _, chunks in chunked:
                for i, chunk in enumerate(chunks):
                    points.append(models.PointStruct(
                        id=point_id(ev.event_id, i), vector=vectors[vi],
                        payload=VectorStore.build_payload(ev, chunk, i, len(chunks), written_at)))
                    vi += 1
            store.upsert(points)
            store.apply_supersession([ev for ev, _, _ in chunked])
            upsert_ms = (time.perf_counter() - t1) * 1000
            indexed_at = to_iso(utcnow())
            batches += 1
            if batches == crash_after:
                log.error("fault injection: exiting after upsert of batch %d, before commit", batches)
                os._exit(137)

            _commit(consumer)

            for ev, produced_at, chunks in chunked:
                metrics.write({
                    "event_id": ev.event_id, "source": ev.source, "n_chunks": len(chunks),
                    "event_time": ev.event_time, "ingest_time": ev.ingest_time, "produced_at": produced_at,
                    "consumed_at": consumed_at, "indexed_at": indexed_at,
                    "source_delay_s": _seconds(ev.event_time, ev.ingest_time),
                    "kafka_lat_s": _seconds(produced_at, consumed_at),
                    "pipeline_lat_s": _seconds(ev.ingest_time, indexed_at),
                    "e2e_lat_s": _seconds(ev.event_time, indexed_at),
                    "batch_events": len(events), "batch_chunks": len(texts),
                    "batch_embed_ms": round(embed_ms, 1), "batch_upsert_ms": round(upsert_ms, 1),
                })
            total += len(events)
            window_n += len(events)

            if now_mono - window_t0 >= 10:
                log.info("indexed %d events total | %.1f events/s over last %.0f s | last batch: %d events, "
                         "%d chunks, embed %.0f ms, upsert %.0f ms",
                         total, window_n / (now_mono - window_t0), now_mono - window_t0,
                         len(events), len(texts), embed_ms, upsert_ms)
                window_n, window_t0 = 0, now_mono
            if now_mono - last_prune > 300:
                store.prune(utcnow())
                last_prune = now_mono
            if max_events and total >= max_events:
                break
    finally:
        log.info("indexer stopping: %d events indexed this run; closing consumer", total)
        consumer.close()   # leaves the group cleanly -> fast rebalance for a restarted indexer
        dlq.flush(5)
        metrics.close()
