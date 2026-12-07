"""Kafka helpers (confluent-kafka): topic creation, producer and consumer factories.

Delivery guarantees
-------------------
* Producer: idempotent (`enable.idempotence=true`, `acks=all`), so broker-side
  retries never create duplicates within a producer session.
* Indexer: auto-commit is disabled; offsets are committed only *after* the batch
  is upserted into Qdrant => at-least-once. Qdrant point ids are deterministic
  (uuid5 of event_id + chunk index), so a replayed message overwrites the same
  points: the index is effectively exactly-once.
"""
from __future__ import annotations

import logging
import time

from confluent_kafka import Consumer, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from .config import settings
from .schema import WeatherEvent, to_iso, utcnow

log = logging.getLogger(__name__)


def ensure_topics(bootstrap: str | None = None) -> None:
    bootstrap = bootstrap or settings.kafka_bootstrap
    admin = AdminClient({"bootstrap.servers": bootstrap})
    wanted = {
        settings.topic_alerts: settings.topic_partitions,
        settings.topic_nowcast: settings.topic_partitions,
        settings.topic_dlq: 1,
    }
    existing = set(admin.list_topics(timeout=10).topics)
    new = [NewTopic(t, num_partitions=p, replication_factor=1) for t, p in wanted.items() if t not in existing]
    if not new:
        log.info("topics already exist: %s", ", ".join(wanted))
        return
    for topic, fut in admin.create_topics(new).items():
        try:
            fut.result()
            log.info("created topic %s", topic)
        except KafkaException as e:  # created concurrently by another process
            log.warning("topic %s: %s", topic, e)


class EventProducer:
    """Thin wrapper that serialises WeatherEvents and stamps `produced_at` in a header."""

    def __init__(self, bootstrap: str | None = None):
        self._p = Producer({
            "bootstrap.servers": bootstrap or settings.kafka_bootstrap,
            "enable.idempotence": True,
            "acks": "all",
            "linger.ms": 20,            # small batching window: throughput vs. latency
            "compression.type": "lz4",
        })
        self.delivered = 0
        self.failed = 0

    def _on_delivery(self, err, msg) -> None:
        if err is not None:
            self.failed += 1
            log.error("delivery failed for key=%s: %s", msg.key(), err)
        else:
            self.delivered += 1

    def send(self, topic: str, event: WeatherEvent) -> None:
        while True:
            try:
                self._p.produce(
                    topic,
                    key=event.key.encode("utf-8"),
                    value=event.to_json(),
                    headers={"produced_at": to_iso(utcnow()).encode()},
                    on_delivery=self._on_delivery,
                )
                break
            except BufferError:          # local queue full: let librdkafka drain it
                self._p.poll(0.5)
        self._p.poll(0)

    def flush(self, timeout: float = 30) -> int:
        return self._p.flush(timeout)


def make_consumer(topics: list[str], group_id: str | None = None, from_beginning: bool = True) -> Consumer:
    c = Consumer({
        "bootstrap.servers": settings.kafka_bootstrap,
        "group.id": group_id or settings.indexer_group,
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest" if from_beginning else "latest",
        "max.poll.interval.ms": 300_000,
    })
    c.subscribe(topics)
    return c


def wait_for_kafka(timeout_s: float = 60) -> None:
    """Block until the broker answers (used by `init` right after `docker compose up`)."""
    admin = AdminClient({"bootstrap.servers": settings.kafka_bootstrap})
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            admin.list_topics(timeout=5)
            return
        except KafkaException:
            if time.monotonic() > deadline:
                raise
            log.info("waiting for Kafka at %s ...", settings.kafka_bootstrap)
            time.sleep(2)
