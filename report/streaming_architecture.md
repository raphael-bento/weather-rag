# Streaming architecture

*Report section. Owner: Raphaël (streaming / Kafka).*

## Role of Kafka in the pipeline

The three producers (NWS alerts polled every 30 s, Open-Meteo 15-minute nowcasts, Florida roads) and the
indexer run as separate processes that never talk to each other directly. Apache Kafka
sits between them as a durable, replayable log. This gives three properties the RAG
system needs:

1. **Decoupling of rates.** The APIs deliver bursts (one NWS poll can return several
   hundred alerts), while the indexer is limited by embedding on the CPU (about 16 events/s,
   see the performance section). Kafka absorbs the burst, and the indexer drains it at its
   own pace without ever slowing the producers down.
2. **Crash recovery.** A stopped indexer resumes from its last committed offset. Nothing
   produced while it was down is lost.
3. **Reproducibility.** The topics keep 72 h of data, and every live event is also
   recorded to JSONL. The `replay` command re-injects a recording into Kafka at any speed,
   so every experiment runs on the same, fixed data.

## Topics

| Topic | Partitions | Content | Key |
|---|---|---|---|
| `weather.alerts` | 3 | one message per NWS CAP alert version (Alert, Update, Cancel) | hazard entity (VTEC event) |
| `weather.nowcast` | 3 | one message per location per 15-min slot | location id |
| `weather.dlq` | 1 | messages the indexer could not parse, with the error in a header | original key |

All messages use one JSON schema, `WeatherEvent` (`schema.py`), so the indexer does not
depend on the source. Each message carries a `produced_at` header, which is used to measure
the time spent in Kafka.

The cluster is a single Kafka 4.3 node in KRaft mode: the same process is both broker
and controller, so there is no ZooKeeper. The replication factor is 1. This is enough for
a laptop demo, but it is also the main limit of the deployment: the broker is a single
point of failure (see "Fault tolerance").

## Partitioning and message keys

Kafka only guarantees order inside a partition, and the partition is chosen from the
message key. The key therefore decides two things at once: ordering and load balance.

**Ordering requirement.** An NWS hazard is published as a chain of versions: an `Alert`,
then `Update`s, then a `Cancel`. Each version has a new id and lists the versions it
replaces in `references`. The indexer marks the replaced versions as *superseded* so that
an outdated warning is never retrieved. All versions of one hazard must therefore be read
in order, so they must share a key.

**First design (bug).** The original producer used the event type (`"Small Craft
Advisory"`, `"Flood Warning"`, …) as the key. This kept the chains ordered, but it put all
alerts of one type into one partition. On three saved weeks of real alerts, the busiest of 3
partitions receives 40 to 43 % of the traffic, and the busiest of 12 still receives 24 to 28 %.
With the final key below, it is 37 to 38 % and 11 to 12 %: a small gain with 3 partitions, a
larger one with more. (Our first 692-alert sample showed 64 % with 3 partitions, because 385 of
its alerts are Small Craft Advisories.)

**Final design.** Messages are keyed by *entity* (`partitioning.py`):

* An NWS alert uses its VTEC event code `office.phenomenon.significance.ETN` (for example
  `PHFO.FW.W.0001`). This code is identical across the Alert, Update and Cancel of one
  hazard, so the chain stays ordered in one partition. When a hazard is upgraded (for
  example a watch becomes a warning), the key follows the new live event.
* An alert without VTEC inherits the key of the version it references; a new chain uses its
  own id.
* A nowcast uses its location id.

The producer uses librdkafka's `murmur2_random` partitioner, which is the same key →
partition mapping as the Java client. (librdkafka's default is CRC32.) As a result,
`partition_for()` in our code predicts exactly where each key lands, which lets us study
the balance offline (Experiment 4).

## Producer configuration

| Setting | Value | Effect |
|---|---|---|
| `enable.idempotence` | true | the broker de-duplicates retries using (producer id, sequence number): no duplicate in the log after a network error or a broker restart |
| `acks` | all | a message is acknowledged only once it is written by all in-sync replicas (here, the single broker) |
| `linger.ms` | 20 | waits up to 20 ms to fill a batch: higher throughput for a small latency cost |
| `compression.type` | lz4 | cheap compression of the JSON text |
| `partitioner` | murmur2_random | Java-compatible key hashing |

The NWS producer keeps the set of alert versions it has already published in
`data/state/nws_seen.json`. The file is written only after Kafka has acknowledged every
message of a poll. Without it, every restart re-published all active alerts (several
hundred messages), which inflated the latency measurements (issue 3).

## Indexer: consumer group and delivery semantics

The indexer is a consumer group (`weather-indexer`) subscribed to both data topics. It
works in micro-batches of up to 64 messages:

1. consume up to 64 messages (or what arrives within 0.5 s);
2. parse them; a malformed message goes to `weather.dlq` instead of crashing the job;
3. chunk the events and embed all chunks of the batch in one call;
4. upsert into Qdrant (`wait=True`: the points are searchable when the call returns);
5. mark the superseded alert versions;
6. **commit the offsets, only now.**

Auto-commit is disabled, and `session.timeout.ms` is lowered from librdkafka's 45 s to 10 s so that a crashed indexer's partitions are reassigned quickly (measured in the performance section). Because the commit comes after the write, a crash at any point
before step 6 makes the next indexer re-read the batch: delivery is **at-least-once**.
The re-processing is harmless because Qdrant point ids are deterministic
(`uuid5(event_id + "#" + chunk_index)`): a replayed message overwrites the same points
instead of adding new ones. The result in the index is **exactly-once**, without Kafka
transactions. The fault-tolerance tests check this property directly.

Scaling out means starting more indexer processes with the same group id: Kafka assigns
each one a subset of the 6 partitions (3 per topic). With balanced keys, each instance
gets a similar share of the work; with the old event-type key, one instance would have
done most of it.

## Replay

`replay` re-sends a recording through the same producer. Two fixes made it usable for
experiments:

* **Re-timing (issue 1).** Each event is shifted by its own offset (recorded ingest time →
  moment it is sent), so the source delay and the validity period are kept and no event is
  ever dated in the future, whatever the speed. The old code used one global offset: at
  speed 10, an event recorded 50 min into the file arrived 44.5 min in the future, and the
  retriever dropped it.
* **Run separation (issue 4).** `--id-suffix` is now applied to the event id, the alert id,
  the references and the VTEC key. Two replays of the same file therefore form independent
  chains, and an Update from run 2 can no longer supersede an alert from run 1.

## Fault tolerance (design)

| Failure | What happens | Why nothing is lost or duplicated |
|---|---|---|
| Indexer crash | after `session.timeout.ms` (10 s) the group gives its partitions to another or the restarted indexer, which re-reads the uncommitted batch | commit after upsert + deterministic point ids |
| Producer restart | only alert versions not yet acknowledged are sent again | persisted `nws_seen.json`, written after acknowledgement |
| Broker restart | the producer keeps messages in its local queue and retries; the consumer reconnects | idempotent producer (no duplicates in the log); `acks=all`; the log is on disk |
| Failed offset commit (group membership lost, broker down) | logged; the batch is read again after the rebalance instead of crashing the indexer | same as above |
| Unparsable message | sent to `weather.dlq` with the error | the job keeps running; the message can be inspected and replayed |

The limit of this deployment is the single broker with replication factor 1. While it is
down, nothing can be written or read, and losing its disk would lose the 72 h log (the
Qdrant index itself would survive). A production setup would use three brokers with
`replication.factor=3` and `min.insync.replicas=2`; the client configuration would stay
the same.
