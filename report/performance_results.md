# System performance results

*Report section draft. Owner: Raphaël (streaming / Kafka). Every number comes from a file in
`results/`, produced by the script named in each subsection. Figures are in `results/figures/`
(`python scripts/plot_results.py`).*

## Setup

All runs used one laptop: Apple M1 Pro, 8 cores, 16 GB RAM, macOS, Python 3.12. The stack was
Kafka 4.3.2 (single KRaft node), Qdrant 1.20.3 server, and the `BAAI/bge-small-en-v1.5`
embedding model on the CPU (ONNX). Kafka and Qdrant ran as native processes
(`scripts/kafka_local.sh`, `scripts/qdrant_local.sh`) with the same settings as
`docker-compose.yml`. The data was the fixed recorded sample in `data/samples/` (692 NWS alerts
and 16 nowcasts, i.e. 708 events and 852 chunks), replayed with a new id suffix for every run.
Every run starts from empty topics and an empty collection.

Latencies are measured per event from timestamps written by the pipeline itself
(`data/metrics/indexing.jsonl`):

* **Kafka stage** = consumed by the indexer − `produced_at` header. This covers the broker and
  the time the message waits for the indexer.
* **Index stage** = written to Qdrant − consumed. This covers chunking, embedding and the
  upsert with `wait=True`.
* **Pipeline latency** = searchable in Qdrant − sent by the producer, the sum of both stages. This
  is the "event-to-indexed" latency asked in the brief. (The source delay of the NWS API, i.e. the
  time between the alert being issued and it appearing in the feed, comes on top. It is not under
  our control.)

## Throughput (`scripts/benchmark.py throughput`)

In each run, all 708 events are produced as fast as possible, then one indexer drains the backlog.
Each batch size was run 3 times.

| Indexer batch size | Producer (events/s) | Indexer (events/s) | Embedding share of indexer time | Upsert share |
|---|---|---|---|---|
| 16 | 29 800 ± 560 | 14.3 ± 0.4 | 97.9 % | 0.9 % |
| 64 (default) | 28 800 ± 1 300 | 16.0 ± 0.2 | 98.4 % | 0.4 % |
| 128 | 29 300 ± 1 500 | 16.5 ± 0.03 | 98.4 % | 0.4 % |

![Indexer throughput](../results/figures/indexer_throughput.png)

* **Kafka is not the bottleneck.** The idempotent producer (`acks=all`, lz4) writes about 29 000
  events/s, roughly 1 800 times what the indexer can absorb. One NWS poll (a few hundred alerts)
  is in Kafka in tens of milliseconds.
* **Embedding is the bottleneck.** 98 % of the indexer's time is spent embedding on the CPU. The
  Qdrant upsert takes less than 1 %.
* **Larger micro-batches help a little:** from 14.3 events/s with batches of 16 to 16.5 with 128
  (+15 %), because one ONNX call over more texts amortises its fixed cost. The gain from 64 to 128
  is small (+3 %), so 64 stays the default: a batch of 64 is about 4 s of work, which keeps the
  commit frequent.
* The capacity of one indexer is therefore **about 16 events/s (about 19 chunks/s)**. The live
  NWS feed averages far less (a few hundred new versions per hour across the US), but a burst of
  several hundred alerts takes 30–45 s to be fully searchable.

## Latency vs. arrival rate (`scripts/benchmark.py latency`)

Here the indexer is already running, and events arrive at a fixed rate. Each rate measures 300
events, after 20 warm-up events that are not counted.

| Rate (events/s) | Kafka stage p50 / p95 / p99 (s) | Index stage p50 / p95 / p99 (s) | **Pipeline p50 / p95 / p99 (s)** | Mean batch |
|---|---|---|---|---|
| 2 | 0.35 / 0.58 / 0.62 | 0.08 / 0.17 / 0.23 | **0.41 / 0.72 / 0.80** | 1.3 |
| 5 | 0.40 / 0.74 / 0.86 | 0.25 / 0.42 / 0.56 | **0.67 / 1.11 / 1.23** | 3.9 |
| 10 | 0.79 / 1.60 / 1.79 | 1.08 / 1.46 / 1.46 | **1.81 / 2.84 / 3.14** | 15.3 |
| 20 | 2.28 / 6.00 / 6.60 | 4.04 / 4.46 / 4.46 | **6.48 / 9.09 / 9.39** | 55.9 |
| 40 | 4.91 / 10.87 / 11.17 | 3.74 / 4.14 / 4.14 | **8.86 / 14.00 / 14.30** | 61.4 |

![Latency vs rate](../results/figures/latency_vs_rate.png)

* **Below capacity, an event is searchable in under a second at the median.** At 2–5 events/s the
  p99 stays at 0.8–1.2 s. At 10 events/s (60 % of capacity) the p99 reaches 3.1 s.
* **At low rate, the Kafka stage is dominated by the indexer's batch window, not by the broker.**
  The indexer asks for up to 64 messages and waits at most 0.5 s to fill the batch. A message that
  arrives alone therefore waits 0–0.5 s, which explains the 0.35 s median at 2 events/s. Lowering
  this window would cut latency at low rates at the cost of more, smaller embedding calls. This
  is the classic micro-batching trade-off.
* **Above capacity (20 and 40 events/s), the system is saturated.** Batches fill up (56–61
  events), and each event waits for the batches in front of it, so the Kafka stage grows. With a
  run of only 300 events, the backlog stays short. In a longer overload the backlog, and so the
  latency, would keep growing linearly until the burst ends. Kafka absorbs it without loss. The
  fix is to add indexers to the consumer group (up to 6, one per partition), which is only
  efficient if the keys spread the load (Experiment 4).

## Fault tolerance (`scripts/fault_tolerance.py`)

Each scenario runs from empty topics and an empty collection. It then checks that every expected
Qdrant point (`uuid5(event_id#chunk)`) exists (no loss), and that Qdrant holds exactly 852 points
and Kafka exactly one message per event (no duplicates). The lag of the indexer group is sampled
every 0.5 s. The random times are drawn with seed 42.

| Scenario | Failure | Lost | Duplicated | Recovery |
|---|---|---|---|---|
| Indexer killed (`SIGKILL`) during a 708-event backlog, down 15 s | at t = 17.7 s, 3 batches committed | 0 | 0 (852 points) | resumes 3.5 s after restart, backlog cleared in 33 s |
| Indexer crashes **after the Qdrant write, before the commit** (fault injection, batch 3) | 192 events in Qdrant, 128 committed in Kafka | 0 | 0 (852 points) | the 64 uncommitted events are read again and overwrite the same points; resumes in 4.5 s |
| Kafka broker killed (`SIGKILL`) while events arrive at 10/s, down 29.5 s (15 s + 14.5 s restart) | producer keeps 300+ messages in its local queue | 0 (400/400 acknowledged) | 0 (400 messages in Kafka, 535 points) | lag back to 0 about 34 s after the broker is back; 13 events processed twice |

![Lag during the failures](../results/figures/fault_tolerance_lag.png)

What the tests confirm:

* **At-least-once delivery + idempotent writes = exactly-once in the index.** The worst case is
  a crash between the write and the commit. There, 64 events were in Qdrant but not committed.
  After the restart they were consumed and written again, and Qdrant still holds exactly 852
  points, because the point ids are deterministic.
* **The idempotent producer survives a broker crash without duplicates.** The 400 events were all
  acknowledged after the restart, and Kafka holds exactly 400 messages: the retried messages were
  de-duplicated by the broker. On the consumer side, 13 events were processed twice: their offset
  commit failed while the broker was down, so they were read again, which is harmless.

What the tests found and fixed:

1. **Slow failover after an indexer crash.** With librdkafka's default `session.timeout.ms` of
   45 s, the group waits 45 s before it gives the dead indexer's partitions to the restarted one.
   The new indexer did nothing for 28–31 s after its restart. The first version of the test even
   reported a loss, because the restarted indexer exited on idle before receiving any partition.
   We set `session.timeout.ms = 10 s` (`KAFKA_SESSION_TIMEOUT_MS`), and the restarted indexer now
   resumes in 3.5–4.5 s, with the backlog cleared about 25 s sooner:

   | session timeout | resume after restart | backlog cleared after restart |
   |---|---|---|
   | 45 s (librdkafka default) | 27.6 s / 30.8 s | 59.1 s / 63.3 s |
   | 10 s (ours) | 3.5 s / 4.5 s | 33.4 s / 38.1 s |

   (kill / crash-before-commit scenarios. The cost: an indexer that is frozen for more than 10 s,
   for example during a long GC pause, is considered dead, and its batch is re-processed. This is
   harmless here.)
2. **The indexer crashed when an offset commit failed.** During the first benchmark, the laptop
   went to sleep in the middle of a batch. When it woke up, the group had already evicted the
   indexer, and `commit()` raised `_ASSIGNMENT_LOST`, which killed the process. Nothing was lost
   (the batch was not committed), but the indexer stopped for no reason. A failed commit is now
   logged, and the batch is simply read again after the rebalance (unit tests in
   `tests/test_indexer_commit.py`). The broker-kill scenario exercises this path (13 events read
   twice, no crash).

Limit: with one broker, nothing can be produced or consumed while it is down. The producer
buffers messages locally (here about 300 messages for 30 s), and `message.timeout.ms` (5 min by
default) bounds how long an outage can last before the producer reports failed deliveries.

## Experiment 4: Kafka key (event type vs. entity)

### Offline balance (`scripts/exp4_partition_balance.py`)

The key → partition mapping is computed with the same murmur2 hash as the producer.

**Real weeks, with VTEC codes** (`--weeks`). Share of the alerts in the busiest partition, on the
three saved weeks of NWS alerts (11,979, 13,738 and 15,680 alerts; the weeks overlap):

| Key | 3 partitions | 6 partitions | 12 partitions |
|---|---|---|---|
| event type (old) | 40.3–43.0 % | 31.0–34.2 % | 23.6–27.5 % |
| entity (VTEC event) | 36.9–38.0 % | 19.5–20.1 % | 11.1–11.6 % |

With 3 partitions, as in our system, the gain is small. It grows with the number of partitions,
because the most common type (Small Craft Advisory, 20 to 26 % of the alerts) always stays in one
partition. (See `results/exp4_partition_balance_weeks.csv`.)

**The 692-alert sample.** It was recorded without VTEC codes, so the "entity" key is the alert id
(or the id of the version it replaces). More than half of it is one type, so it shows a larger
gain than the real weeks.

| Partitions | Key | Distinct keys | Max partition share | Max / mean |
|---|---|---|---|---|
| 3 | event type (old) | 30 | 64.3 % | 1.93 |
| 3 | entity (alert ids) | 687 | 39.2 % | 1.18 |
| 6 | event type | 30 | 59.0 % | 3.54 |
| 6 | entity | 687 | 21.2 % | 1.28 |
| 12 | event type | 30 | 58.5 % | 7.02 |
| 12 | entity | 687 | 11.8 % | 1.42 |

(See `results/exp4_partition_balance.csv` for every row.) With the event-type key, the 385 Small
Craft Advisories share one key, so one partition keeps about 60 % of the traffic, however many
partitions are added. With the entity key, the largest share falls as 1/n.

### Live: three indexers draining a burst (`scripts/exp4_live.py`)

Each run produces the 708 events as one burst, then starts 3 indexers in one consumer group
(6 partitions, so 2 each). Each key strategy was run twice, alternating.

| Key | Messages per alert partition | Events per indexer (busiest first) | Busiest indexer share | Time to drain the burst |
|---|---|---|---|---|
| entity, run 1 | 243 / 213 / 236 | 307 / 213 / 188 | 43 % | 45.3 s |
| entity, run 2 | 218 / 253 / 221 | 262 / 228 / 218 | 37 % | 44.4 s |
| event type, run 1 | 445 / 183 / 64 | 500 / 128 / 80 | 71 % | 46.9 s |
| event type, run 2 | 445 / 183 / 64 | 500 / 192 / 16 | 71 % | 42.7 s |

(The live entity counts differ from the offline table: the replay adds a run suffix to the alert
ids, and the sample has no VTEC, so each run hashes different keys. The event-type keys do not
change, so their counts are identical in both runs.)

* **The imbalance is real in the live system.** With the event-type key, one indexer processed 71 %
  of the burst. With the entity key, the busiest one processed 37–43 %, close to the ideal 33 %.
* **On one laptop, the drain time does not change (about 45 s in both cases).** The three
  indexers share the same 8 CPU cores, and each one's ONNX runtime uses all of them. So when two
  indexers run out of work, the third simply gets the whole CPU. 708 events in 45 s is 16
  events/s, exactly the capacity of a *single* indexer: adding indexers on the same machine gives
  no speed-up at all, because the limit is the CPU, not the number of consumers.
* **The key matters when indexers have their own CPU** (separate machines or containers with
  CPU limits), which is how a consumer group is scaled in practice. The drain time is then set by
  the busiest indexer. *Projection* from the measured per-indexer counts and the measured
  single-indexer capacity of 16 events/s: event-type key 500 / 16 ≈ 31 s; entity key
  307 / 16 ≈ 19 s (run 1) or 262 / 16 ≈ 16 s (run 2). That is 1.6–1.9 times faster with the
  entity key on this sample. On the real weeks with 3 partitions, the busiest partition is only
  about 1.1 times smaller, so the gain would be about 1.1 times. This is an estimate, not a
  measurement: we did not have several machines.

Conclusion for Experiment 4: the entity key keeps the ordering guarantee that supersession needs
(all versions of one hazard in one partition), and it spreads the load better. The event-type key
keeps the same ordering, but its most common type caps the useful parallelism at about 4 to 5
indexers on the real weeks (1.7 on the sample), whatever the number of partitions. With 3
partitions the difference is small.
