# Real-Time Severe Weather Advisory — RAG on streaming data with Kafka

M2 Data Science, IP Paris — Data Stream Processing, final project **P2 · theme 4**
("Real-Time Severe Weather Advisory").

A retrieval-augmented generation (RAG) system that answers questions such as
*"What is the likelihood of a flash flood in my neighborhood in the next 30 minutes,
and what road closures are reported?"* from **live** weather data. NWS alerts and
15-minute precipitation nowcasts are streamed through Kafka, chunked, embedded and
indexed continuously into Qdrant. At query time, retrieval is filtered by the
user's location and re-ranked by **recency**, so answers rely on context that is
seconds or minutes old.

## Architecture

```
 api.weather.gov /alerts/active ──► produce-alerts ──┐                   ┌─► data/recordings/*.jsonl (replayable)
  (CAP alerts, polled 30 s, ETag)                    │   Kafka (KRaft)   │
                                                     ├─► weather.alerts  │
 api.open-meteo.com minutely_15 ──► produce-nowcast ─┤   weather.nowcast ├─► index (consumer group "weather-indexer")
  (HRRR 15-min nowcast, 16 US points)                │   weather.dlq     │     chunk ─► embed (bge-small, ONNX) ─► upsert
                                                     │                   │     commit offsets after upsert (at-least-once)
 recorded JSONL ──────────────────► replay ──────────┘                   │
                                                                         ▼
                                     Qdrant collection "weather_events" (payload indexes: zones, time, geo, superseded)
                                                                         │
 ask "question" --place / --lat --lon ─► NWS /points → zone codes ─► filtered vector search ─► recency re-rank ─► Claude (or extractive)
```

| Concern | Choice | Why |
|---|---|---|
| Ingestion | Apache Kafka 4.3 (KRaft), idempotent producer, `acks=all` | durable buffer between bursty APIs and the indexer; replayable log |
| Event format | one JSON `WeatherEvent` for every source (`schema.py`) | the indexer is source-agnostic; a new source is just a new producer |
| Vector DB | Qdrant 1.20 | fast writes visible immediately, keyword/integer/geo payload indexes for filtering |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) | no GPU, no torch; 384-d |
| Location | user point → NWS zones (`/points`) matched against alert `geocode.UGC`; geo radius for events with coordinates | ~95% of NWS alerts have no polygon, only zone codes |
| Temporal awareness | hard filter on validity and replacement; alerts ranked by similarity, nowcasts by `0.6·cos + 0.3·2^(-age/30 min) + 0.1·severity` | on 60 test questions the recency and severity terms did not help for alerts (`results/search_test.json`) |
| Alert lifecycle | NWS `Update`/`Cancel` mark the versions they replace (`references` and `expiredReferences`) with the replacement time; `Past` notices are never shown | outdated warnings are not retrieved |
| Generation | Claude (`claude-haiku-5-5`, effort `low`), or a deterministic extractive digest | works without an API key; extractive = no-LLM baseline |
| Delivery semantics | commit after upsert + deterministic point ids (uuid5 of event id + chunk) | at-least-once delivery, exactly-once effect in the index |

## Repository structure

```
docker-compose.yml        Kafka (KRaft) + Qdrant (+ Kafka UI with --profile ui)
requirements.txt          pinned Python dependencies (Python 3.12)
pyproject.toml            installs the `weather_rag` package (src layout)
.env.example              all settings with their defaults
config/locations.yaml     watched US locations for the nowcast stream
src/weather_rag/
  cli.py                  `python -m weather_rag <command>`
  config.py               settings from env/.env
  schema.py               WeatherEvent: the message format on every topic
  sources/nws.py          NWS alerts client + normalisation
  sources/openmeteo.py    Open-Meteo 15-min nowcast + hazard rules
  geo.py                  lat/lon -> NWS zone codes (cached)
  producers.py            live pollers, recorder, replayer
  kafka_io.py             topics, producer, consumer
  chunking.py             paragraph packing with contextual headers
  embeddings.py           fastembed wrapper
  vector_store.py         Qdrant schema, upserts, supersession, retention
  indexer.py              streaming indexer (Kafka -> Qdrant) + latency metrics
  retriever.py            location/time filters + recency re-ranking
  generator.py            Claude answer / extractive fallback
  metrics.py              JSONL metric logs
tests/                    unit tests (no Kafka/Qdrant/network needed)
data/                     runtime: recordings, metrics, caches (git-ignored)
```

## Installation

Prerequisites: Docker Desktop, Python 3.12 (via [uv](https://docs.astral.sh/uv/) or python.org).

```powershell
docker compose up -d
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
copy .env.example .env
```

(Without uv: `py -3.12 -m venv .venv` then `.venv\Scripts\pip install -e .`.)

Claude credentials, for LLM answers (optional): `ant auth login`, or set `ANTHROPIC_API_KEY`.
Without credentials, `ask` falls back to the extractive answer.

## Running the pipeline

Run each long-lived command in its own terminal (Windows paths shown; use `.venv/bin/python` on Linux/macOS).

```powershell
.venv\Scripts\python -m weather_rag init               # topics + Qdrant collection (+ downloads the embedding model)
.venv\Scripts\python -m weather_rag index              # terminal 1: Kafka -> Qdrant, continuous
.venv\Scripts\python -m weather_rag produce-alerts     # terminal 2: NWS alerts every 30 s
.venv\Scripts\python -m weather_rag produce-nowcast    # terminal 3: Open-Meteo every 5 min
```

`produce-alerts` remembers the alert versions it has published in `data/state/nws_seen.json`,
so a restart only publishes what is new (`--resend-active` publishes every active alert again).

Ask questions (terminal 4):

```powershell
.venv\Scripts\python -m weather_rag ask "What is the likelihood of a flash flood in the next 30 minutes, and what road closures are reported?" --place houston --show-context
.venv\Scripts\python -m weather_rag ask "Is there a flood risk here right now and what should I do?" --lat 39.48 --lon -86.06
.venv\Scripts\python -m weather_rag status
```

`--place` takes an id from `config/locations.yaml`; any US point works with `--lat/--lon`.
`--backend extractive` skips the LLM.

### Reproducible runs: record and replay

Live producers write every event they publish to `data/recordings/*.jsonl`. Replaying
those files gives the same input stream again, either at original pace or faster.
Timestamps are shifted to "now" by default, so recency weighting behaves as it did live.

```powershell
.venv\Scripts\python -m weather_rag replay data\recordings\nws_alerts_*.jsonl --speed 10      # 10x real time
.venv\Scripts\python -m weather_rag replay data\recordings\*.jsonl --speed 0 --id-suffix run2 # max rate, as new documents
```

An offline sample (708 events recorded on 2026-12-07) is included in `data/samples/`:

```powershell
.venv\Scripts\python -m weather_rag replay data\samples\*.jsonl --speed 0
```

### Kafka partition keys

Every message is keyed by the real-world entity it describes, so all its versions land in
one partition and are consumed in order (Kafka only orders messages inside a partition):

- NWS alert: its VTEC event (`office.phenomenon.significance.ETN`), which NWS keeps
  identical across the Alert, Updates and Cancel of one hazard. Alerts without VTEC
  inherit the key of the version they reference.
- Nowcast: the location id.

The producer uses Kafka's murmur2 partitioner (`partitioner=murmur2_random`), the same
mapping as the Java client, so `weather_rag.partitioning.partition_for()` predicts where a
key lands. The previous key, the event type, put 64% of the sample in one partition
(385 Small Craft Advisories share one key); it is kept as `--partition-key event_type` for
experiment 4:

```powershell
.venv\Scripts\python scripts\exp4_partition_balance.py data\samples\nws_alerts_sample.jsonl   # offline, no Kafka
.venv\Scripts\python -m weather_rag replay data\samples\*.jsonl --speed 0 --partition-key event_type
```

### Tests

```powershell
.venv\Scripts\python -m pytest -q
```

### Benchmarks and fault-tolerance tests

These scripts drive the real pipeline (Kafka + Qdrant server + `python -m weather_rag index` as a
subprocess), always from empty topics and an empty collection, on the 708 sample events. They
write their results under `results/`; `scripts/plot_results.py` draws the figures in
`results/figures/` (needs `pip install matplotlib`). The numbers and their discussion are in
`report/performance_results.md`.

```bash
python scripts/benchmark.py throughput --repeats 3 --batch-sizes 16 64 128   # burst, events/s
python scripts/benchmark.py latency --rates 2 5 10 20 40 --events 300        # p50/p95/p99 per stage
python scripts/fault_tolerance.py            # kill the indexer / crash before commit / kill the broker
python scripts/exp4_live.py --instances 3    # experiment 4: 3 indexers drain a burst, per key strategy
python scripts/plot_results.py
```

`fault_tolerance.py` kills and restarts the broker, so it needs the local broker below (not the
Docker one). Without Docker, both services also run as native processes, with the same settings
as `docker-compose.yml` (Java 17+, the [Kafka 4.3 binary](https://kafka.apache.org/downloads) and
the [Qdrant release binary](https://github.com/qdrant/qdrant/releases)):

```bash
KAFKA_HOME=~/kafka_2.13-4.3.2 scripts/kafka_local.sh start     # stop | kill | status | reset
QDRANT_BIN=~/qdrant/qdrant scripts/qdrant_local.sh start
python -m weather_rag init
```

## Data sources

| Source | Endpoint | Key | Content |
|---|---|---|---|
| NOAA / NWS alerts | `https://api.weather.gov/alerts/active`, and `/alerts?message_type=cancel` for cancellations ([docs](https://www.weather.gov/documentation/services-web-api)) | none (User-Agent required) | every active US CAP alert: event, severity/urgency/certainty, areas (UGC zones), description, instructions, `references` to replaced versions |
| NWS points | `https://api.weather.gov/points/{lat},{lon}` | none | zone codes containing a point (location matching) |
| Open-Meteo | `https://api.open-meteo.com/v1/forecast?minutely_15=...` ([docs](https://open-meteo.com/en/docs)) | none | 15-min precipitation, weather code and gusts for the next 2 h (NOAA HRRR in the US) |

Both APIs cover the **United States** only (NWS), which defines the scope of the system.

## Metrics (evaluation plan)

The indexer logs, per event, to `data/metrics/indexing.jsonl`: `event_time`, `ingest_time`,
`produced_at`, `consumed_at`, `indexed_at`, and the derived latencies:

- `source_delay_s`: event issued → fetched by our producer (bounded by the API and the poll interval)
- `kafka_lat_s`: produced → consumed
- `pipeline_lat_s`: fetched → searchable in Qdrant (our system)
- `e2e_lat_s`: event → indexed ("event to indexed" in the brief)

`ask` logs `retrieve_ms`, `generate_ms`, `total_ms` and the age of the retrieved evidence
(freshness) to `data/metrics/queries.jsonl`.

First measurements (laptop, 16 cores, CPU only, cold start with 708 events):

| Stage | Measured |
|---|---|
| Kafka produce (replay, max rate) | ~8,000 events/s |
| Indexing throughput (embedding-bound) | ~18–22 events/s (~20k characters/s with bge-small) |
| Qdrant upsert + supersession, 64-event batch | ~70 ms |
| Retrieval (embed query + filtered search + re-rank) | ~35–45 ms |
| Steady state, fetched → searchable (16 nowcasts, indexer already running) | ~1.3 s (Kafka 0.55 s, embed 0.7 s, upsert 22 ms) |

Full benchmark with repeats, percentiles and fault tests (M1 Pro, Qdrant server): see
`report/performance_results.md` (about 29k events/s produced, 16 events/s indexed, p50 0.4 s /
p99 0.8 s from produce to searchable at 2 events/s).

Live NWS traffic is a few new alert versions per minute, so the indexer has a large margin.
Throughput is reported here only for cold starts and replays.

## Status / next steps

- [x] Kafka + Qdrant infrastructure, topics, collection
- [x] Live producers (NWS alerts, Open-Meteo nowcast), recorder, replayer
- [x] Streaming indexer with at-least-once commits, idempotent upserts, DLQ, supersession, retention
- [x] Location-filtered, recency-weighted retrieval; Claude / extractive generation; CLI
- [x] Benchmark scripts: throughput vs. batch size, latency percentiles per stage (`scripts/benchmark.py`)
- [ ] Benchmark: other embedding models, retrieval freshness
- [x] Fault-tolerance experiments: kill/restart the indexer and broker mid-stream, no loss and no duplicates (`scripts/fault_tolerance.py`)
- [x] Experiment 4: Kafka key, offline balance and live drain with 3 indexers
- [ ] Retrieval evaluation: labelled question set, recency-weight ablation, extractive vs. LLM
- [ ] Road-closure source (state DOT 511 feeds) for the second half of the example query
- [ ] Demo UI (Streamlit) for the defense
