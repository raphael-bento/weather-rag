# Real-Time Severe Weather Advisory: RAG on streaming data with Kafka

M2 Data Science, IP Paris, Data Stream Processing, final project **P2 · theme 4**
("Real-Time Severe Weather Advisory").

A retrieval-augmented generation (RAG) system that answers questions such as
*"What is the likelihood of a flash flood in my neighborhood in the next 30 minutes,
and what road closures are reported?"* from **live** weather data. NWS alerts,
15-minute precipitation nowcasts and Florida road closures are streamed through Kafka,
chunked, embedded and indexed continuously into Qdrant. At query time, only events that
apply to the user's location and are **still in force** can be retrieved. A Streamlit app
shows the live map, the answers and their sources.

## Architecture

```
 api.weather.gov /alerts/active ──► produce-alerts ──┐                   ┌─► data/recordings/*.jsonl (replayable)
  (CAP alerts, polled 30 s, ETag)                    │   Kafka (KRaft)   │
 api.open-meteo.com minutely_15 ──► produce-nowcast ─┼─► weather.alerts  ├─► index (consumer group "weather-indexer")
  (HRRR 15-min nowcast, 17 US points)                │   weather.nowcast │     chunk ─► embed (bge-small, ONNX) ─► upsert
 Florida DOT WZDx feed ───────────► produce-roads ───┤   weather.dlq     │     commit offsets after upsert (at-least-once)
  (road closures, sent to weather.alerts)            │                   │
 recorded JSONL ──────────────────► replay ──────────┘                   ▼
                                     Qdrant collection "weather_events" (payload indexes: zones, time, geo, superseded)
                                                                         │
 question + place ─► NWS /points → zone codes ─► filtered vector search ─► ranking + nearest alerts, nowcast, roads
 (`ask` command or Streamlit app)                                        └─► Claude (or Ollama, or extractive)
```

| Concern | Choice | Why |
|---|---|---|
| Ingestion | Apache Kafka 4.3 (KRaft), idempotent producer, `acks=all` | durable buffer between bursty APIs and the indexer; replayable log |
| Event format | one JSON `WeatherEvent` for every source (`schema.py`) | the indexer is source-agnostic; a new source is just a new producer |
| Vector DB | Qdrant 1.20 | fast writes visible immediately, keyword/integer/geo payload indexes for filtering |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) | no GPU, no torch; 384-d |
| Location | user point → NWS zones (`/points`) matched against alert `geocode.UGC`; geo radius for events with coordinates | 80 to 97% of NWS alerts, depending on the day, have no polygon, only zone codes |
| Temporal awareness | hard filter on validity and replacement; alerts ranked by similarity, nowcasts by `0.6·cos + 0.3·2^(-age/30 min) + 0.1·severity` | on 60 test questions the recency and severity terms did not help for alerts (`results/search_test.json`) |
| Nearby events | the 2 nearest alerts, the nearest nowcast and the 2 nearest road closures are always added to the ranked results | the ranking does not use distance |
| Alert lifecycle | NWS `Update`/`Cancel` mark the versions they replace (`references` and `expiredReferences`) with the replacement time; `Past` notices are never shown | outdated warnings are not retrieved |
| Generation | Claude (`claude-haiku-5-5`, effort `low`), which reads the full text of each alert; also a local model through Ollama, or a deterministic extractive digest | works without an API key; extractive = no-LLM baseline |
| Delivery semantics | commit after upsert + deterministic point ids (uuid5 of event id + chunk) | at-least-once delivery, exactly-once effect in the index |

## Repository structure

```
docker-compose.yml        Kafka (KRaft) + Qdrant (+ Kafka UI with --profile ui)
requirements.txt          pinned Python dependencies (Python 3.12)
requirements-eval.txt     separate environment for the RAGAS judge
pyproject.toml            installs the `weather_rag` package (src layout)
.env.example              all settings with their defaults
config/locations.yaml     17 watched US locations for the nowcast stream
src/weather_rag/
  cli.py                  `python -m weather_rag <command>`
  config.py               settings from env/.env
  schema.py               WeatherEvent: the message format on every topic
  sources/nws.py          NWS alerts client + normalisation
  sources/openmeteo.py    Open-Meteo 15-min nowcast + hazard rules
  sources/roads.py        road closures from WZDx feeds (Florida DOT)
  sources/iem_cap.py      loader for past storms (IEM CAP archive)
  geo.py                  lat/lon -> NWS zone codes (cached)
  producers.py            live pollers, recorder, replayer
  partitioning.py         Kafka message keys (one per hazard)
  kafka_io.py             topics, producer, consumer
  chunking.py             paragraph packing with contextual headers
  embeddings.py           fastembed wrapper
  vector_store.py         Qdrant schema, upserts, supersession, retention
  indexer.py              streaming indexer (Kafka -> Qdrant) + latency metrics
  retriever.py            location/time filters, ranking, nearby events
  generator.py            Claude / Ollama answer, extractive fallback
  metrics.py              JSONL metric logs
app/streamlit_app.py      demo UI (live pipeline or offline storm replay)
scripts/                  benchmarks, crash tests, evaluation, figures
eval/                     question sets, hazard labels, frozen file hashes
results/                  output of every experiment (JSON, CSV, figures)
report/                   report sections (architecture, performance, freshness)
tests/                    unit tests (no Kafka/Qdrant/network needed)
data/samples/             recorded events for offline runs, NWS snapshots for the evaluation
data/ (other folders)     runtime: recordings, metrics, caches (git-ignored)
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
Without credentials, `ask` falls back to the extractive answer. To use a local model instead:
install [Ollama](https://ollama.com), run `ollama pull qwen3:8b` and set `LLM_BACKEND=ollama`.

## Running the pipeline

Run each long-lived command in its own terminal (Windows paths shown; use `.venv/bin/python` on Linux/macOS).

```powershell
.venv\Scripts\python -m weather_rag init               # topics + Qdrant collection (+ downloads the embedding model)
.venv\Scripts\python -m weather_rag index              # terminal 1: Kafka -> Qdrant, continuous
.venv\Scripts\python -m weather_rag produce-alerts     # terminal 2: NWS alerts every 30 s
.venv\Scripts\python -m weather_rag produce-nowcast    # terminal 3: Open-Meteo every 5 min
.venv\Scripts\python -m weather_rag produce-roads      # terminal 4: Florida road closures
```

`produce-alerts` remembers the alert versions it has published in `data/state/nws_seen.json`,
so a restart only publishes what is new (`--resend-active` publishes every active alert again).

Ask questions (terminal 5):

```powershell
.venv\Scripts\python -m weather_rag ask "What is the likelihood of a flash flood in the next 30 minutes, and what road closures are reported?" --place houston --show-context
.venv\Scripts\python -m weather_rag ask "Is there a flood risk here right now and what should I do?" --lat 39.48 --lon -86.06
.venv\Scripts\python -m weather_rag status
```

`--place` takes an id from `config/locations.yaml`; any US point works with `--lat/--lon`.
`--backend extractive` skips the LLM.

### Demo app

```powershell
.venv\Scripts\streamlit run app\streamlit_app.py
```

- **Live Kafka + Qdrant** mode uses the running pipeline: map of the active events, questions with
  cited sources, and a button that sends a `TEST PROBE` alert through Kafka and times it.
- **Storm Replay** mode needs neither Docker nor the live APIs: it answers from `data/samples/`.
  The app starts in this mode when Qdrant is not running.

The answer mode is `extractive` by default; choose `anthropic` in the sidebar for Claude answers.

### Reproducible runs: record and replay

Live producers write every event they publish to `data/recordings/*.jsonl`. Replaying
those files gives the same input stream again, either at original pace or faster.
Timestamps are shifted to "now" by default, so recency weighting behaves as it did live.

```powershell
.venv\Scripts\python -m weather_rag replay data\recordings\nws_alerts_*.jsonl --speed 10      # 10x real time
.venv\Scripts\python -m weather_rag replay data\recordings\*.jsonl --speed 0 --id-suffix run2 # max rate, as new documents
```

`data/samples/` holds 810 recorded events: 692 NWS alerts, 17 nowcasts, 82 alerts of the
2026-12-01 storm (IEM archive) and 19 Florida road events:

```powershell
.venv\Scripts\python -m weather_rag replay data\samples\*.jsonl --speed 0
```

Any past day can be downloaded from the IEM archive and replayed the same way:

```powershell
.venv\Scripts\python scripts\fetch_iem_storm.py --date 2026-12-01 --hours 0-2 --out data\storms\iem_20261201.jsonl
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
key lands. The previous key, the event type, is kept as `--partition-key event_type` for
experiment 4. Share of the alerts in the busiest partition, on the three saved weeks
(11,979 to 15,680 alerts, overlapping):

| Key | 3 partitions | 6 partitions | 12 partitions |
|---|---|---|---|
| Event type (old) | 40 to 43% | 31 to 34% | 24 to 28% |
| VTEC event (now) | 37 to 38% | 20% | 11 to 12% |

With 3 partitions, as here, the gain is small; it grows with more partitions. The sample in
`data/samples/nws_alerts_sample.jsonl` shows a larger gain (64% to 39% with 3 partitions), but
it is not typical: it has no VTEC codes, so the alert ids are the keys, and 385 of its 692
alerts are Small Craft Advisories.

```powershell
.venv\Scripts\python scripts\exp4_partition_balance.py --weeks   # offline, no Kafka
.venv\Scripts\python scripts\exp4_partition_balance.py data\samples\nws_alerts_sample.jsonl   # the sample
.venv\Scripts\python -m weather_rag replay data\samples\*.jsonl --speed 0 --partition-key event_type
```

### Tests

```powershell
.venv\Scripts\python -m pytest -q
```

## Reproducing the results

Seed 42, except for the three Qwen runs (seeds 1 to 3) and Claude (no seed). The code kept changing after some experiments, so each result is tied to the
commit that produced it. "main" means the current version works.

| Result | Command (`python scripts/...`) | Commit | Needs | Output in `results/` |
|---|---|---|---|---|
| Throughput | `benchmark.py throughput --repeats 3 --batch-sizes 16 64 128` | `0cc0ed6` | Kafka, Qdrant | `benchmark_throughput.*` |
| Latency by arrival rate | `benchmark.py latency --rates 2 5 10 20 40 --events 300` | `0cc0ed6` | Kafka, Qdrant | `benchmark_latency*` |
| Crash tests | `fault_tolerance.py` | `0cc0ed6` | native Kafka, Qdrant | `fault_*` |
| Kafka keys, 3 indexers | `exp4_live.py --instances 3` | `0cc0ed6` | Kafka, Qdrant | `exp4_live*` |
| Kafka keys, offline, saved weeks | `exp4_partition_balance.py --weeks` | main | nothing | `exp4_partition_balance_weeks.*` |
| Kafka keys, offline, sample | `exp4_partition_balance.py data/samples/nws_alerts_sample.jsonl` | main | nothing | `exp4_partition_balance.*` |
| Alerts in force vs. the official NWS list | `check_live_alerts.py 20261222T233039Z` (and `20261223T183520Z`, `20261224T192005Z`) | main | nothing | `live_alerts_*` |
| Search and ranking | `run_search_experiments.py embed`, then `tune`, then `test` | `487f300` | nothing | `search_*` |
| LLM comparison, from the saved answers | `run_llm_experiment.py summary` | `b965543` | nothing | `llm/summary.json` |
| Freshness, test alerts | `freshness_canary.py canary --probes 10 --place houston --backend extractive --seed 42` | main | running pipeline | `freshness_canary.*` |
| Freshness, age of the evidence | `freshness_canary.py aoi --source qdrant --seed 42` | `88f3b9b` | running pipeline | `freshness_aoi.*` |
| Figures | `plot_results.py` and `plot_freshness.py` | main | nothing | `figures/` |

Why older commits:

- **Benchmarks (`0cc0ed6`):** they replay every file in `data/samples/`. There were 708 events
  then; there are 810 now, so a run on main gives different numbers.
- **Search (`487f300`):** the questions and the code were frozen before the test
  (`eval/FREEZE.json`). `tune` and `test` stop if one of these files has changed, and the
  retriever has changed since. The check compares bytes, so Git must not convert line endings.
- **Age of the evidence (`88f3b9b`):** the nearest nowcast is now always included, which changes
  this measure. Both freshness tests also use live data, so the numbers vary from run to run.
- **LLM (`b965543`):** the model now receives more context than during the comparison. New answers
  need `ANTHROPIC_API_KEY` and Ollama; the judge needs `requirements-eval.txt`.

`git worktree` opens an older commit in a second folder, without touching the current one. For
the search test, from the repository root:

```powershell
git -c core.autocrlf=false worktree add --detach ..\weather-rag-search 487f300
$py = (Resolve-Path .venv\Scripts\python.exe).Path
cd ..\weather-rag-search
$env:PYTHONPATH = "src"
& $py scripts\run_search_experiments.py embed
& $py scripts\run_search_experiments.py tune
& $py scripts\run_search_experiments.py test
Remove-Item Env:PYTHONPATH
```

The benchmarks and the crash tests drive the real pipeline (Kafka + Qdrant server +
`python -m weather_rag index` as a subprocess), always from empty topics and an empty collection.
The numbers are discussed in `report/performance_results.md` and `report/data_freshness_demo.md`.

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
| Florida DOT, WZDx v4 | `https://api.depot.fdot.gov/wzdx-latest` | none | road closures and work zones in Florida |
| IEM archive | `https://mtarchive.geol.iastate.edu/YYYY/MM/DD/text/cap/` | none | past NWS alerts, hour by hour (`scripts/fetch_iem_storm.py`) |

NWS alerts cover the **United States** only, which defines the scope of the system. Road closures
cover **Florida** only: there is no single open feed for the whole country.

## Metrics

The indexer logs, per event, to `data/metrics/indexing.jsonl`: `event_time`, `ingest_time`,
`produced_at`, `consumed_at`, `indexed_at`, and the derived latencies:

- `source_delay_s`: event issued → fetched by our producer (bounded by the API and the poll interval)
- `kafka_lat_s`: produced → consumed
- `pipeline_lat_s`: fetched → searchable in Qdrant (our system)
- `e2e_lat_s`: event → indexed ("event to indexed" in the brief)

`ask` logs `retrieve_ms`, `generate_ms`, `total_ms` and the age of the retrieved evidence
(freshness) to `data/metrics/queries.jsonl`.

Main results (details, hardware and limits in `report/`):

| Question | Measured |
|---|---|
| Producer throughput | about 28,800 events/s |
| Indexing throughput, one indexer | about 16 events/s; 98% of the time is embedding on the CPU |
| Kafka to searchable, 2 events/s | median 0.4 s, p99 0.8 s |
| Test alert, Kafka to answer (no LLM) | median 0.6 s, p95 0.8 s, 10 of 10 found |
| Crash tests (indexer killed, crash before commit, broker killed) | 0 events lost, 0 duplicated |
| Alerts in force vs. the official NWS list | same 947 alerts on 22 December, same 901 on 23 December, same 793 on 24 December |
| Ranking, nDCG@5 on 60 test questions | 0.82 for the first version, 0.96 for similarity only with the ended-alert filter |
| Claude Haiku 5.5 vs. Qwen3 8B, faithfulness | 0.79 vs. 0.70; median answer time 2.4 s vs. 10.2 s |
| Claude Haiku 5.5 with the current context, answer time | median 8.6 s, from 6.6 to 10.3 s (10 answers: 5 places, 2 each, `results/live_answers_20261224.json`) |

The 0.96 is the mean of the two `method/meaning` runs in `results/search_test.json` (0.99 with
official words, 0.92 with everyday words). The "final system" row in that file (0.95) also uses
keywords, which the shipped retriever does not. The LLM scores were measured before the model
received whole alerts and nearby events.

Live NWS traffic is about one new alert version per minute on average (11,979 in the saved week),
so one indexer has a large margin.

## Limits and next steps

- One Kafka broker: while it is down, nothing is produced or consumed. Next: three brokers.
- Embedding on the CPU limits one indexer to about 16 events/s. Next: indexers on separate machines.
- Road closures cover Florida only. Next: other state WZDx feeds.
- The LLM comparison should be run again with the current context.
- Only one embedding model was evaluated.
