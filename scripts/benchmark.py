"""Streaming pipeline benchmarks: throughput and latency percentiles.

Needs Kafka on KAFKA_BOOTSTRAP and a Qdrant server on QDRANT_URL (docker compose up -d,
or scripts/kafka_local.sh + scripts/qdrant_local.sh). Each run starts from empty topics
and an empty collection, replays the 708 sample events (data/samples) with a run-specific
id suffix, and runs the real indexer (`python -m weather_rag index`) as a subprocess.

    python scripts/benchmark.py throughput --repeats 3 --batch-sizes 16 64 128
        burst: all events produced at max rate, then indexed from the backlog
        -> producer events/s, indexer events/s, embed vs. upsert time share
    python scripts/benchmark.py latency --rates 2 5 10 20 40 --events 300
        steady state: the indexer is already running, events arrive at a fixed rate
        -> per-event latency p50/p95/p99: produce -> consumed (Kafka) and
           produce -> searchable in Qdrant (whole pipeline)

Results: results/benchmark_<mode>.json (summary + hardware), results/benchmark_<mode>.csv
(one row per run) and, for latency, results/benchmark_latency_events.csv (one row per event).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from confluent_kafka.admin import AdminClient

from weather_rag.config import settings
from weather_rag.embeddings import get_embedder
from weather_rag.kafka_io import EventProducer, ensure_topics
from weather_rag.producers import TOPIC_BY_SOURCE, load_recordings, prepare_for_replay
from weather_rag.schema import parse_iso, utcnow
from weather_rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOGS = RESULTS / "logs"
SAMPLES = sorted((ROOT / "data" / "samples").glob("*.jsonl"))
INDEXING_LOG = settings.metrics_dir / "indexing.jsonl"
TOPICS = [settings.topic_alerts, settings.topic_nowcast, settings.topic_dlq]
PCTS = (50, 95, 99)


# --- infrastructure ------------------------------------------------------------

def reset_pipeline(dim: int) -> None:
    """Empty topics (delete + recreate) and an empty Qdrant collection."""
    admin = AdminClient({"bootstrap.servers": settings.kafka_bootstrap})
    existing = [t for t in TOPICS if t in admin.list_topics(timeout=10).topics]
    if existing:
        for fut in admin.delete_topics(existing, operation_timeout=30).values():
            fut.result()
    for _ in range(120):                         # deletion is asynchronous
        ensure_topics()
        md = admin.list_topics(timeout=10).topics
        if all(t in md and len(md[t].partitions) == (1 if t == settings.topic_dlq else settings.topic_partitions)
               and not md[t].error for t in TOPICS):
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("topics were not recreated")
    VectorStore().ensure_collection(dim, recreate=True)


def start_indexer(group: str, batch_size: int, max_events: int, idle_exit_s: float) -> tuple[subprocess.Popen, Path]:
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{group}.log"
    f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "weather_rag", "index", "--group", group, "--batch-size", str(batch_size),
         "--max-events", str(max_events), "--idle-exit", str(idle_exit_s)],
        cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 180
    while "indexer started" not in log_path.read_text(encoding="utf-8"):
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(f"indexer failed to start, see {log_path}")
        time.sleep(0.2)
    return proc, log_path


def produce(suffix: str, rate: float | None = None, limit: int | None = None,
            key_strategy: str | None = None) -> dict:
    """Send the sample events (fresh copies) with `suffix` on their ids; rate=None = as fast as possible."""
    events = load_recordings(SAMPLES)[:limit]
    producer = EventProducer(key_strategy=key_strategy)
    # Warm-up outside the timed section: the idempotent producer must first obtain its
    # producer id, which right after topic re-creation waits for the coordinator to load.
    producer._p.produce(settings.topic_dlq, key=b"benchmark-warmup", value=b"{}")
    producer._p.flush(30)
    t0 = time.perf_counter()
    for i, ev in enumerate(events):
        if rate:
            wait = i / rate - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        producer.send(TOPIC_BY_SOURCE[ev.source], prepare_for_replay(ev, utcnow(), id_suffix=suffix))
    producer.flush(180)   # long enough to ride out a broker restart (fault tests)
    elapsed = time.perf_counter() - t0
    return {"events": producer.delivered, "failed": producer.failed, "seconds": round(elapsed, 3),
            "events_per_s": round(producer.delivered / elapsed, 1),
            "per_partition": {f"{t}[{p}]": n for (t, p), n in sorted(producer.per_partition.items())}}


def indexed_records(suffix: str) -> list[dict]:
    with INDEXING_LOG.open(encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["event_id"].endswith(suffix)]


def pct(values, prefix: str) -> dict:
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if not a.size:
        return {}
    out = {f"{prefix}_p{p}": round(float(np.percentile(a, p)), 3) for p in PCTS}
    out[f"{prefix}_mean"] = round(float(a.mean()), 3)
    out[f"{prefix}_max"] = round(float(a.max()), 3)
    return out


def hardware() -> dict:
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    try:
        qdrant = requests.get(settings.qdrant_url, timeout=5).json().get("version")
    except (requests.RequestException, ValueError):
        qdrant = None
    mem = sysctl("hw.memsize")
    return {"machine": platform.machine(), "os": platform.platform(), "cpu": sysctl("machdep.cpu.brand_string"),
            "cores": sysctl("hw.ncpu"), "ram_gb": round(int(mem) / 2**30) if mem else None,
            "python": platform.python_version(), "qdrant": qdrant, "embed_model": settings.embed_model,
            "partitions": settings.topic_partitions, "key_strategy": settings.partition_key_strategy}


def save(mode: str, rows: list[dict], extra: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    out = {"mode": mode, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "hardware": hardware(), "samples": [p.name for p in SAMPLES], **extra, "runs": rows}
    (RESULTS / f"benchmark_{mode}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (RESULTS / f"benchmark_{mode}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"-> results/benchmark_{mode}.json, .csv")


# --- experiments ------------------------------------------------------------------

def run_throughput(args, dim: int) -> None:
    rows = []
    for batch in args.batch_sizes:
        for rep in range(args.repeats):
            run = f"tp-b{batch}-r{rep}-{int(time.time())}"
            reset_pipeline(dim)
            prod = produce(f"-{run}")
            proc, log_path = start_indexer(run, batch, prod["events"], idle_exit_s=20)
            proc.wait(timeout=1800)
            recs = indexed_records(f"-{run}")
            first = min(parse_iso(r["consumed_at"]) for r in recs)
            last = max(parse_iso(r["indexed_at"]) for r in recs)
            span = (last - first).total_seconds()
            batches = {(r["consumed_at"], r["batch_embed_ms"], r["batch_upsert_ms"]) for r in recs}
            embed_s = sum(b[1] for b in batches) / 1000
            upsert_s = sum(b[2] for b in batches) / 1000
            points = VectorStore().count()
            row = {"run": run, "batch_size": batch, "repeat": rep,
                   "produced": prod["events"], "produce_events_per_s": prod["events_per_s"],
                   "indexed": len(recs), "points_in_qdrant": points,
                   "index_seconds": round(span, 2), "index_events_per_s": round(len(recs) / span, 2),
                   "embed_share": round(embed_s / span, 3), "upsert_share": round(upsert_s / span, 3)}
            rows.append(row)
            print(json.dumps(row))
    summary = {}
    for batch in args.batch_sizes:
        sel = [r for r in rows if r["batch_size"] == batch]
        summary[str(batch)] = {k: {"mean": round(float(np.mean([r[k] for r in sel])), 2),
                                   "std": round(float(np.std([r[k] for r in sel])), 2)}
                               for k in ("produce_events_per_s", "index_events_per_s")}
    save("throughput", rows, {"repeats": args.repeats, "summary": summary})


def run_latency(args, dim: int) -> None:
    rows, per_event = [], []
    for rate in args.rates:
        run = f"lat-{rate:g}eps-{int(time.time())}"
        reset_pipeline(dim)
        n = args.warmup + args.events
        proc, log_path = start_indexer(run, args.batch_size, n, idle_exit_s=30)
        time.sleep(3)                                   # let the consumer join its group
        prod = produce(f"-{run}", rate=rate, limit=n)
        proc.wait(timeout=1800)
        recs = sorted(indexed_records(f"-{run}"), key=lambda r: r["ingest_time"])[args.warmup:]
        for r in recs:
            r["index_stage_s"] = round((parse_iso(r["indexed_at"]) - parse_iso(r["consumed_at"])).total_seconds(), 3)
            per_event.append({"rate": rate, "event_id": r["event_id"], "source": r["source"],
                              "kafka_lat_s": r["kafka_lat_s"], "index_stage_s": r["index_stage_s"],
                              "pipeline_lat_s": r["pipeline_lat_s"], "batch_events": r["batch_events"]})
        row = {"run": run, "target_rate": rate, "achieved_rate": prod["events_per_s"], "measured_events": len(recs),
               **pct([r["kafka_lat_s"] for r in recs], "kafka"),
               **pct([r["index_stage_s"] for r in recs], "index"),
               **pct([r["pipeline_lat_s"] for r in recs], "pipeline"),
               "mean_batch_events": round(float(np.mean([r["batch_events"] for r in recs])), 1)}
        rows.append(row)
        print(json.dumps(row))
    save("latency", rows, {"warmup_events": args.warmup, "batch_size": args.batch_size})
    with (RESULTS / "benchmark_latency_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_event[0]))
        w.writeheader()
        w.writerows(per_event)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("throughput")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[64])
    p = sub.add_parser("latency")
    p.add_argument("--rates", type=float, nargs="+", default=[2, 5, 10, 20, 40])
    p.add_argument("--events", type=int, default=300, help="measured events per rate")
    p.add_argument("--warmup", type=int, default=20, help="first events excluded (ONNX warm-up)")
    p.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    dim = get_embedder().dim
    {"throughput": run_throughput, "latency": run_latency}[args.mode](args, dim)


if __name__ == "__main__":
    main()
