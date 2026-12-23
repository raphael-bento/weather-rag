"""Fault-tolerance tests on the live pipeline: crash things, then check nothing is lost or duplicated.

Needs the local Kafka started by scripts/kafka_local.sh (the broker scenario kills and restarts
it with that script) and a Qdrant server (scripts/qdrant_local.sh or docker compose).

Scenarios (each from empty topics and an empty collection):
  indexer-kill     backlog of all sample events; the indexer is killed with SIGKILL at a
                   random moment (seeded), stays down, then restarts and catches up.
  indexer-crash-before-commit
                   the indexer exits right after a batch is written to Qdrant but before
                   its offsets are committed (fault injection), the worst case for at-least-once:
                   the batch is consumed and written twice.
  broker-kill      events arrive at a fixed rate while the indexer runs; the Kafka broker is
                   killed with SIGKILL, stays down, then restarts.

Checks after each scenario:
  * no loss: every expected Qdrant point (uuid5(event_id#chunk)) exists, and the producer
    had no failed deliveries;
  * no duplicates: Qdrant holds exactly the expected number of points, and Kafka holds
    exactly one message per event (idempotent producer, broker-side retries de-duplicated);
  * recovery: consumer lag over time (results/fault_<scenario>_lag.csv), time to lag 0.

    python scripts/fault_tolerance.py --scenarios indexer-kill indexer-crash-before-commit broker-kill
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from confluent_kafka import Consumer, KafkaException, TopicPartition

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import RESULTS, ROOT, SAMPLES, hardware, indexed_records, produce, reset_pipeline  # noqa: E402

from weather_rag.chunking import chunk_event  # noqa: E402
from weather_rag.config import settings  # noqa: E402
from weather_rag.embeddings import get_embedder  # noqa: E402
from weather_rag.producers import load_recordings, prepare_for_replay  # noqa: E402
from weather_rag.schema import utcnow  # noqa: E402
from weather_rag.vector_store import VectorStore, point_id  # noqa: E402

KAFKA_SH = ROOT / "scripts" / "kafka_local.sh"
SESSION_TIMEOUT_MS = [settings.consumer_session_timeout_ms]   # set from --session-timeout-ms
DATA_TOPICS = [settings.topic_alerts, settings.topic_nowcast]


# --- helpers ------------------------------------------------------------------------

def expected_points(suffix: str, limit: int | None) -> list[str]:
    ids = []
    for ev in load_recordings(SAMPLES)[:limit]:
        ev = prepare_for_replay(ev, utcnow(), id_suffix=suffix)
        ids += [point_id(ev.event_id, i) for i in range(len(chunk_event(ev)))]
    return ids


def kafka_message_count() -> int:
    """Messages stored in the data topics (high - low watermark summed over partitions)."""
    c = Consumer({"bootstrap.servers": settings.kafka_bootstrap, "group.id": "fault-check"})
    try:
        total = 0
        for topic in DATA_TOPICS:
            for p in c.list_topics(topic, timeout=10).topics[topic].partitions:
                lo, hi = c.get_watermark_offsets(TopicPartition(topic, p), timeout=10)
                total += hi - lo
        return total
    finally:
        c.close()


class LagMonitor(threading.Thread):
    """Samples the indexer group's lag (end offset - committed offset) every `period` s."""

    def __init__(self, group: str, period: float = 0.5):
        super().__init__(daemon=True)
        self.group, self.period = group, period
        self.rows: list[dict] = []
        self.marks: list[tuple[float, str]] = []
        self.t0 = time.monotonic()
        self._halt = threading.Event()

    def mark(self, label: str) -> None:
        self.marks.append((round(time.monotonic() - self.t0, 2), label))
        print(f"  t={self.marks[-1][0]:6.1f}s  {label}", flush=True)

    def run(self) -> None:
        # A consumer that never subscribes only *reads* the group's committed offsets.
        c = Consumer({"bootstrap.servers": settings.kafka_bootstrap, "group.id": self.group,
                      "enable.auto.commit": False, "socket.timeout.ms": 2000})
        tps = [TopicPartition(t, p) for t in DATA_TOPICS for p in range(settings.topic_partitions)]
        while not self._halt.is_set():
            row = {"t_s": round(time.monotonic() - self.t0, 2)}
            try:
                committed = c.committed(tps, timeout=2)
                lag = {}
                for tp in committed:
                    _, hi = c.get_watermark_offsets(TopicPartition(tp.topic, tp.partition), timeout=2)
                    lag[f"{tp.topic.split('.')[-1]}_p{tp.partition}"] = hi - max(tp.offset, 0)
                row.update(lag_total=sum(lag.values()), broker_up=1, **lag)
            except KafkaException:
                row.update(lag_total=None, broker_up=0)
            self.rows.append(row)
            self._halt.wait(self.period)
        c.close()

    def stop(self) -> None:
        self._halt.set()
        self.join(10)

    def save(self, name: str, path: Path | None = None) -> None:
        keys = list(dict.fromkeys(k for r in self.rows for k in r))
        with (path or RESULTS / f"fault_{name}_lag.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)


def start_indexer(group: str, log_name: str, env_extra: dict | None = None,
                  idle_exit_s: float = 60) -> subprocess.Popen:
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "logs" / f"{log_name}.log"
    f = log_path.open("w", encoding="utf-8")
    env = {**os.environ, "KAFKA_SESSION_TIMEOUT_MS": str(SESSION_TIMEOUT_MS[0]), **(env_extra or {})}
    proc = subprocess.Popen([sys.executable, "-m", "weather_rag", "index", "--group", group,
                             "--idle-exit", str(idle_exit_s)], cwd=ROOT, env=env,
                            stdout=f, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 180
    while "indexer started" not in log_path.read_text(encoding="utf-8"):
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(f"indexer failed to start, see {log_path}")
        time.sleep(0.2)
    return proc


def kafka_sh(cmd: str) -> str:
    out = subprocess.run([str(KAFKA_SH), cmd], capture_output=True, text=True, timeout=180)
    if out.returncode:
        raise RuntimeError(out.stdout + out.stderr)
    return out.stdout.strip()


def resume_delay(mon: LagMonitor, after_label: str) -> float | None:
    """Time from restart until the lag first goes down (the new indexer got partitions)."""
    t_after = next(t for t, label in mon.marks if label == after_label)
    rows = [r for r in mon.rows if r["t_s"] >= t_after and r.get("lag_total") is not None]
    if not rows:
        return None
    for r in rows:
        if r["lag_total"] < rows[0]["lag_total"]:
            return round(r["t_s"] - t_after, 2)
    return None


def time_to_zero(mon: LagMonitor, after_label: str) -> float | None:
    t_after = next(t for t, label in mon.marks if label == after_label)
    for r in mon.rows:
        if r["t_s"] >= t_after and r.get("lag_total") == 0:
            return round(r["t_s"] - t_after, 2)
    return None


def verify(run: str, suffix: str, limit: int | None, prod: dict) -> dict:
    store = VectorStore()
    expected = expected_points(suffix, limit)
    found = {str(p.id) for i in range(0, len(expected), 256)
             for p in store.c.retrieve(store.name, ids=expected[i:i + 256], with_payload=False)}
    recs = indexed_records(suffix)
    per_event = Counter(r["event_id"] for r in recs)
    n_events = len(load_recordings(SAMPLES)[:limit])
    return {
        "events_sent": n_events,
        "producer_delivered": prod["events"],
        "producer_failed": prod["failed"],
        "kafka_messages": kafka_message_count(),
        "expected_points": len(expected),
        "missing_points": len(set(expected) - found),
        "points_in_qdrant": store.count(),
        "events_indexed_once_or_more": len(per_event),
        "events_processed_twice": sum(1 for n in per_event.values() if n > 1),
        "no_loss": prod["failed"] == 0 and not (set(expected) - found) and len(per_event) == n_events,
        "no_duplicates": store.count() == len(expected) and kafka_message_count() == n_events,
    }


# --- scenarios -----------------------------------------------------------------------

def indexer_kill(args, rng: random.Random) -> dict:
    run = f"ft-ikill-{int(time.time())}"
    suffix = f"-{run}"
    prod = produce(suffix)                                   # full backlog first
    mon = LagMonitor(run)
    mon.start()
    proc = start_indexer(run, f"{run}-1")
    mon.mark("indexer started")
    kill_after = round(rng.uniform(8, 20), 2)
    time.sleep(kill_after)
    proc.kill()
    proc.wait()
    mon.mark("indexer killed (SIGKILL)")
    time.sleep(args.down_s)
    proc = start_indexer(run, f"{run}-2")
    mon.mark("indexer restarted")
    proc.wait(timeout=1800)
    mon.mark("indexer exited (idle)")
    mon.stop()
    mon.save(f"indexer-kill-st{SESSION_TIMEOUT_MS[0]}")
    return {"run": run, "kill_after_s": kill_after, "down_s": args.down_s,
            "session_timeout_ms": SESSION_TIMEOUT_MS[0],
            "resume_after_restart_s": resume_delay(mon, "indexer restarted"),
            "catch_up_after_restart_s": time_to_zero(mon, "indexer restarted"),
            "max_lag": max((r["lag_total"] or 0) for r in mon.rows), "marks": mon.marks,
            **verify(run, suffix, None, prod)}


def indexer_crash_before_commit(args, rng: random.Random) -> dict:
    run = f"ft-icrash-{int(time.time())}"
    suffix = f"-{run}"
    prod = produce(suffix)
    mon = LagMonitor(run)
    mon.start()
    proc = start_indexer(run, f"{run}-1", {"INDEXER_FAULT_AFTER_UPSERT_BATCH": str(args.crash_batch)})
    mon.mark("indexer started (crash injected)")
    code = proc.wait(timeout=600)
    mon.mark(f"indexer crashed (exit {code}) after upsert of batch {args.crash_batch}, before commit")
    # State at the crash: what Qdrant holds vs. what Kafka believes was processed.
    time.sleep(1.5)
    committed_events = mon.rows[-1]["lag_total"] is not None and prod["events"] - mon.rows[-1]["lag_total"]
    store = VectorStore()
    in_qdrant = {p.payload["event_id"] for p in store.c.scroll(store.name, limit=10_000,
                                                                 with_payload=["event_id"])[0]}
    at_crash = {"events_committed_in_kafka": committed_events, "events_in_qdrant": len(in_qdrant),
                "written_but_not_committed": len(in_qdrant) - committed_events}
    mon.mark(f"at crash: {at_crash}")
    time.sleep(args.down_s)
    proc = start_indexer(run, f"{run}-2")
    mon.mark("indexer restarted")
    proc.wait(timeout=1800)
    mon.mark("indexer exited (idle)")
    mon.stop()
    mon.save(f"indexer-crash-before-commit-st{SESSION_TIMEOUT_MS[0]}")
    return {"run": run, "crash_after_batch": args.crash_batch, "at_crash": at_crash, "exit_code": code, "down_s": args.down_s,
            "session_timeout_ms": SESSION_TIMEOUT_MS[0],
            "resume_after_restart_s": resume_delay(mon, "indexer restarted"),
            "catch_up_after_restart_s": time_to_zero(mon, "indexer restarted"),
            "max_lag": max((r["lag_total"] or 0) for r in mon.rows), "marks": mon.marks,
            **verify(run, suffix, None, prod)}


def broker_kill(args, rng: random.Random) -> dict:
    run = f"ft-bkill-{int(time.time())}"
    suffix = f"-{run}"
    mon = LagMonitor(run)
    mon.start()
    proc = start_indexer(run, f"{run}-1", idle_exit_s=args.down_s + 40)
    mon.mark("indexer started")
    time.sleep(3)
    result: dict = {}
    t = threading.Thread(target=lambda: result.update(
        produce(suffix, rate=args.rate, limit=args.broker_events)))
    t.start()
    mon.mark(f"producer started ({args.rate:g} events/s, {args.broker_events} events)")
    kill_after = round(rng.uniform(8, 15), 2)
    time.sleep(kill_after)
    mon.mark(kafka_sh("kill"))
    time.sleep(args.down_s)
    t_restart = time.monotonic()
    kafka_sh("start")
    mon.mark(f"broker restarted (up after {time.monotonic() - t_restart:.1f} s)")
    t.join()
    mon.mark("producer done (all acknowledged)")
    proc.wait(timeout=1800)
    mon.mark("indexer exited (idle)")
    mon.stop()
    mon.save("broker-kill")
    return {"run": run, "rate": args.rate, "kill_after_s": kill_after, "down_s": args.down_s,
            "lag_zero_after_restart_s": time_to_zero(mon, next(lb for _, lb in mon.marks if lb.startswith("broker restarted"))),
            "max_lag": max((r["lag_total"] or 0) for r in mon.rows), "marks": mon.marks,
            **verify(run, suffix, args.broker_events, result)}


SCENARIOS = {"indexer-kill": indexer_kill, "indexer-crash-before-commit": indexer_crash_before_commit,
             "broker-kill": broker_kill}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--down-s", type=float, default=15, help="how long the killed component stays down")
    ap.add_argument("--crash-batch", type=int, default=3)
    ap.add_argument("--rate", type=float, default=10, help="events/s in the broker scenario")
    ap.add_argument("--broker-events", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--session-timeout-ms", type=int, default=settings.consumer_session_timeout_ms,
                    help="consumer session.timeout.ms given to the indexers")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    SESSION_TIMEOUT_MS[0] = args.session_timeout_ms
    dim = get_embedder().dim
    out_path = RESULTS / "fault_tolerance.json"
    previous = json.loads(out_path.read_text()) if out_path.exists() else {}
    results = previous.get("scenarios", {})
    for name in args.scenarios:
        print(f"== {name}", flush=True)
        reset_pipeline(dim)
        res = SCENARIOS[name](args, rng)
        key = name if name == "broker-kill" else f"{name}@session{args.session_timeout_ms // 1000}s"
        results[key] = res
        print(json.dumps({k: v for k, v in res.items() if k != "marks"}, indent=1), flush=True)
    out = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": args.seed,
           "hardware": hardware(), "scenarios": results}
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("-> results/fault_tolerance.json, results/fault_*_lag.csv")


if __name__ == "__main__":
    main()
