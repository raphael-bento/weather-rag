"""Experiment 4, live part: does the Kafka key change how fast a group of indexers drains a burst?

For each key strategy (entity = VTEC/alert chain, event_type = the old key), from empty topics:
  1. produce the 708 sample events at full speed (one NWS poll arriving as a burst);
  2. start N indexers in one consumer group (each one is assigned some of the 6 partitions);
  3. sample the lag of every partition every 0.5 s until all indexers are idle.

Output: results/exp4_live.json (per strategy: messages per partition, events per indexer
instance, time for each partition to reach lag 0, total drain time) and
results/exp4_live_<strategy>_lag.csv. Needs Kafka + a Qdrant server (see benchmark.py).

    python scripts/exp4_live.py --instances 3 --repeats 2
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import RESULTS, ROOT, hardware, produce, reset_pipeline  # noqa: E402
from fault_tolerance import LagMonitor  # noqa: E402

from weather_rag.embeddings import get_embedder  # noqa: E402

IDLE_EXIT_S = 10


def run_once(strategy: str, instances: int, rep: int) -> dict:
    run = f"exp4-{strategy}-r{rep}-{int(time.time())}"
    prod = produce(f"-{run}", key_strategy=strategy)
    mon = LagMonitor(run)
    mon.start()
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    procs, logs = [], []
    for i in range(instances):
        log_path = RESULTS / "logs" / f"{run}-i{i}.log"
        logs.append(log_path)
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "weather_rag", "index", "--group", run, "--idle-exit", str(IDLE_EXIT_S)],
            cwd=ROOT, stdout=log_path.open("w"), stderr=subprocess.STDOUT))
    mon.mark(f"{instances} indexers launched")
    for p in procs:
        p.wait(timeout=1800)
    mon.stop()
    mon.save(run, RESULTS / f"exp4_live_{strategy}_r{rep}_lag.csv")

    # first sample where every partition has been assigned and committed, then time to lag 0
    t_start = mon.marks[0][0]
    part_cols = [k for k in mon.rows[-1] if re.search(r"_p\d+$", k)]
    drain = {}
    for col in part_cols:
        nonzero = [r["t_s"] for r in mon.rows if r.get(col)]
        drain[col] = round(max(nonzero) - t_start + mon.period, 1) if nonzero else 0.0
    per_instance = []
    for path in logs:
        m = re.search(r"indexer stopping: (\d+) events", path.read_text())
        per_instance.append(int(m.group(1)) if m else None)
    return {"run": run, "strategy": strategy, "instances": instances, "repeat": rep,
            "messages_per_partition": prod["per_partition"],
            "events_per_instance": sorted((n for n in per_instance if n is not None), reverse=True),
            "drain_s_per_partition": drain,
            "total_drain_s": max(drain.values()),
            "max_lag_per_partition": {c: max((r.get(c) or 0) for r in mon.rows) for c in part_cols}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    dim = get_embedder().dim
    runs = []
    for rep in range(args.repeats):
        for strategy in ("entity", "event_type"):
            reset_pipeline(dim)
            res = run_once(strategy, args.instances, rep)
            runs.append(res)
            print(json.dumps(res), flush=True)
    summary = {}
    for strategy in ("entity", "event_type"):
        sel = [r for r in runs if r["strategy"] == strategy]
        summary[strategy] = {
            "total_drain_s_mean": round(sum(r["total_drain_s"] for r in sel) / len(sel), 1),
            "busiest_instance_share_mean": round(sum(r["events_per_instance"][0] / sum(r["events_per_instance"])
                                                     for r in sel) / len(sel), 3)}
    out = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "hardware": hardware(),
           "instances": args.instances, "idle_exit_s": IDLE_EXIT_S, "summary": summary, "runs": runs}
    (RESULTS / "exp4_live.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("-> results/exp4_live.json")


if __name__ == "__main__":
    main()
