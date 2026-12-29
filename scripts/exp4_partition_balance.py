"""Experiment 4, offline part: how evenly does each key strategy spread alerts over partitions?

Replays the keys the producer would compute for a recording (no Kafka needed) and maps
them to partitions with Kafka's murmur2 partitioner, exactly as EventProducer does.

    python scripts/exp4_partition_balance.py data/samples/nws_alerts_sample.jsonl
    -> results/exp4_partition_balance.json and .csv

    python scripts/exp4_partition_balance.py --weeks
    -> results/exp4_partition_balance_weeks.json and .csv

The sample was recorded without VTEC codes, so its "entity" key is the id of the alert (or of
the version it replaces). `--weeks` uses the saved weeks of NWS alerts, which have the real
codes. Each week is measured alone; the weeks overlap.

The live part (consumer lag per partition while indexing) is measured with the
benchmark script on a running pipeline.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from weather_rag.partitioning import STRATEGIES, KeyResolver, partition_for
from weather_rag.producers import load_recordings
from weather_rag.sources.nws import feature_to_event

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WEEKS = ROOT / "data" / "samples" / "nws_snapshots"


def load_week(path: Path) -> list:
    """Alerts of a saved week, in the order they were sent, converted as the live producer does."""
    now = datetime.now(timezone.utc)   # only fills ingest_time, which the keys do not use
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [feature_to_event(json.loads(line), now) for line in f if line.strip()]


def balance(events, strategy: str, partitions: int) -> dict:
    resolver = KeyResolver(strategy)
    keys = [resolver.key(ev) for ev in events]
    counts = Counter(partition_for(k, partitions) for k in keys)
    per_partition = [counts.get(p, 0) for p in range(partitions)]
    total, mean = len(keys), len(keys) / partitions
    return {
        "strategy": strategy,
        "partitions": partitions,
        "messages": total,
        "distinct_keys": len(set(keys)),
        "per_partition": per_partition,
        "max_share": round(max(per_partition) / total, 3),
        "imbalance_max_over_mean": round(max(per_partition) / mean, 3),   # 1.0 = perfect balance
        "top_keys": Counter(keys).most_common(3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--weeks", action="store_true", help="use the saved weeks of NWS alerts, with their VTEC codes")
    ap.add_argument("--partitions", type=int, nargs="+", default=[3, 6, 12])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.weeks == bool(args.files):
        ap.error("give recordings, or --weeks")
    args.out = args.out or ("exp4_partition_balance_weeks" if args.weeks else "exp4_partition_balance")

    if args.weeks:
        args.files = [p.relative_to(ROOT).as_posix() for p in sorted(WEEKS.glob("nws_history_*.jsonl.gz"))]
        rows = []
        for f in args.files:
            events = load_week(ROOT / f)
            rows += [{"data": Path(f).name, **balance(events, s, n)} for n in args.partitions for s in STRATEGIES]
    else:
        events = [e for e in load_recordings(args.files) if e.source == "nws_alert"]
        rows = [balance(events, s, n) for n in args.partitions for s in STRATEGIES]

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.out}.json").write_text(json.dumps(
        {"inputs": [str(f) for f in args.files], "results": rows}, indent=2), encoding="utf-8")
    with (RESULTS / f"{args.out}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        week = ["data"] if args.weeks else []
        w.writerow(week + ["strategy", "partitions", "messages", "distinct_keys", "per_partition", "max_share",
                    "imbalance_max_over_mean"])
        for r in rows:
            w.writerow([r[c] for c in week] + [r["strategy"], r["partitions"], r["messages"], r["distinct_keys"],
                        " ".join(map(str, r["per_partition"])), r["max_share"], r["imbalance_max_over_mean"]])
    for r in rows:
        print(f"{r.get('data', '')} {r['strategy']:>10} | {r['partitions']:>2} partitions | {r['distinct_keys']:>3} keys | "
              f"per partition {r['per_partition']} | max share {r['max_share']:.1%} | "
              f"max/mean {r['imbalance_max_over_mean']}")


if __name__ == "__main__":
    main()
