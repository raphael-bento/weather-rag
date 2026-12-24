"""Freshness evaluation: Canary probe test and Age of Information (AoI) measurement.

Two modes matching the project evaluation plan (Member 3):

1. `canary` (live Kafka + Qdrant + running indexer):
   Injects N clearly labelled synthetic alerts (`TEST PROBE ...`) into Kafka for
   a target US location, then polls `Retriever.retrieve()` and `generate()` until
   the probe appears in top-k retrieval and is cited/mentioned in the answer.
   Measures:
     - `inject_to_retrieved_s`: time from Kafka produce to appearing in top-k hits
     - `inject_to_answer_s`: time from Kafka produce to appearing in the generated answer
     - `probe_rank`: 1-indexed rank of the probe when first retrieved
   Outputs: `results/freshness_canary.csv`, `results/freshness_canary.json`.

2. `aoi` (Age of Information):
   Runs a fixed set of location-scoped weather queries and measures the Age of
   Information of retrieved evidence (`newest_evidence_age_s`, `mean_evidence_age_s`,
   `p50`/`p95`), comparing recency-weighted retrieval (`w_rec=0.3`) against a
   cosine-only baseline (`w_rec=0.0`).
   Supports `--source qdrant` (live Qdrant) or `--source queries-log` (compute AoI
   statistics from `data/metrics/queries.jsonl`).
   Outputs: `results/freshness_aoi.csv`, `results/freshness_aoi.json`.

Examples:
    python scripts/freshness_canary.py canary --probes 10 --backend extractive --seed 42
    python scripts/freshness_canary.py aoi --source qdrant --seed 42
    python scripts/freshness_canary.py aoi --source queries-log
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from weather_rag.config import load_locations, settings
from weather_rag.schema import WeatherEvent, parse_iso, to_iso, utcnow

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile (0..100) without external dependencies."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "min": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 3),
        "min": round(min(values), 3),
        "p50": round(percentile(values, 50) or 0.0, 3),
        "p95": round(percentile(values, 95) or 0.0, 3),
        "p99": round(percentile(values, 99) or 0.0, 3),
        "max": round(max(values), 3),
    }


def build_canary_event(probe_idx: int, token: str, place_name: str, lat: float, lon: float,
                       zones: list[str], now: datetime | None = None) -> WeatherEvent:
    """Create a clearly labelled synthetic TEST PROBE alert for freshness measurement."""
    now = now or utcnow()
    valid_until = now + timedelta(minutes=30)
    title = f"TEST PROBE Flash Flood Warning [{token}] for {place_name}"
    text = (
        f"TEST PROBE — Flash Flood Warning (synthetic freshness canary {token}) — "
        f"severity Severe, urgency Immediate, certainty Observed.\n\n"
        f"Issued at {to_iso(now)} for {place_name}; valid until {to_iso(valid_until)}.\n\n"
        f"Synthetic test probe {token} reporting localized flash flooding near {place_name} "
        f"and temporary road closure on Main St. PRECAUTIONARY/PREPAREDNESS ACTIONS: "
        f"Move to higher ground immediately; do not drive through flooded roadways."
    )
    return WeatherEvent(
        event_id=f"nws:test-probe-{token}-{probe_idx}",
        source="nws_alert",
        event_time=to_iso(now),
        ingest_time=to_iso(now),
        title=title,
        text=text,
        valid_from=to_iso(now),
        valid_until=to_iso(valid_until),
        zones=list(zones),
        lat=lat,
        lon=lon,
        attrs={
            "alert_id": f"test-probe-{token}-{probe_idx}",
            "event": "Flash Flood Warning",
            "severity": "Severe",
            "urgency": "Immediate",
            "certainty": "Observed",
            "message_type": "Alert",
            "references": [],
            "area_desc": place_name,
            "sender": "TEST PROBE Canary Harness",
            "synthetic": True,
            "canary_token": token,
            "partition_key": f"canary-{token}",
        },
    )


def answer_mentions_probe(answer_text: str, token: str) -> bool:
    """Check whether the generated answer surfaces the canary probe token."""
    return token.lower() in (answer_text or "").lower()


def run_canary(probes: int, place_id: str, backend: str, timeout_s: float, poll_interval_s: float,
               inter_probe_s: float, seed: int, topic: str | None = None) -> dict[str, Any]:
    """Inject N synthetic canary probes into Kafka and time until retrieved & answered."""
    from weather_rag import geo
    from weather_rag.generator import generate
    from weather_rag.kafka_io import EventProducer
    from weather_rag.retriever import RetrievalParams, Retriever

    rng = random.Random(seed)
    locs = {l.id: l for l in load_locations()}
    if place_id not in locs:
        raise SystemExit(f"unknown place {place_id!r}; choose from {', '.join(locs)}")
    loc = locs[place_id]
    zones = geo.zones_for_point(loc.lat, loc.lon)

    producer = EventProducer()
    retriever = Retriever()
    target_topic = topic or settings.topic_alerts
    question = (
        f"What is the likelihood of a flash flood in {loc.name} in the next 30 minutes, "
        f"and what road closures or test probes are reported?"
    )

    rows: list[dict[str, Any]] = []
    for i in range(probes):
        token = f"CANARY-{seed}-{i:02d}-{rng.randint(1000, 9999)}"
        ev = build_canary_event(i, token, loc.name, loc.lat, loc.lon, zones, now=utcnow())

        t_inject = time.perf_counter()
        producer.send(target_topic, ev)
        producer.flush()

        retrieved_s: float | None = None
        answer_s: float | None = None
        probe_rank: int | None = None
        mentioned = False
        polls = 0
        deadline = t_inject + timeout_s

        while time.perf_counter() < deadline:
            polls += 1
            now = utcnow()
            hits = retriever.retrieve(question, lat=loc.lat, lon=loc.lon, zones=zones, now=now,
                                      params=RetrievalParams(k=8))
            hit_ids = [h.event_id for h in hits]
            if ev.event_id in hit_ids:
                if retrieved_s is None:
                    retrieved_s = time.perf_counter() - t_inject
                    probe_rank = hit_ids.index(ev.event_id) + 1
                ans = generate(question, hits, now, place=loc.name, backend=backend)
                mentioned = answer_mentions_probe(ans.text, token)
                if mentioned:
                    answer_s = time.perf_counter() - t_inject
                    break
            time.sleep(poll_interval_s)

        row = {
            "probe_idx": i,
            "token": token,
            "event_id": ev.event_id,
            "place": loc.name,
            "backend": backend,
            "found_in_retrieval": retrieved_s is not None,
            "mentioned_in_answer": mentioned,
            "probe_rank": probe_rank,
            "polls": polls,
            "inject_to_retrieved_s": round(retrieved_s, 3) if retrieved_s is not None else None,
            "inject_to_answer_s": round(answer_s, 3) if answer_s is not None else None,
        }
        rows.append(row)
        print(f"[probe {i + 1}/{probes}] token={token} retrieved={row['inject_to_retrieved_s']}s "
              f"answered={row['inject_to_answer_s']}s rank={probe_rank} ok={mentioned}")
        if inter_probe_s > 0 and i + 1 < probes:
            time.sleep(inter_probe_s)

    ret_vals = [r["inject_to_retrieved_s"] for r in rows if r["inject_to_retrieved_s"] is not None]
    ans_vals = [r["inject_to_answer_s"] for r in rows if r["inject_to_answer_s"] is not None]
    summary = {
        "mode": "canary",
        "synthetic": True,
        "timestamp_utc": to_iso(utcnow()),
        "seed": seed,
        "place": loc.name,
        "backend": backend,
        "probes": probes,
        "success_retrieval": len(ret_vals),
        "success_answer": len(ans_vals),
        "inject_to_retrieved_s": summarize(ret_vals),
        "inject_to_answer_s": summarize(ans_vals),
        "hardware": {"platform": platform.platform(), "python": platform.python_version()},
    }
    _write_outputs("freshness_canary", rows, summary)
    return summary


def run_aoi_qdrant(seed: int, k: int = 5) -> dict[str, Any]:
    """Measure Age of Information (newest & mean evidence age) in live Qdrant: recency vs cosine-only."""
    from weather_rag import geo
    from weather_rag.retriever import RetrievalParams, Retriever

    locs = load_locations()
    retriever = Retriever()
    question_templates = [
        "What severe weather alerts or flood risks are active right now?",
        "Is there a flash flood or heavy rain risk in the next 30 minutes?",
    ]
    configs = [
        ("recency_default", RetrievalParams(k=k, w_sem=0.6, w_rec=0.3, w_sev=0.1, half_life_min=30.0,
                                            nearby_alerts=0, nearby_nowcasts=0, nearby_roads=0)),
        ("cosine_only", RetrievalParams(k=k, w_sem=0.9, w_rec=0.0, w_sev=0.1, half_life_min=30.0,
                                            nearby_alerts=0, nearby_nowcasts=0, nearby_roads=0)),
    ]

    rows: list[dict[str, Any]] = []
    now = utcnow()
    for loc in locs:
        zones = geo.zones_for_point(loc.lat, loc.lon)
        for q_idx, question in enumerate(question_templates):
            for cfg_name, prm in configs:
                t0 = time.perf_counter()
                hits = retriever.retrieve(question, lat=loc.lat, lon=loc.lon, zones=zones, now=now, params=prm)
                ret_ms = (time.perf_counter() - t0) * 1000
                ages = [h.age_s for h in hits]
                rows.append({
                    "config": cfg_name,
                    "location_id": loc.id,
                    "location_name": loc.name,
                    "question_idx": q_idx,
                    "n_hits": len(hits),
                    "retrieve_ms": round(ret_ms, 2),
                    "newest_age_s": round(min(ages), 2) if ages else None,
                    "mean_age_s": round(sum(ages) / len(ages), 2) if ages else None,
                    "oldest_age_s": round(max(ages), 2) if ages else None,
                })

    by_cfg: dict[str, Any] = {}
    for cfg_name, _ in configs:
        sub = [r for r in rows if r["config"] == cfg_name]
        by_cfg[cfg_name] = {
            "queries": len(sub),
            "queries_with_hits": sum(1 for r in sub if r["n_hits"] > 0),
            "newest_age_s": summarize([r["newest_age_s"] for r in sub if r["newest_age_s"] is not None]),
            "mean_age_s": summarize([r["mean_age_s"] for r in sub if r["mean_age_s"] is not None]),
            "retrieve_ms": summarize([r["retrieve_ms"] for r in sub]),
        }

    summary = {
        "mode": "aoi_qdrant",
        "timestamp_utc": to_iso(utcnow()),
        "seed": seed,
        "k": k,
        "by_config": by_cfg,
        "hardware": {"platform": platform.platform(), "python": platform.python_version()},
    }
    _write_outputs("freshness_aoi", rows, summary)
    return summary


def run_aoi_from_log(log_path: Path) -> dict[str, Any]:
    """Compute Age of Information summary from an existing `data/metrics/queries.jsonl` log."""
    if not log_path.exists():
        raise SystemExit(f"queries log not found: {log_path}")
    rows = []
    with log_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rows.append({
                "time": rec.get("time"),
                "place": rec.get("place"),
                "backend": rec.get("backend"),
                "n_hits": rec.get("n_hits", 0),
                "retrieve_ms": rec.get("retrieve_ms"),
                "generate_ms": rec.get("generate_ms"),
                "newest_age_s": rec.get("freshness_min_s"),
                "mean_age_s": rec.get("freshness_mean_s"),
            })
    summary = {
        "mode": "aoi_queries_log",
        "source_log": str(log_path),
        "timestamp_utc": to_iso(utcnow()),
        "total_queries": len(rows),
        "newest_age_s": summarize([r["newest_age_s"] for r in rows if r["newest_age_s"] is not None]),
        "mean_age_s": summarize([r["mean_age_s"] for r in rows if r["mean_age_s"] is not None]),
        "retrieve_ms": summarize([r["retrieve_ms"] for r in rows if r["retrieve_ms"] is not None]),
        "generate_ms": summarize([r["generate_ms"] for r in rows if r["generate_ms"] is not None]),
    }
    _write_outputs("freshness_aoi", rows, summary)
    return summary


def _write_outputs(stem: str, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / f"{stem}.csv"
    json_path = RESULTS / f"{stem}.json"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {csv_path} and {json_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    pc = sub.add_parser("canary", help="inject synthetic TEST PROBE alerts and time until answered")
    pc.add_argument("--probes", type=int, default=10, help="number of canary probes to inject")
    pc.add_argument("--place", default="houston", help="target location id from config/locations.yaml")
    pc.add_argument("--backend", choices=["extractive", "anthropic"], default="extractive")
    pc.add_argument("--timeout", type=float, default=30.0, help="max seconds to wait per probe")
    pc.add_argument("--poll-interval", type=float, default=0.1, help="seconds between retrieval polls")
    pc.add_argument("--inter-probe", type=float, default=1.0, help="seconds to wait between probes")
    pc.add_argument("--seed", type=int, default=settings.seed)
    pc.add_argument("--topic", default=None, help="override Kafka topic (default weather.alerts)")

    pa = sub.add_parser("aoi", help="measure Age of Information (newest & mean evidence age)")
    pa.add_argument("--source", choices=["qdrant", "queries-log"], default="qdrant")
    pa.add_argument("--log", type=Path, default=settings.metrics_dir / "queries.jsonl")
    pa.add_argument("--k", type=int, default=5)
    pa.add_argument("--seed", type=int, default=settings.seed)

    args = ap.parse_args()
    if args.mode == "canary":
        summary = run_canary(args.probes, args.place, args.backend, args.timeout,
                             args.poll_interval, args.inter_probe, args.seed, args.topic)
    elif args.source == "qdrant":
        summary = run_aoi_qdrant(args.seed, k=args.k)
    else:
        summary = run_aoi_from_log(args.log)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
