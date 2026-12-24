"""Command line entry point: `python -m weather_rag <command>`.

    init             create Kafka topics and the Qdrant collection
    produce-alerts   NWS alerts  -> Kafka (live)
    produce-nowcast  Open-Meteo  -> Kafka (live)
    replay FILES     recorded JSONL -> Kafka (reproducible runs, benchmarks)
    index            Kafka -> chunk -> embed -> Qdrant (continuous)
    ask "QUESTION"   retrieve + generate an answer
    status           points in the index, newest event, per-source counts
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

from .config import load_locations, settings


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "urllib3", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_init(args) -> None:
    from .embeddings import get_embedder
    from .kafka_io import ensure_topics, wait_for_kafka
    from .vector_store import VectorStore

    if not args.skip_kafka:
        wait_for_kafka()
        ensure_topics()
    VectorStore().ensure_collection(get_embedder().dim, recreate=args.reset)
    print("ready: topics", settings.topic_alerts, settings.topic_nowcast, settings.topic_dlq,
          "| collection", settings.qdrant_collection)


def cmd_produce_alerts(args) -> None:
    from .producers import run_alerts
    run_alerts(once=args.once, record=not args.no_record, resend_active=args.resend_active)


def cmd_produce_nowcast(args) -> None:
    from .producers import run_nowcast
    run_nowcast(once=args.once, record=not args.no_record)


def cmd_produce_roads(args) -> None:
    from .producers import run_roads
    run_roads(once=args.once, record=not args.no_record, url=args.url)


def cmd_replay(args) -> None:
    from .producers import replay
    paths = [Path(p) for p in args.files]
    stats = replay(paths, speed=args.speed, retime=not args.no_retime, id_suffix=args.id_suffix, limit=args.limit,
                   key_strategy=args.partition_key)
    print(json.dumps(stats))


def cmd_index(args) -> None:
    from .indexer import run
    run(batch_size=args.batch_size, group_id=args.group, from_beginning=not args.latest,
        max_events=args.max_events, idle_exit_s=args.idle_exit)


def _resolve_place(args) -> tuple[float | None, float | None, str | None]:
    if args.place:
        locs = {l.id: l for l in load_locations()}
        if args.place not in locs:
            sys.exit(f"unknown place {args.place!r}; known: {', '.join(locs)}")
        l = locs[args.place]
        return l.lat, l.lon, l.name
    if args.lat is not None and args.lon is not None:
        return args.lat, args.lon, f"{args.lat:.3f}, {args.lon:.3f}"
    return None, None, None


def cmd_ask(args) -> None:
    from . import geo
    from .generator import generate
    from .metrics import MetricsLog
    from .retriever import RetrievalParams, Retriever
    from .schema import utcnow

    lat, lon, place = _resolve_place(args)
    prm = RetrievalParams(k=args.k, window_min=args.window)
    retriever = Retriever()
    now = utcnow()
    t0 = time.perf_counter()
    hits = retriever.retrieve(args.question, lat=lat, lon=lon, now=now, params=prm)
    retrieve_ms = (time.perf_counter() - t0) * 1000
    answer = generate(args.question, hits, now, place, backend=args.backend, tz=geo.time_zone(lat, lon))
    total_ms = (time.perf_counter() - t0) * 1000

    if args.show_context:
        print("=" * 80)
        for i, h in enumerate(hits, 1):
            print(f"[{i}] score={h.score:.3f} cos={h.cosine:.3f} rec={h.recency:.2f} sev={h.severity:.2f} "
                  f"age={h.age_s / 60:.1f} min | {h.title[:90]}")
        print("=" * 80)
    print(answer.text)
    ages = [h.age_s for h in hits]
    print(f"\n[{answer.backend}{' ' + answer.model if answer.model else ''} | {len(hits)} hits | "
          f"retrieve {retrieve_ms:.0f} ms | generate {answer.generate_ms:.0f} ms | total {total_ms:.0f} ms"
          + (f" | newest evidence {min(ages) / 60:.1f} min old" if ages else "") + "]")

    m = MetricsLog("queries")
    m.write({"time": now.isoformat(), "question": args.question, "place": place, "backend": answer.backend,
             "model": answer.model, "n_hits": len(hits), "retrieve_ms": round(retrieve_ms, 1),
             "generate_ms": round(answer.generate_ms, 1), "total_ms": round(total_ms, 1),
             "freshness_min_s": round(min(ages), 1) if ages else None,
             "freshness_mean_s": round(sum(ages) / len(ages), 1) if ages else None,
             "usage": answer.usage, "hit_event_ids": [h.event_id for h in hits]})
    m.close()


def cmd_status(args) -> None:
    from qdrant_client import models

    from .vector_store import VectorStore
    s = VectorStore()
    if not s.c.collection_exists(s.name):
        sys.exit("collection does not exist: run `python -m weather_rag init`")
    out = {"points": s.count()}
    for src in ("nws_alert", "openmeteo_nowcast", "road_event"):
        out[src] = s.c.count(s.name, exact=True, count_filter=models.Filter(must=[
            models.FieldCondition(key="source", match=models.MatchValue(value=src))])).count
    out["superseded"] = s.c.count(s.name, exact=True, count_filter=models.Filter(must=[
        models.FieldCondition(key="superseded", match=models.MatchValue(value=True))])).count
    newest = s.c.scroll(s.name, limit=1, with_payload=["event_time", "title"], order_by=models.OrderBy(
        key="event_time_ts", direction=models.Direction.DESC))[0]
    if newest:
        out["newest_event"] = newest[0].payload
    print(json.dumps(out, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m weather_rag", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="create Kafka topics and Qdrant collection")
    p.add_argument("--reset", action="store_true", help="drop and recreate the Qdrant collection")
    p.add_argument("--skip-kafka", action="store_true", help="only create the Qdrant collection")
    p.set_defaults(func=cmd_init)

    for name, fn, h in (("produce-alerts", cmd_produce_alerts, "poll NWS alerts into Kafka"),
                        ("produce-nowcast", cmd_produce_nowcast, "poll Open-Meteo nowcasts into Kafka"),
                        ("produce-roads", cmd_produce_roads, "poll WZDx road closures into Kafka")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--once", action="store_true", help="single poll then exit")
        p.add_argument("--no-record", action="store_true", help="do not write data/recordings/*.jsonl")
        if name == "produce-alerts":
            p.add_argument("--resend-active", action="store_true",
                           help="ignore data/state/nws_seen.json and publish every active alert again")
        if name == "produce-roads":
            from .sources.roads import FDOT_WZDX_URL
            p.add_argument("--url", default=FDOT_WZDX_URL, help="WZDx v4 GeoJSON feed URL")
        p.set_defaults(func=fn)

    p = sub.add_parser("replay", help="replay recorded events into Kafka")
    p.add_argument("files", nargs="+")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 10 = 10x, 0 = as fast as possible")
    p.add_argument("--no-retime", action="store_true", help="keep original timestamps")
    p.add_argument("--id-suffix", default="", help="append to event ids (index the same data again as new docs)")
    p.add_argument("--limit", type=int)
    p.add_argument("--partition-key", choices=["entity", "event_type"], default=None,
                   help="Kafka key strategy (default: PARTITION_KEY env, else entity); event_type = legacy, experiment 4")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("index", help="consume Kafka and index into Qdrant")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--group", default=None, help=f"consumer group (default {settings.indexer_group})")
    p.add_argument("--latest", action="store_true", help="new group starts at the end of the topics")
    p.add_argument("--max-events", type=int)
    p.add_argument("--idle-exit", type=float, help="exit after N seconds without messages")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--place", help="location id from config/locations.yaml")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--window", type=float, default=60.0, help="minutes of recent nowcasts/expired alerts to consider")
    p.add_argument("--k", type=int, default=settings.top_k)
    p.add_argument("--backend", choices=["anthropic", "ollama", "extractive"])
    p.add_argument("--show-context", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("status", help="index statistics")
    p.set_defaults(func=cmd_status)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    args = ap.parse_args(argv)
    _setup_logging(args.verbose)
    random.seed(settings.seed)
    args.func(args)
