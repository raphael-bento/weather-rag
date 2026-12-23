"""Compare the alerts our filter treats as live with the official NWS active list.

    python scripts/check_live_alerts.py 20261222T233039Z

Indexes a saved week of alerts with the real parsing, supersession and filter code
(embedded Qdrant, constant vectors) and writes results/live_alerts_<stamp>.json.
Alerts sent or replaced in the last 2 minutes are left out of the comparison, and
"ended" notices (urgency Past) are left out of the official list.
"""
import argparse
import gzip
import hashlib
import json
import random
import warnings
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from qdrant_client import QdrantClient, models

from weather_rag.retriever import build_filter
from weather_rag.schema import parse_iso
from weather_rag.sources import nws
from weather_rag.vector_store import VectorStore, point_id

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = ROOT / "data/samples/nws_snapshots"


def load(kind, stamp):
    path = SNAPSHOTS / f"nws_{kind}_{stamp}.jsonl.gz"
    manifest = json.loads((SNAPSHOTS / f"manifest_{stamp}.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][path.name]["sha256"]:
        raise SystemExit(f"{path.name} does not match its manifest")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def office_groups(features, n=16):
    """Split by weather office: alerts only ever replace alerts of their own office."""
    group = {f["properties"]["id"]: zlib.crc32(f["properties"]["senderName"].encode()) % n for f in features}
    for f in features:
        for r in nws.replaced_ids(f["properties"]):
            if group.get(r, group[f["properties"]["id"]]) != group[f["properties"]["id"]]:
                raise SystemExit(f"{f['properties']['id']} replaces an alert of another office")
    return [[f for f in features if group[f["properties"]["id"]] == i] for i in range(n)]


def build_store(features, order, batch=64):
    features = sorted(features, key=lambda f: parse_iso(f["properties"]["sent"]))
    if order == "shuffled":
        random.Random(42).shuffle(features)
    store = VectorStore(QdrantClient(":memory:"), "live_check")
    store.ensure_collection(2)
    for i in range(0, len(features), batch):
        events = [nws.feature_to_event(f, parse_iso(f["properties"]["sent"])) for f in features[i:i + batch]]
        store.upsert([models.PointStruct(id=point_id(e.event_id, 0), vector=[1.0, 0.0],
                                         payload=store.build_payload(e, e.title, 0, 1, e.ingest_time)) for e in events])
        store.apply_supersession(events)
    return store


def live_ids(stores, now):
    flt = build_filter(now, 60, None, None, None, 40, clock_skew_s=0)
    return {p.payload["alert_id"] for s in stores
            for p in s.c.scroll(s.name, scroll_filter=flt, limit=100_000, with_payload=["alert_id"])[0]}


def reference_live_ids(features, now):
    """The same rules written directly on the raw messages."""
    sent = [f["properties"] for f in features if parse_iso(f["properties"]["sent"]) <= now]
    replaced = set()
    for p in sent:
        replaced.update(r["identifier"] for r in p["references"])
        for entry in p["parameters"].get("expiredReferences", []):
            replaced.update(item.split(",")[1] for item in entry.split())
    return {p["id"] for p in sent if p["urgency"] != "Past" and p["id"] not in replaced
            and parse_iso(p["ends"] or p["expires"]) >= now}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stamp")
    ap.add_argument("--order", choices=("sent", "shuffled"), default="sent")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="Payload indexes")
    history = load("history", args.stamp)
    active = {f["properties"]["id"]: f["properties"] for f in load("active", args.stamp)}
    now = datetime.strptime(args.stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    stores = [build_store(g, args.order) for g in office_groups(history) if g]

    kept, official = live_ids(stores, now), {i for i, p in active.items() if p["urgency"] != "Past"}
    cut = now - timedelta(minutes=2)
    too_new = {f["properties"]["id"] for f in history if parse_iso(f["properties"]["sent"]) > cut}
    too_new |= {i for i, p in active.items() if parse_iso(p["sent"]) > cut}
    too_new |= {r for f in history if parse_iso(f["properties"]["sent"]) > cut for r in nws.replaced_ids(f["properties"])}
    k, o = kept - too_new, official - too_new
    past = {}
    for days in (1, 2, 3, 4):
        t = now.replace(hour=12, minute=0, second=0) - timedelta(days=days)
        ours, ref = live_ids(stores, t), reference_live_ids(history, t)
        past[t.isoformat()] = {"live": len(ours), "different_from_reference": len(ours ^ ref)}
    result = {
        "stamp": args.stamp, "order": args.order, "alerts": len(history), "official": len(active),
        "raw": {"kept": len(kept), "not_official": len(kept - active.keys()), "missed": len(active.keys() - kept)},
        "compared": {"kept": len(k), "official": len(o), "not_official": len(k - o), "missed": len(o - k),
                     "not_official_pct": round(100 * len(k - o) / len(k), 2),
                     "missed_pct": round(100 * len(o - k) / len(o), 2),
                     "not_official_ids": sorted(k - o), "missed_ids": sorted(o - k)},
        "different_from_reference_now": len(kept ^ reference_live_ids(history, now)), "past_times": past,
    }
    suffix = "" if args.order == "sent" else f"_{args.order}"
    (ROOT / f"results/live_alerts_{args.stamp}{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
