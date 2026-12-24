"""Download a historical storm day from the IEM CAP archive into replayable JSONL.

Examples:
    python scripts/fetch_iem_storm.py --date 2026-12-01 --hours 0-5
    python scripts/fetch_iem_storm.py --date 2026-12-01 --out data/storms/iem_20261201.jsonl

The resulting JSONL file uses the exact `WeatherEvent` schema and can be replayed
into Kafka directly:
    python -m weather_rag replay data/storms/iem_20261201.jsonl --speed 20
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from weather_rag.sources.iem_cap import fetch_iem_day

ROOT = Path(__file__).resolve().parents[1]


def _parse_hours(spec: str) -> list[int]:
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        start, end = int(start_s), int(end_s)
        if not (0 <= start <= end <= 23):
            raise argparse.ArgumentTypeError("hours must be within 0..23")
        return list(range(start, end + 1))
    hours = [int(h) for h in spec.split(",") if h.strip()]
    if any(not (0 <= h <= 23) for h in hours):
        raise argparse.ArgumentTypeError("hours must be within 0..23")
    return hours


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="UTC date YYYY-MM-DD (e.g. 2026-12-01)")
    ap.add_argument("--hours", default="0-23", help="UTC hour range '0-23' or comma list '18,19,20'")
    ap.add_argument("--out", type=Path, default=None, help="output JSONL path (default data/storms/iem_YYYYMMDD.jsonl)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds to wait between hourly HTTP requests")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    hours = _parse_hours(args.hours)
    ymd = args.date.replace("-", "")
    out_path = args.out or (ROOT / "data" / "storms" / f"iem_{ymd}.jsonl")

    events = fetch_iem_day(args.date, hours=hours, out_path=out_path, delay_s=args.delay)

    by_event = Counter(e.attrs.get("event") or "Unknown" for e in events)
    by_sev = Counter(e.attrs.get("severity") or "Unknown" for e in events)
    by_type = Counter(e.attrs.get("message_type") or "Unknown" for e in events)
    summary = {
        "date": args.date,
        "hours": hours,
        "output": str(out_path),
        "total_events": len(events),
        "with_polygon": sum(1 for e in events if e.lat is not None),
        "with_references": sum(1 for e in events if e.attrs.get("references")),
        "message_types": dict(by_type),
        "severities": dict(by_sev),
        "top_events": dict(by_event.most_common(10)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
