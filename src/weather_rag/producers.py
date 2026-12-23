"""Producers: live API pollers and a replayer, all writing WeatherEvents to Kafka.

* `run_alerts`  polls NWS /alerts/active every NWS_POLL_SECONDS and publishes each
                new alert version to `weather.alerts`.
* `run_nowcast` polls Open-Meteo every NOWCAST_POLL_SECONDS for every watched
                location and publishes to `weather.nowcast`.
* `replay`      re-publishes recorded events (JSONL) at original pace, at a
                speed-up factor, or as fast as possible (throughput benchmarks).

Live producers also append every event they publish to data/recordings/*.jsonl,
so any live session can be replayed later, deterministically.
"""
from __future__ import annotations

import json
import logging
import signal
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

from . import geo
from .config import load_locations, settings
from .kafka_io import EventProducer
from .schema import WeatherEvent, parse_iso, to_iso, utcnow
from .sources import nws, openmeteo, roads

log = logging.getLogger(__name__)
TOPIC_BY_SOURCE = {
    "nws_alert": settings.topic_alerts,
    "openmeteo_nowcast": settings.topic_nowcast,
    "road_event": settings.topic_alerts,
}

_stop = False


def _install_sigint() -> None:
    def handler(signum, frame):
        global _stop
        _stop = True
        log.info("stopping after current iteration ...")
    signal.signal(signal.SIGINT, handler)


def _sleep(seconds: float) -> None:
    end = time.monotonic() + seconds
    while not _stop and time.monotonic() < end:
        time.sleep(min(0.5, end - time.monotonic()))


class Recorder:
    def __init__(self, name: str, enabled: bool = True):
        self.enabled = enabled
        settings.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.path = settings.recordings_dir / f"{name}_{utcnow():%Y%m%dT%H%M%S}.jsonl"
        self._f = self.path.open("a", encoding="utf-8") if enabled else None

    def write(self, ev: WeatherEvent) -> None:
        if self._f:
            self._f.write(ev.to_json().decode("utf-8") + "\n")
            self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()


def run_alerts(once: bool = False, record: bool = True) -> None:
    _install_sigint()
    client, producer, rec = nws.NWSAlertsClient(), EventProducer(), Recorder("nws_alerts", record)
    seen: set[str] = set()
    try:
        while not _stop:
            try:
                features, fetched = client.fetch()
                n = 0
                for ev in nws.new_events(features, fetched, seen):
                    producer.send(settings.topic_alerts, ev)
                    rec.write(ev)
                    n += 1
                producer.flush()
                log.info("NWS: %d active alerts in feed, %d new versions published (total seen %d)",
                         len(features), n, len(seen))
            except requests.RequestException as e:
                log.warning("NWS poll failed: %s (retrying next cycle)", e)
            if once:
                break
            _sleep(settings.nws_poll_seconds)
    finally:
        producer.flush()
        rec.close()


def run_nowcast(once: bool = False, record: bool = True) -> None:
    _install_sigint()
    locations = load_locations()
    zones = {loc.id: geo.zones_for_point(loc.lat, loc.lon) for loc in locations}
    producer, rec = EventProducer(), Recorder("openmeteo_nowcast", record)
    seen: set[str] = set()
    session = requests.Session()
    try:
        while not _stop:
            try:
                payloads = openmeteo.fetch(locations, session)
                fetched = utcnow()
                n = 0
                for loc, payload in zip(locations, payloads):
                    ev = openmeteo.to_event(loc, payload, zones[loc.id], fetched)
                    if ev.event_id in seen:   # same 15-min slot already published
                        continue
                    seen.add(ev.event_id)
                    producer.send(settings.topic_nowcast, ev)
                    rec.write(ev)
                    n += 1
                producer.flush()
                log.info("Open-Meteo: %d locations, %d new nowcasts published", len(payloads), n)
            except (requests.RequestException, KeyError, ValueError) as e:
                log.warning("Open-Meteo poll failed: %s (retrying next cycle)", e)
            if once:
                break
            _sleep(settings.nowcast_poll_seconds)
    finally:
        producer.flush()
        rec.close()


def run_roads(once: bool = False, record: bool = True, url: str = roads.FDOT_WZDX_URL,
              poll_seconds: float | None = None) -> None:
    """Poll a keyless WZDx road-closures feed and publish `road_event` messages to Kafka."""
    _install_sigint()
    client = roads.WZDxRoadsClient(url=url)
    producer, rec = EventProducer(), Recorder("roads_wzdx", record)
    seen: set[str] = set()
    interval = poll_seconds if poll_seconds is not None else settings.nowcast_poll_seconds
    try:
        while not _stop:
            try:
                features, fetched = client.fetch()
                n = 0
                for ev in roads.new_events(features, fetched, seen):
                    producer.send(TOPIC_BY_SOURCE["road_event"], ev)
                    rec.write(ev)
                    n += 1
                producer.flush()
                log.info("Roads WZDx: %d features in feed, %d new road events published (total seen %d)",
                         len(features), n, len(seen))
            except (requests.RequestException, KeyError, ValueError) as e:
                log.warning("Roads poll failed: %s (retrying next cycle)", e)
            if once:
                break
            _sleep(interval)
    finally:
        producer.flush()
        rec.close()


# --- replay -----------------------------------------------------------------

def load_recordings(paths: list[Path]) -> list[WeatherEvent]:
    events = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            events.extend(WeatherEvent.from_json(line) for line in f if line.strip())
    events.sort(key=lambda e: parse_iso(e.ingest_time))
    return events


def _shift(ev: WeatherEvent, delta: timedelta, id_suffix: str) -> WeatherEvent:
    def sh(s: str | None) -> str | None:
        return to_iso(parse_iso(s) + delta) if s else None
    ev.event_time, ev.valid_from, ev.valid_until = sh(ev.event_time), sh(ev.valid_from), sh(ev.valid_until)
    if id_suffix:
        ev.event_id += id_suffix
    return ev


def replay(paths: list[Path], speed: float = 1.0, retime: bool = True, id_suffix: str = "",
           limit: int | None = None, key_strategy: str | None = None) -> dict:
    """Publish recorded events.

    speed   1.0 = original inter-arrival times, 10 = ten times faster, 0 = as fast as possible.
    retime  shift every timestamp so the first event looks like it happened now
            (otherwise recency-weighted retrieval would treat replayed data as old).
    key_strategy  Kafka key, "entity" (default) or "event_type" (experiment 4).
    """
    _install_sigint()
    events = load_recordings(paths)[:limit]
    if not events:
        raise SystemExit("no events in recordings")
    producer = EventProducer(key_strategy=key_strategy)
    t0_rec = parse_iso(events[0].ingest_time)
    t0_wall = utcnow()
    delta = (t0_wall - t0_rec) if retime else timedelta(0)
    start = time.perf_counter()
    for ev in events:
        if _stop:
            break
        if speed > 0:
            due = (parse_iso(ev.ingest_time) - t0_rec).total_seconds() / speed
            wait = due - (time.perf_counter() - start)
            if wait > 0:
                _sleep(wait)
        ev = _shift(ev, delta, id_suffix)
        ev.ingest_time = to_iso(utcnow())
        producer.send(TOPIC_BY_SOURCE[ev.source], ev)
    producer.flush()
    elapsed = time.perf_counter() - start
    stats = {"events": producer.delivered, "failed": producer.failed, "seconds": round(elapsed, 3),
             "events_per_s": round(producer.delivered / elapsed, 1) if elapsed else None,
             "key_strategy": producer.keys.strategy,
             "per_partition": {f"{t}[{p}]": n for (t, p), n in sorted(producer.per_partition.items())}}
    log.info("replay done: %s", json.dumps(stats))
    return stats
