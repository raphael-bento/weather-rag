"""Producers: live API pollers and a replayer, all writing WeatherEvents to Kafka.

* `run_alerts`  polls NWS /alerts/active every NWS_POLL_SECONDS, plus the Cancel messages
                sent since the last poll (the active feed never contains them), and
                publishes each new alert version to `weather.alerts`.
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


class SeenAlerts:
    """Alert versions already published, kept on disk across producer restarts (issue 3).

    Without it, a restarted producer re-published every active alert (several
    hundred) as if it were new: harmless for the index (same Qdrant ids) but
    those old alerts inflated the end-to-end latency metrics.

    The file only ever holds ids still present in the feed, so it stays small.
    It is written only after Kafka has acknowledged every message of the poll:
    if delivery fails, the alerts are not marked as seen and are re-sent on the
    next start (at-least-once is preserved).
    """

    def __init__(self, path: Path | None = None, enabled: bool = True):
        self.path = path or settings.data_dir / "state" / "nws_seen.json"
        self.ids: set[str] = self._load() if enabled else set()

    def _load(self) -> set[str]:
        try:
            ids = set(json.loads(self.path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return set()
        except (ValueError, TypeError) as e:
            log.warning("ignoring unreadable %s (%s): all active alerts will be re-sent", self.path, e)
            return set()
        log.info("resuming with %d alert versions already published (%s)", len(ids), self.path)
        return ids

    def save(self, active_ids: set[str] | None = None) -> None:
        """Persist; with `active_ids` (a full, non-empty feed) forget versions no longer in it."""
        if active_ids:
            self.ids &= active_ids
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(self.ids)), encoding="utf-8")
        tmp.replace(self.path)        # atomic: a crash never leaves a half-written file


class CancellationClock:
    """Time up to which Cancel messages have been published, kept across restarts.

    It only moves forward after a successful poll whose messages Kafka acknowledged,
    so cancellations sent while the producer was down or failing are fetched later.
    """
    OVERLAP = timedelta(minutes=10)     # messages can appear in the API after their `sent` time
    FIRST_START = timedelta(hours=24)
    API_HISTORY = timedelta(days=7)

    def __init__(self, path: Path | None = None, resume: bool = True):
        self.path = path or settings.data_dir / "state" / "nws_cancellations.txt"
        self.done: datetime | None = None
        if resume and self.path.exists():
            try:
                self.done = parse_iso(self.path.read_text(encoding="utf-8").strip())
            except ValueError:
                log.warning("ignoring unreadable %s", self.path)

    def since(self, now: datetime) -> datetime:
        if self.done is None:
            return now - self.FIRST_START
        return max(self.done - self.OVERLAP, now - self.API_HISTORY)

    def advance(self, to: datetime) -> None:
        self.done = to
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(to_iso(to), encoding="utf-8")
        tmp.replace(self.path)


def run_alerts(once: bool = False, record: bool = True, resend_active: bool = False) -> None:
    _install_sigint()
    client, producer, rec = nws.NWSAlertsClient(), EventProducer(), Recorder("nws_alerts", record)
    state = SeenAlerts(enabled=not resend_active)
    seen = state.ids
    clock = CancellationClock(resume=not resend_active)
    cancel_ids: set[str] = set()
    try:
        while not _stop:
            try:
                features, fetched = client.fetch()
                try:
                    cancels, cancels_ok = client.fetch_cancellations(clock.since(fetched)), True
                    cancel_ids = {f.get("properties", {}).get("id") for f in cancels} - {None}
                except requests.RequestException as e:
                    cancels, cancels_ok = [], False
                    log.warning("NWS cancellations poll failed: %s (retrying next cycle)", e)
                n, sent_ids = 0, []
                failed_before = producer.failed
                for ev in nws.new_events(features + cancels, fetched, seen):
                    producer.send(settings.topic_alerts, ev)
                    rec.write(ev)
                    sent_ids.append(ev.attrs["alert_id"])
                    n += 1
                if producer.flush() == 0 and producer.failed == failed_before:
                    active = {f.get("properties", {}).get("id") for f in features} - {None}
                    # empty feed (HTTP 304, not modified): keep everything
                    state.save(active | cancel_ids if active else None)
                    if cancels_ok:
                        clock.advance(fetched)
                else:
                    seen.difference_update(sent_ids)   # retry them on the next poll
                    client.forget_etag()
                    log.warning("%d messages not acknowledged by Kafka: they will be re-sent", len(sent_ids))
                log.info("NWS: %d active alerts in feed, %d cancellations, %d new versions published (total seen %d)",
                         len(features), len(cancels), n, len(seen))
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


def prepare_for_replay(ev: WeatherEvent, sent_at: datetime, retime: bool = True,
                       id_suffix: str = "") -> WeatherEvent:
    """Make a recorded event look as if our producer had just fetched it at `sent_at`.

    retime     Every timestamp moves by the same amount as this event's own ingest
               time (issue 1). The source delay (event -> fetch) and the validity
               period are kept, and no event is ever dated in the future, whatever
               the replay speed. (Shifting all events by one global offset, as
               before, pushed later events into the future at speed > 1: the
               retriever dropped them and latencies came out negative.)
    id_suffix  Turns the replay into a separate run (issue 4): the suffix goes on
               every id that links alert versions (event_id, alert_id, references,
               VTEC key), so supersession never crosses runs.
    """
    delta = sent_at - parse_iso(ev.ingest_time) if retime else timedelta(0)

    def sh(s: str | None) -> str | None:
        return to_iso(parse_iso(s) + delta) if s else None
    ev.event_time, ev.valid_from, ev.valid_until = sh(ev.event_time), sh(ev.valid_from), sh(ev.valid_until)
    ev.ingest_time = to_iso(sent_at)
    if id_suffix:
        ev.event_id += id_suffix
        a = ev.attrs
        if a.get("alert_id"):
            a["alert_id"] += id_suffix
        if a.get("references"):
            a["references"] = [r + id_suffix for r in a["references"] if r]
        if a.get("vtec_key"):
            a["vtec_key"] += id_suffix
    return ev


def replay(paths: list[Path], speed: float = 1.0, retime: bool = True, id_suffix: str = "",
           limit: int | None = None, key_strategy: str | None = None) -> dict:
    """Publish recorded events.

    speed   1.0 = original inter-arrival times, 10 = ten times faster, 0 = as fast as possible.
    retime  shift each event's timestamps so it looks fetched at the moment it is sent
            (otherwise recency-weighted retrieval would treat replayed data as old).
    id_suffix  index the data again as a separate run (see prepare_for_replay).
    key_strategy  Kafka key, "entity" (default) or "event_type" (experiment 4).
    """
    _install_sigint()
    events = load_recordings(paths)[:limit]
    if not events:
        raise SystemExit("no events in recordings")
    producer = EventProducer(key_strategy=key_strategy)
    t0_rec = parse_iso(events[0].ingest_time)
    start = time.perf_counter()
    for ev in events:
        if _stop:
            break
        if speed > 0:
            due = (parse_iso(ev.ingest_time) - t0_rec).total_seconds() / speed
            wait = due - (time.perf_counter() - start)
            if wait > 0:
                _sleep(wait)
        ev = prepare_for_replay(ev, utcnow(), retime, id_suffix)
        producer.send(TOPIC_BY_SOURCE[ev.source], ev)
    producer.flush()
    elapsed = time.perf_counter() - start
    stats = {"events": producer.delivered, "failed": producer.failed, "seconds": round(elapsed, 3),
             "events_per_s": round(producer.delivered / elapsed, 1) if elapsed else None,
             "key_strategy": producer.keys.strategy,
             "per_partition": {f"{t}[{p}]": n for (t, p), n in sorted(producer.per_partition.items())}}
    log.info("replay done: %s", json.dumps(stats))
    return stats
