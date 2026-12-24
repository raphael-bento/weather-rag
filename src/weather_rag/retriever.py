"""Location-filtered, recency-weighted retrieval.

Two stages:
  1. Hard filters in Qdrant (cheap, index-backed):
       * location: the user's NWS zones (forecast zone, county, fire zone) OR,
         for events that carry coordinates, a geo radius around the user
       * time: still valid (valid_until >= now) OR, for nowcasts only, recent
         (event_time >= now - window)
       * not replaced by a newer alert version at `now`
       * not an "ended" notice (urgency Past): it replaces alerts but is not a hazard
     then the top `k * oversample` candidates by cosine similarity.
  2. Re-ranking in Python with an explicit, tunable score

         score = w_sem * cosine + w_rec * 2^(-age / half_life) + w_sev * severity

     so "heavily weighted by recency" (project brief) is a parameter we can
     ablate in the report, not a hidden property of the vector DB. In our test
     recency and severity did not help for alerts once ended alerts were filtered
     out, so their default weights are 0; nowcasts use `nowcast_weights`.
Older nowcasts of a location are dropped when a newer one is retrieved: two
forecasts for the same place and time would contradict each other.

When the user's coordinates are known, the two nearest alerts, the nearest city's newest
nowcast and the two nearest road closures are added after the ranked hits if they are not
already there. The ranking does not use distance, so the warning for the user's own town
can be far down the list, and alerts would push the nowcast and the roads out.

The search works on chunks, but the LLM gets the whole alert (`Hit.full_text`): the best
chunk of an alert can be a closing sentence without the hazard or the area.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime

from qdrant_client import models

from . import geo
from .config import settings
from .embeddings import get_embedder
from .schema import utcnow
from .vector_store import VectorStore

SEVERITY = {"Extreme": 1.0, "Severe": 0.75, "Moderate": 0.5, "Minor": 0.25, "Unknown": 0.1}


@dataclass
class Hit:
    text: str
    title: str
    source: str
    event_id: str
    event_time: str
    valid_until: str | None
    age_s: float
    cosine: float
    recency: float
    severity: float
    score: float
    payload: dict
    full_text: str | None = None      # all chunks of an alert, when it has more than one


@dataclass
class RetrievalParams:
    k: int = settings.top_k
    window_min: float = 60.0          # expired nowcasts older than this are ignored
    radius_km: float = 40.0           # geo match for events that have coordinates
    half_life_min: float = settings.recency_half_life_min
    w_sem: float = settings.w_semantic
    w_rec: float = settings.w_recency
    w_sev: float = settings.w_severity
    nowcast_weights: tuple[float, float, float] = (0.6, 0.3, 0.1)   # semantic, recency, severity
    oversample: int = 5
    clock_skew_s: int = 60
    max_chunks_per_event: int = 2
    nearby_alerts: int = 2            # added to the k hits when the user's coordinates are known
    nearby_nowcasts: int = 1
    nearby_roads: int = 2


def build_filter(now: datetime, window_min: float, zones: list[str] | None,
                 lat: float | None, lon: float | None, radius_km: float,
                 clock_skew_s: int = 60) -> models.Filter:
    now_ts = int(now.timestamp())
    latest = now_ts + clock_skew_s
    must: list = [models.Filter(should=[
        models.FieldCondition(key="valid_until_ts", range=models.Range(gte=now_ts)),
        models.Filter(must=[
            models.FieldCondition(key="source", match=models.MatchValue(value="openmeteo_nowcast")),
            models.FieldCondition(key="event_time_ts", range=models.Range(gte=now_ts - int(window_min * 60)))]),
    ])]
    # ignore events "from the future" (clock skew guard; also makes `now` overrides meaningful)
    must.append(models.FieldCondition(key="event_time_ts", range=models.Range(lte=latest)))
    where: list = []
    if zones:
        where.append(models.FieldCondition(key="zones", match=models.MatchAny(any=zones)))
    if lat is not None and lon is not None:
        where.append(models.FieldCondition(key="location", geo_radius=models.GeoRadius(
            center=models.GeoPoint(lat=lat, lon=lon), radius=radius_km * 1000)))
    if where:
        must.append(models.Filter(should=where))
    return models.Filter(must=must, must_not=[
        models.FieldCondition(key="superseded_at_ts", range=models.Range(lte=latest)),
        models.FieldCondition(key="urgency", match=models.MatchValue(value="Past"))])


def _severity(p: dict) -> float:
    if p.get("source") == "openmeteo_nowcast":
        return 0.5 if p.get("hazard_flags") else 0.1
    return SEVERITY.get(p.get("severity") or "Unknown", 0.1)


def rerank(points: list[models.ScoredPoint], now: datetime, prm: RetrievalParams) -> list[Hit]:
    hits = []
    for pt in points:
        p = pt.payload or {}
        age_s = max(0.0, now.timestamp() - p["event_time_ts"])
        recency = math.pow(2.0, -(age_s / 60.0) / prm.half_life_min)
        sev = _severity(p)
        w_sem, w_rec, w_sev = (prm.nowcast_weights if p["source"] == "openmeteo_nowcast"
                               else (prm.w_sem, prm.w_rec, prm.w_sev))
        hits.append(Hit(
            text=p["text"], title=p["title"], source=p["source"], event_id=p["event_id"],
            event_time=p["event_time"], valid_until=p.get("valid_until"), age_s=age_s,
            cosine=pt.score, recency=recency, severity=sev,
            score=w_sem * pt.score + w_rec * recency + w_sev * sev, payload=p))
    hits.sort(key=lambda h: h.score, reverse=True)

    # keep only the newest nowcast per location, and at most N chunks per event
    newest_nowcast: dict[str, float] = {}
    for h in hits:
        if h.source == "openmeteo_nowcast":
            loc = h.payload.get("area_desc")
            newest_nowcast[loc] = max(newest_nowcast.get(loc, 0), h.payload["event_time_ts"])
    out, per_event = [], {}
    for h in hits:
        if h.source == "openmeteo_nowcast" and h.payload["event_time_ts"] < newest_nowcast[h.payload.get("area_desc")]:
            continue
        if per_event.get(h.event_id, 0) >= prm.max_chunks_per_event:
            continue
        per_event[h.event_id] = per_event.get(h.event_id, 0) + 1
        out.append(h)
        if len(out) >= prm.k:
            break
    return out


def _distance_km(h: Hit, lat: float, lon: float) -> float:
    a, b = math.radians(lat), math.radians(h.payload["location"]["lat"])
    dlon = math.radians(h.payload["location"]["lon"] - lon)
    x = math.sin((b - a) / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(dlon / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(x))


def nearest(hits: list[Hit], lat: float, lon: float, n: int) -> list[Hit]:
    """The n nearest events, one chunk per event."""
    out: dict[str, Hit] = {}
    for h in sorted(hits, key=lambda h: (_distance_km(h, lat, lon), h.payload["chunk_index"])):
        if "(all-lanes-open)" not in h.title:
            out.setdefault(h.event_id, h)
    return list(out.values())[:n]


class Retriever:
    def __init__(self, store: VectorStore | None = None):
        self.store = store or VectorStore()
        self.embedder = get_embedder()

    def retrieve(self, question: str, lat: float | None = None, lon: float | None = None,
                 zones: list[str] | None = None, now: datetime | None = None,
                 params: RetrievalParams | None = None) -> list[Hit]:
        prm = params or RetrievalParams()
        now = now or utcnow()
        if zones is None and lat is not None and lon is not None:
            zones = geo.zones_for_point(lat, lon)
        flt = build_filter(now, prm.window_min, zones, lat, lon, prm.radius_km, prm.clock_skew_s)
        qv = self.embedder.embed_query(question)
        candidates = self.store.search(qv, flt, limit=prm.k * prm.oversample)
        hits = rerank(candidates, now, prm)
        if lat is None or lon is None:
            return self._with_full_text(hits)
        alerts = self._nearby("nws_alert", qv, lat, lon, now, prm, prm.nearby_alerts)
        nowcasts = self._nearby("openmeteo_nowcast", qv, lat, lon, now, prm, prm.nearby_nowcasts)
        roads = self._nearby("road_event", qv, lat, lon, now, prm, prm.nearby_roads)
        newest = {h.payload.get("area_desc"): h.event_id for h in nowcasts}
        hits = [h for h in hits if h.source != "openmeteo_nowcast"
                or newest.get(h.payload.get("area_desc"), h.event_id) == h.event_id]
        have = {h.event_id for h in hits}
        return self._with_full_text(hits + [h for h in alerts + nowcasts + roads if h.event_id not in have])

    def _with_full_text(self, hits: list[Hit]) -> list[Hit]:
        alerts = [h for h in hits if h.source == "nws_alert"]
        texts = self.store.full_texts({h.event_id: h.payload["n_chunks"] for h in alerts if h.payload["n_chunks"] > 1})
        for h in alerts:
            h.full_text = texts.get(h.event_id)
        return hits

    def _nearby(self, source: str, qv: list[float], lat: float, lon: float, now: datetime,
                prm: RetrievalParams, n: int) -> list[Hit]:
        if not n:
            return []
        flt = build_filter(now, prm.window_min, None, lat, lon, prm.radius_km, prm.clock_skew_s)
        flt.must.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
        points = self.store.search(qv, flt, limit=2000)
        return nearest(rerank(points, now, replace(prm, k=len(points))), lat, lon, n) if points else []
