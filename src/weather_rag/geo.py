"""Point -> NWS zone codes, so a user's lat/lon can be matched to zone-based alerts.

`https://api.weather.gov/points/{lat},{lon}` returns the forecast zone, county
and fire-weather zone containing the point. Alerts list the zones they cover in
`geocode.UGC` with the same codes (e.g. TXZ213, TXC201). Lookups are cached on
disk because zones never change for a given point.
"""
from __future__ import annotations

import json
import logging
import threading

import requests

from .config import settings

log = logging.getLogger(__name__)
_lock = threading.Lock()


def _cache_path():
    return settings.cache_dir / "points.json"


def _load_cache() -> dict[str, dict]:
    p = _cache_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_cache(cache: dict) -> None:
    p = _cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def point_info(lat: float, lon: float) -> dict:
    """Return {'zones': [...], 'city': str, 'state': str, 'time_zone': str} for a US point (cached)."""
    key = f"{lat:.4f},{lon:.4f}"
    with _lock:
        cache = _load_cache()
        if "time_zone" in cache.get(key, {}):
            return cache[key]
    try:
        r = requests.get(
            f"https://api.weather.gov/points/{key}",
            headers={"User-Agent": settings.nws_user_agent, "Accept": "application/geo+json"},
            timeout=15,
        )
        r.raise_for_status()
    except requests.RequestException:
        if key in cache:   # saved by an older version, without the time zone
            return cache[key]
        raise
    p = r.json()["properties"]
    zones = []
    for field in ("forecastZone", "county", "fireWeatherZone"):
        url = p.get(field)
        if url:
            code = url.rstrip("/").rsplit("/", 1)[-1]
            if code not in zones:
                zones.append(code)
    rel = (p.get("relativeLocation") or {}).get("properties", {})
    info = {"zones": zones, "city": rel.get("city"), "state": rel.get("state"), "wfo": p.get("gridId"),
            "time_zone": p.get("timeZone")}
    with _lock:
        cache = _load_cache()
        cache[key] = info
        _save_cache(cache)
    return info


def zones_for_point(lat: float, lon: float) -> list[str]:
    try:
        return point_info(lat, lon)["zones"]
    except requests.RequestException as e:
        log.warning("zone lookup failed for %s,%s: %s", lat, lon, e)
        return []


def time_zone(lat: float | None, lon: float | None) -> str | None:
    """Time zone name such as America/New_York, or None when it is not known."""
    if lat is None or lon is None:
        return None
    try:
        return point_info(lat, lon).get("time_zone")
    except requests.RequestException as e:
        log.warning("time zone lookup failed for %s,%s: %s", lat, lon, e)
        return None
