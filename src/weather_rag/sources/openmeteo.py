"""Open-Meteo 15-minute nowcast (https://open-meteo.com, no API key).

In the US the `minutely_15` variables come from NOAA HRRR at native 15-min
resolution, so this is the closest free, keyless proxy for "radar / minute-by-minute
forecast" in the project brief. Each poll yields one event per watched location,
rendered as text so it can be embedded and retrieved like any alert.

One request covers all locations (comma-separated latitude/longitude lists).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import requests

from ..config import Location
from ..schema import WeatherEvent, parse_iso, to_iso

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
STEPS = 8  # 8 x 15 min = next 2 hours

# Rule-of-thumb thresholds (NWS/AMS usage): heavy rain >= 7.6 mm/h; short-duration
# totals above ~25 mm/h are commonly associated with flash-flood potential in urban areas.
HEAVY_RAIN_MM_PER_15MIN = 7.6 / 4
FLASH_FLOOD_MM_PER_30MIN = 12.5
DAMAGING_GUST_KMH = 93  # 58 mph: NWS severe-thunderstorm wind criterion

WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 56: "freezing drizzle", 57: "dense freezing drizzle",
    61: "light rain", 63: "moderate rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "moderate snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "moderate showers", 82: "violent showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}

VARS_15 = "precipitation,rain,snowfall,weather_code,wind_gusts_10m"
VARS_NOW = "temperature_2m,precipitation,weather_code,wind_gusts_10m"


def fetch(locations: list[Location], session: requests.Session | None = None) -> list[dict[str, Any]]:
    s = session or requests.Session()
    r = s.get(FORECAST_URL, params={
        "latitude": ",".join(f"{l.lat:.4f}" for l in locations),
        "longitude": ",".join(f"{l.lon:.4f}" for l in locations),
        "minutely_15": VARS_15,
        "current": VARS_NOW,
        "forecast_minutely_15": STEPS,
        "timezone": "UTC",
    }, timeout=20)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else [data]


def _hhmm(iso: str) -> str:
    return parse_iso(iso).strftime("%H:%M")


def to_event(loc: Location, payload: dict[str, Any], zones: list[str], ingest_time: datetime) -> WeatherEvent:
    m = payload["minutely_15"]
    cur = payload.get("current", {})
    times = m["time"]
    precip = [p or 0.0 for p in m["precipitation"]]
    gusts = [g or 0.0 for g in m["wind_gusts_10m"]]
    codes = m["weather_code"]

    slot = parse_iso(times[0])
    end = parse_iso(times[-1]) + timedelta(minutes=15)
    next30 = sum(precip[:2])
    next2h = sum(precip)
    max_gust = max(gusts) if gusts else 0.0
    worst_code = max(codes, key=lambda c: c or 0) if codes else None

    flags = []
    if any(p >= HEAVY_RAIN_MM_PER_15MIN for p in precip):
        flags.append("heavy rain rates forecast")
    if next30 >= FLASH_FLOOD_MM_PER_30MIN:
        flags.append("rainfall in the next 30 minutes high enough for localized flash flooding")
    if max_gust >= DAMAGING_GUST_KMH:
        flags.append("damaging wind gusts possible")
    if worst_code in (95, 96, 99):
        flags.append("thunderstorms forecast")
    assessment = "; ".join(flags) if flags else "no significant precipitation or wind hazard in the next 2 hours"

    steps = "; ".join(
        f"{_hhmm(t)} {p:.1f} mm, {WMO.get(c, f'code {c}')}, gusts {g:.0f} km/h"
        for t, p, c, g in zip(times, precip, codes, gusts)
    )
    text = (
        f"15-minute nowcast for {loc.name} (lat {loc.lat:.3f}, lon {loc.lon:.3f}), valid {_hhmm(times[0])}–{end:%H:%M} UTC. "
        f"Current conditions: {WMO.get(cur.get('weather_code'), 'n/a')}, temperature {cur.get('temperature_2m')} °C, "
        f"precipitation {cur.get('precipitation')} mm, gusts {cur.get('wind_gusts_10m')} km/h. "
        f"Precipitation next 30 min: {next30:.1f} mm; next 2 h: {next2h:.1f} mm; max gust {max_gust:.0f} km/h. "
        f"Assessment: {assessment}. "
        f"Per 15-min step: {steps}."
    )
    return WeatherEvent(
        event_id=f"openmeteo:{loc.id}:{to_iso(slot)}",
        source="openmeteo_nowcast",
        event_time=to_iso(slot),
        ingest_time=to_iso(ingest_time),
        title=f"Nowcast {loc.name} {slot:%H:%M} UTC: {assessment}",
        text=text,
        valid_from=to_iso(slot),
        valid_until=to_iso(end),
        zones=zones,
        lat=loc.lat,
        lon=loc.lon,
        attrs={
            "location_id": loc.id,
            "location_name": loc.name,
            "precip_next30_mm": round(next30, 2),
            "precip_next2h_mm": round(next2h, 2),
            "max_gust_kmh": round(max_gust, 1),
            "hazard_flags": flags,
            "partition_key": loc.id,   # all nowcasts of one location stay ordered
        },
    )
