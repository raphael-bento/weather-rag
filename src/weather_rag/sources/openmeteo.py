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

# Officially sourced meteorological hazard thresholds (Issue 5):
# - Heavy rain: >= 0.30 in/h (7.6 mm/h => 1.9 mm per 15-min step).
#   Source: NOAA/OFCM Federal Meteorological Handbook No. 1 (FMH-1), Table 8-2
#   ("Intensity of Rain Based on Rate of Fall"), and AMS Glossary of Meteorology ("Rain").
# - Flash-flood rainfall proxy: >= 12.5 mm in 30 min (25 mm/h ~= 1.0 in/h).
#   Source: NOAA/NWS Weather Prediction Center Flash Flood Guidance (FFG) & NOAA Atlas 14;
#   typical 1-hour urban FFG in US metro areas starts around 1.0-1.5 in/h (25-38 mm/h).
#   True FFG varies by basin and soil moisture, so this is a conservative uniform screening
#   threshold used alongside official NWS Flash Flood Warnings.
# - Damaging wind gusts: >= 50 kt / 58 mph / 93 km/h.
#   Source: NOAA/NWS Instruction 10-511 (Severe Thunderstorm Warning wind criterion).
HEAVY_RAIN_MM_PER_15MIN = 7.6 / 4
FLASH_FLOOD_MM_PER_30MIN = 12.5
DAMAGING_GUST_KMH = 93

THRESHOLD_SOURCES = {
    "heavy_rain_mm_per_15min": {
        "value": HEAVY_RAIN_MM_PER_15MIN,
        "hourly_equivalent": "7.6 mm/h (0.30 in/h)",
        "source": "NOAA/OFCM Federal Meteorological Handbook No. 1 (FMH-1), Table 8-2; AMS Glossary of Meteorology",
    },
    "flash_flood_mm_per_30min": {
        "value": FLASH_FLOOD_MM_PER_30MIN,
        "hourly_equivalent": "25.0 mm/h (~1.0 in/h)",
        "source": "NOAA/NWS WPC Flash Flood Guidance (FFG) urban screening range (1.0-1.5 in/h); NOAA Atlas 14",
    },
    "damaging_gust_kmh": {
        "value": DAMAGING_GUST_KMH,
        "imperial_equivalent": "58 mph (50 kt)",
        "source": "NOAA/NWS Directive 10-511 (Severe Thunderstorm Warning wind criterion)",
    },
}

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
