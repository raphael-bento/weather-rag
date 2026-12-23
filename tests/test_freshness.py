"""Unit tests for the freshness canary probe builder and Age of Information helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from weather_rag.schema import WeatherEvent, utcnow

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "freshness_canary.py"
spec = importlib.util.spec_from_file_location("freshness_canary", SCRIPT)
fc = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(fc)


def test_canary_event_is_labelled_and_valid():
    ev = fc.build_canary_event(0, "CANARY-42-00-1234", "Houston, TX", 29.76, -95.37, ["TXZ213"], now=utcnow())
    assert ev.title.startswith("TEST PROBE")
    assert ev.attrs["synthetic"] is True
    assert ev.attrs["canary_token"] == "CANARY-42-00-1234"
    assert ev.zones == ["TXZ213"]
    assert WeatherEvent.from_json(ev.to_json()) == ev


def test_answer_mentions_probe():
    assert fc.answer_mentions_probe("As of 12:00 UTC, TEST PROBE [CANARY-42-00-1234] reports flooding.", "CANARY-42-00-1234")
    assert not fc.answer_mentions_probe("As of 12:00 UTC, no active alerts.", "CANARY-42-00-1234")


def test_percentile_and_summarize():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert fc.percentile(vals, 50) == 3.0
    s = fc.summarize(vals)
    assert s["n"] == 5 and s["min"] == 1.0 and s["max"] == 5.0 and s["p50"] == 3.0
    assert fc.summarize([])["n"] == 0
