"""The question sets follow the plan (labels recomputed here with separate code)."""
import gzip
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
GENERIC = {"warning", "watch", "advisory", "statement", "weather", "high", "special", "extreme", "severe"}


@pytest.fixture(scope="module")
def data():
    path = ROOT / "data/samples/nws_snapshots/nws_history_20261222T233039Z.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        alerts = {p["id"]: p for p in (json.loads(line)["properties"] for line in fh)}
    ended = {}
    for p in alerts.values():
        old = {r["identifier"] for r in p["references"]}
        old |= set(re.findall(r"urn:oid:[^,\s]+", " ".join(p["parameters"].get("expiredReferences", []))))
        for i in old:
            ended[i] = min(ended.get(i, when(p["sent"])), when(p["sent"]))
    return alerts, ended


def when(s):
    return datetime.fromisoformat(s).timestamp()


def read(name):
    return json.loads((ROOT / f"eval/questions_{name}.json").read_text())


TABLE = yaml.safe_load((ROOT / "eval/hazards.yaml").read_text())


@pytest.mark.parametrize("name", ["search", "llm"])
def test_labels_match_a_separate_computation(data, name):
    alerts, ended = data
    for q in read(name):
        t, zones = when(q["time"]), set(q["zones"])
        live = {i for i, p in alerts.items() if when(p["sent"]) <= t <= when(p["ends"] or p["expires"])
                and ended.get(i, t + 1) > t and p["urgency"] != "Past" and zones & set(p["geocode"].get("UGC", []))}
        assert live == {*q["correct"], *q["wrong"], *q["not_scored"]}, q["id"]
        if q["hazard"] and q["correct"]:
            events = set(TABLE["hazards"][q["hazard"]]["events"])
            assert {i for i in live if alerts[i]["event"] in events} == set(q["correct"]), q["id"]
        texts = {alerts[i]["description"] for i in q["correct"]}
        assert not texts & {alerts[i]["description"] for i in q["wrong"]}, q["id"]


def test_search_set_shape():
    qs = read("search")
    offices = {s: {q["office"] for q in qs if q["split"] == s} for s in ("tune", "test")}
    zones = {s: {z for q in qs if q["split"] == s for z in q["zones"]} for s in ("tune", "test")}
    assert (len(offices["tune"]), len(offices["test"]), len(qs)) == (29, 30, 118)
    assert not offices["tune"] & offices["test"] and not zones["tune"] & zones["test"]
    assert set(Counter(q["office"] for q in qs).values()) == {2}
    assert all(q["correct"] and q["wrong"] for q in qs)


def test_llm_set_shape():
    qs = read("llm")
    tune = {q["office"] for q in read("search") if q["split"] == "tune"}
    assert Counter(q["kind"] for q in qs) == {"answer": 32, "no_alert": 4, "not_covered": 4}
    assert len({q["office"] for q in qs}) == 40 and not tune & {q["office"] for q in qs}
    assert all(bool(q["correct"]) == (q["kind"] == "answer") for q in qs)


def test_plain_questions_avoid_the_official_words():
    for h in TABLE["hazards"].values():
        official = set(re.findall(r"[a-z]+", " ".join(h["events"]).lower())) - GENERIC
        for q in h["plain"]:
            assert not official & set(re.findall(r"[a-z]+", q.lower())), q
