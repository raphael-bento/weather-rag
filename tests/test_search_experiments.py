"""Experiment code checked on made-up alerts with known answers (no models, no network)."""
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_search_experiments as ex
import search_eval as se

from weather_rag.retriever import RetrievalParams, rerank

T0 = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)


def feature(name, sent_h, refs=(), expired=(), urgency="Expected", ends_h=48, zone="AAZ001", severity="Moderate"):
    at = lambda h: (T0 + timedelta(hours=h)).isoformat()
    return {"geometry": None, "properties": {
        "id": name, "event": "E", "headline": name, "description": f"text {name}", "sent": at(sent_h), "ends": at(ends_h),
        "expires": at(ends_h), "urgency": urgency, "severity": severity, "certainty": "Likely", "messageType": "Alert",
        "areaDesc": "A", "senderName": "O", "geocode": {"UGC": [zone]}, "references": [{"identifier": r} for r in refs],
        "parameters": {"expiredReferences": [f"x,{r},y" for r in expired]} if expired else {}}}


def test_ndcg_by_hand():
    assert se.ndcg(["a", "x", "b"], {"a", "b"}) == pytest.approx((1 + 1 / 2) / (1 + 1 / math.log2(3)))
    assert se.ndcg(["x", "a"], {"a"}) == pytest.approx(0.63093, abs=1e-5)
    assert se.ndcg(["x"], {"a"}) == 0
    assert se.ndcg(["a"], {"a", "b"}) == pytest.approx(0.61315, abs=1e-5)


def test_metrics_by_hand():
    m = se.metrics(["x", "a", "old", "b"], {"a", "b"}, {"old"}, {"x": 1, "a": 2, "old": 9, "b": 3}, 6)
    assert (m["precision5"], m["mrr"], m["ended_share8"], m["oldest_h8"]) == (0.4, 0.5, 0.25, 9)
    assert se.metrics(["a"], {"a"}, set(), {"a": 1}, 5)["precision5"] is None


def test_recency_by_hand():
    f = lambda s, age: se.apply_recency([0.5], [1.0], [age], s)[0]
    assert f(se.NONE, 30) == pytest.approx(0.4)
    assert f(("add", 30), 30) == pytest.approx(0.55)
    assert f(("add", 30), 60) == pytest.approx(0.475)
    assert f(("multiply", 30), 30) == pytest.approx(0.4 * 0.85)


def test_current_setting_equals_the_real_reranker():
    rng = np.random.default_rng(0)
    now = T0.timestamp()
    points, cos, sev, age = [], [], [], []
    for i in range(30):
        c, a, s = rng.random(), int(rng.integers(0, 200)) * 60, rng.choice(["Severe", "Moderate", "Minor"])
        points.append(models.ScoredPoint(id=i, version=0, score=c, payload={
            "text": "", "title": "", "source": "nws_alert", "event_id": str(i), "event_time": "", "event_time_ts": now - a, "severity": s}))
        cos.append(c), age.append(a / 60), sev.append({"Severe": 0.75, "Moderate": 0.5, "Minor": 0.25}[s])
    ours = se.rank_alerts(se.apply_recency(cos, sev, age, se.CURRENT), [str(i) for i in range(30)])
    assert ours == [h.event_id for h in rerank(points, T0, RetrievalParams(k=30, w_sem=0.6, w_rec=0.3, w_sev=0.1))]


def test_methods_equal_qdrant():
    rng = np.random.default_rng(1)
    n, dim, vocab = 60, 16, 25
    dense = rng.normal(size=(n, dim))
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    sparse = [{int(t): float(rng.random() + 0.1) for t in rng.choice(vocab, 6, replace=False)} for _ in range(n)]
    sv = lambda d: models.SparseVector(indices=list(d), values=list(d.values()))
    c = QdrantClient(":memory:")
    c.create_collection("t", vectors_config={"d": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
                        sparse_vectors_config={"s": models.SparseVectorParams(modifier=models.Modifier.IDF)})
    c.upsert("t", [models.PointStruct(id=i, vector={"d": dense[i].tolist(), "s": sv(sparse[i])}) for i in range(n)])
    idf = se.idf_table(sparse)
    for _ in range(5):
        qd, qs = rng.normal(size=dim), {int(t): 1.0 for t in rng.choice(vocab, 3, replace=False)}
        qd /= np.linalg.norm(qd)
        d, b = (dense @ qd).tolist(), se.bm25_scores(qs, sparse, idf)
        fused = se.rrf_scores([d, b], [str(i) for i in range(n)])
        for ours, kw in ((d, {"query": qd.tolist(), "using": "d"}), (b, {"query": sv(qs), "using": "s"}),
                         (fused, {"prefetch": [models.Prefetch(query=qd.tolist(), using="d", limit=n),
                                               models.Prefetch(query=sv(qs), using="s", limit=n)],
                                  "query": models.FusionQuery(fusion=models.Fusion.RRF)})):
            theirs = {p.id: p.score for p in c.query_points("t", limit=n, **kw).points}
            assert set(theirs) == {i for i, s in enumerate(ours) if s is not None}
            assert all(ours[i] == pytest.approx(s, abs=1e-5) for i, s in theirs.items())


def test_visible_alerts_at_past_times():
    p = "urn:oid:2.49.0.1.840.0."
    c = ex.Corpus([feature(p + "a", 0), feature(p + "b", 2, refs=[p + "a"]), feature(p + "c", 4, expired=[p + "b"]),
                   feature(p + "end", 6, refs=[p + "c"], urgency="Past"), feature(p + "short", 0, ends_h=0.5),
                   feature(p + "far", 0, zone="ZZZ001")])
    see = lambda h, fixed: set(i.removeprefix(p) for i in c.visible((T0 + timedelta(hours=h)).timestamp(), {"AAZ001"}, fixed))
    assert [see(h, True) for h in (0.25, 1, 3, 5, 7)] == [{"a", "short"}, {"a"}, {"b"}, {"c"}, set()]
    assert [see(h, False) for h in (0.75, 3, 5, 7)] == [{"a", "short"}, {"b"}, {"b", "c"}, {"b", "end"}]


def world(effect, seed=0, n_offices=30, split="tune"):
    """Made-up questions where correct alerts are more similar and newer by a known amount."""
    rng = np.random.default_rng(seed)
    features, questions, dense = [], [], []
    for o in range(n_offices):
        ids = [f"{o}-{i}" for i in range(8)]
        for i, name in enumerate(ids):
            good = i < 2
            age = rng.uniform(0, 1) if good and effect == "newer" else rng.uniform(0, 20)
            features.append(feature(name, -age, zone=f"Z{o:05d}"))
            sim = 0.5 + 0.1 * rng.normal() + (0.3 if good and effect == "similar" else 0)
            dense.append([sim, math.sqrt(max(0, 1 - sim * sim))])
        questions.append({"id": str(o), "office": str(o), "split": split, "zones": [f"Z{o:05d}"], "time": T0.isoformat(),
                          "official": "q", "plain": "q", "correct": ids[:2], "wrong": ids[2:], "not_scored": []})
    corpus = ex.Corpus(features)
    assert len(corpus.chunks) == len(features)
    search = ex.Search(corpus, np.array(dense), [{1: 1.0}] * len(dense), lambda t: [1.0, 0.0], lambda t: {1: 1.0})
    return search, questions


def test_tuning_finds_the_built_in_effect():
    newer = ex.tune(*world("newer"))
    assert newer["recency_after_one_se_rule"][0] != "none" and newer["picked_recency"][0] != "none"
    assert ex.tune(*world("similar"))["recency_after_one_se_rule"] == ["none", 0]


def test_full_test_stage_on_made_up_data():
    search, questions = world("newer", split="test")
    out, rows = ex.test(search, questions, {"picked_recency": ["add", 60], "final": ["meaning", ["add", 60]]})
    c = out["comparisons"]["2 picked vs no recency, fix on"]
    assert c["verdict"] == "helps" and c["low"] > 0.2
    assert out["comparisons"]["3 fix on vs off, current recency"]["no_difference"] == len(questions)
    assert 0.2 < out["random_order_ndcg5"] < 0.5 and len(rows["final system"]) == len(questions)


def test_fix_on_removes_ended_alerts_from_the_ranking():
    p, features, questions = "urn:oid:2.49.0.1.840.0.", [], []
    for o in range(4):
        zone, n = f"Z{o:05d}", f"{p}{o}"
        features += [feature(n + "good", -5, zone=zone), feature(n + "bad", -3, zone=zone), feature(n + "ended", -1, zone=zone),
                     feature(n + "newest", -0.5, expired=[n + "ended"], zone=zone)]
        questions.append({"id": str(o), "office": str(o), "split": "test", "zones": [zone], "time": T0.isoformat(),
                          "official": "q", "plain": "q", "correct": [n + "good"], "wrong": [n + "bad", n + "newest"], "not_scored": []})
    dense = [[0.8, 0.6], [0.5, math.sqrt(0.75)], [0.9, math.sqrt(0.19)], [0.1, math.sqrt(0.99)]] * 4
    search = ex.Search(ex.Corpus(features), np.array(dense), [{1: 1.0}] * 16, lambda t: [1.0, 0.0], lambda t: {1: 1.0})
    out, _ = ex.test(search, questions, {"picked_recency": ["add", 60], "final": ["meaning", ["none", 0]]})
    assert out["runs"]["recency/fix/none"]["ndcg5"] == 1 and out["runs"]["recency/fix/none"]["ended_share8"] == 0
    assert out["runs"]["recency/no fix/none"]["ndcg5"] == pytest.approx(0.6309, abs=1e-4)
    assert out["runs"]["recency/no fix/none"]["ended_share8"] == 0.25
    assert out["comparisons"]["3 fix on vs off, current recency"]["verdict"] == "helps"


def test_bootstrap_against_a_plain_loop():
    rng = np.random.default_rng(3)
    offices = np.repeat(np.arange(20), 2)
    values = np.repeat(rng.normal(0.1, 0.2, 20), 2)
    ours = se.office_bootstrap(values, offices)
    r = np.random.default_rng(7)
    means = [np.mean([v for o in r.integers(0, 20, 20) for v in values[offices == o]]) for _ in range(4000)]
    assert ours["low"] == pytest.approx(np.percentile(means, 2.5), abs=0.01)
    assert ours["high"] == pytest.approx(np.percentile(means, 97.5), abs=0.01)
    assert ours["se"] == pytest.approx(np.std(values[::2]) / math.sqrt(20), rel=0.1)


def test_labels_must_match_the_visible_alerts():
    search, questions = world("similar", n_offices=2)
    questions[0]["wrong"] = questions[0]["wrong"][:-1]
    with pytest.raises(SystemExit):
        search.run(questions[0], "plain")


def test_tuning_and_test_questions_cannot_mix():
    search, questions = world("similar", n_offices=2)
    with pytest.raises(SystemExit, match="test questions only"):
        ex.test(search, questions, {"picked_recency": ["add", 60], "final": ["meaning", ["none", 0]]})
    questions[0]["split"] = "test"
    with pytest.raises(SystemExit, match="tune questions only"):
        ex.tune(search, questions)


def test_no_run_without_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "FREEZE", tmp_path / "none.json")
    with pytest.raises(SystemExit, match="not frozen"):
        ex.check_freeze()
