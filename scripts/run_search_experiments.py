"""Search experiments (questions 2 and 3 of the plan).

    python scripts/run_search_experiments.py freeze   write eval/FREEZE.json (hashes of the files below)
    python scripts/run_search_experiments.py embed    embed the week of alerts once (cached)
    python scripts/run_search_experiments.py tune     choose settings on the tuning questions
    python scripts/run_search_experiments.py test     run the fixed comparisons on the test questions

`tune` and `test` refuse to run if a frozen file has changed.
"""
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_eval as se
from build_questions import STAMP
from check_live_alerts import ROOT, load

from weather_rag.chunking import chunk_event
from weather_rag.config import settings
from weather_rag.retriever import SEVERITY
from weather_rag.schema import parse_iso
from weather_rag.sources import nws

FROZEN = ["eval/hazards.yaml", "eval/questions_search.json", "eval/questions_llm.json", "scripts/search_eval.py",
          "scripts/run_search_experiments.py", "scripts/build_questions.py", "src/weather_rag/chunking.py",
          "src/weather_rag/embeddings.py", "src/weather_rag/sources/nws.py", "src/weather_rag/retriever.py",
          f"data/samples/nws_snapshots/nws_history_{STAMP}.jsonl.gz"]
FREEZE, TUNING = ROOT / "eval/FREEZE.json", ROOT / "results/search_tuning.json"
CACHE = settings.cache_dir / "search_experiments"
WORDINGS = ("official", "plain")


def hashes():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN}


def check_freeze():
    if not FREEZE.exists():
        raise SystemExit("not frozen yet: run `freeze` after the plan is approved")
    changed = [f for f, h in json.loads(FREEZE.read_text())["sha256"].items() if hashes().get(f) != h]
    if changed:
        raise SystemExit(f"changed since the freeze: {changed}")


class Corpus:
    """Alerts, their chunks and lifecycle times, with the rules before and after the fix."""

    def __init__(self, features):
        self.alerts, self.chunks, self.chunk_alert, self.chunks_of = {}, [], [], {}
        self.replaced, self.replaced_old = {}, {}
        for f in features:
            p = f["properties"]
            ev = nws.feature_to_event(f, parse_iso(p["sent"]))
            sent = parse_iso(p["sent"]).timestamp()
            self.alerts[p["id"]] = {"sent": sent, "end": parse_iso(ev.valid_until).timestamp(), "urgency": p["urgency"],
                                    "severity": SEVERITY.get(p["severity"] or "Unknown", 0.1), "zones": set(ev.zones)}
            for ids, times in ((ev.attrs["references"], self.replaced),
                               ([r["identifier"] for r in p.get("references") or []], self.replaced_old)):
                for i in ids:
                    times[i] = min(sent, times.get(i, sent))
            texts = chunk_event(ev)
            self.chunks_of[p["id"]] = list(range(len(self.chunks), len(self.chunks) + len(texts)))
            self.chunks += texts
            self.chunk_alert += [p["id"]] * len(texts)

    def visible(self, now, zones, fixed):
        """Alerts the search can return at `now`, with the fix or with the original rules."""
        out = []
        for i, a in self.alerts.items():
            if a["sent"] > now or not zones & a["zones"]:
                continue
            if fixed:
                ok = self.replaced.get(i, now + 1) > now and a["urgency"] != "Past" and a["end"] >= now
            else:
                ok = self.replaced_old.get(i, now + 1) > now and (a["end"] >= now or a["sent"] >= now - 3600)
            if ok:
                out.append(i)
        return out


class Search:
    def __init__(self, corpus, dense, sparse, embed_dense, embed_sparse):
        self.c, self.dense, self.sparse = corpus, np.asarray(dense), sparse
        self.idf = se.idf_table(sparse)
        self.embed_dense, self.embed_sparse = embed_dense, embed_sparse
        self.queries = {}

    def similarity(self, question, chunk_ids, method):
        if question not in self.queries:
            v = np.asarray(self.embed_dense(question))
            self.queries[question] = v / np.linalg.norm(v), self.embed_sparse(question)
        vec, tokens = self.queries[question]
        if method == "meaning":
            return (self.dense[chunk_ids] @ vec).tolist()
        words = se.bm25_scores(tokens, [self.sparse[i] for i in chunk_ids], self.idf)
        if method == "keywords":
            return words
        return se.rrf_scores([self.similarity(question, chunk_ids, "meaning"), words], [str(i) for i in chunk_ids])

    def run(self, q, wording, method="meaning", recency=None, fixed=True):
        """Metrics of one question. `recency=None` ranks by the search score alone."""
        now = datetime.fromisoformat(q["time"]).timestamp()
        visible = self.c.visible(now, set(q["zones"]), fixed)
        live = {*q["correct"], *q["wrong"], *q["not_scored"]}
        if fixed and set(visible) != live:
            raise SystemExit(f"{q['id']}: visible alerts differ from the labelled ones")
        ids = [c for a in visible for c in self.c.chunks_of[a]]
        owner = [self.c.chunk_alert[c] for c in ids]
        scores = self.similarity(q[wording], ids, method)
        if recency is not None:
            if method == "combined":
                top = max(scores)
                scores = [s / top for s in scores]
            scores = se.apply_recency(scores, [self.c.alerts[a]["severity"] for a in owner],
                                      [(now - self.c.alerts[a]["sent"]) / 60 for a in owner], recency)
        skip = set(q["not_scored"])
        ranking = [a for a in se.rank_alerts(scores, owner) if a not in skip]
        ages = {a: (now - self.c.alerts[a]["sent"]) / 3600 for a in ranking}
        return se.metrics(ranking, set(q["correct"]), set(ranking) - live, ages, len(q["correct"]) + len(q["wrong"]))


def evaluate(search, questions, wordings=WORDINGS, **kw):
    """One row per question, averaged over the wordings."""
    rows = []
    for q in questions:
        parts = [search.run(q, w, **kw) for w in wordings]
        rows.append({k: None if parts[0][k] is None else float(np.mean([p[k] for p in parts])) for k in parts[0]})
    return rows


def summary(rows):
    values = {k: [r[k] for r in rows if r[k] is not None] for k in rows[0]}
    return {k: round(float(np.mean(v)), 4) if v else None for k, v in values.items()}


def only(questions, split):
    if not questions or {q["split"] for q in questions} != {split}:
        raise SystemExit(f"expected {split} questions only")


def tune(search, questions):
    only(questions, "tune")
    offices = [q["office"] for q in questions]
    nd = lambda **kw: [r["ndcg5"] for r in evaluate(search, questions, **kw)]
    recency = {s: nd(recency=s) for s in se.RECENCY}
    chosen, _ = se.pick_simplest(recency, offices, se.RECENCY)
    picked = max(se.RECENCY[1:], key=lambda s: np.mean(recency[s]))
    methods = {(m, w): float(np.mean(nd(method=m, wordings=(w,)))) for m in ("meaning", "keywords", "combined") for w in WORDINGS}
    order = [("meaning", se.NONE), ("meaning", chosen), ("combined", se.NONE), ("combined", chosen)]
    order = list(dict.fromkeys(order))
    systems = {o: nd(method=o[0], recency=o[1]) for o in order}
    final, _ = se.pick_simplest(systems, offices, order)
    return {"questions": len(questions), "recency": [[*s, float(np.mean(v))] for s, v in recency.items()],
            "picked_recency": list(picked), "recency_after_one_se_rule": list(chosen),
            "methods": [[m, w, v] for (m, w), v in methods.items()],
            "systems": [[m, *s, float(np.mean(v))] for (m, s), v in systems.items()], "final": [final[0], list(final[1])]}


def test(search, questions, picks):
    only(questions, "test")
    offices = [q["office"] for q in questions]
    picked, final = tuple(picks["picked_recency"]), (picks["final"][0], tuple(picks["final"][1]))
    runs = {}
    for fixed in (False, True):
        for name, s in (("none", se.NONE), ("current", se.CURRENT), ("picked", picked)):
            runs[f"recency/{'fix' if fixed else 'no fix'}/{name}"] = evaluate(search, questions, recency=s, fixed=fixed)
    for m in ("meaning", "keywords", "combined"):
        for w in WORDINGS:
            runs[f"method/{m}/{w}"] = evaluate(search, questions, wordings=(w,), method=m)
    runs["final system"] = evaluate(search, questions, method=final[0], recency=final[1])
    compare = {
        "1 combined vs meaning, plain words": ("method/combined/plain", "method/meaning/plain"),
        "2 picked vs no recency, fix on": ("recency/fix/picked", "recency/fix/none"),
        "3 fix on vs off, current recency": ("recency/fix/current", "recency/no fix/current"),
        "4 final vs current system": ("final system", "recency/no fix/current"),
    }
    out = {"questions": len(questions), "picked_recency": list(picked), "final": picks["final"],
           "runs": {k: summary(v) for k, v in runs.items()}, "comparisons": {}}
    for name, (a, b) in compare.items():
        ci = se.office_bootstrap([x["ndcg5"] - y["ndcg5"] for x, y in zip(runs[a], runs[b])], offices)
        out["comparisons"][name] = {**ci, "verdict": se.verdict(ci)}
    rng = np.random.default_rng(42)
    out["random_order_ndcg5"] = float(np.mean([se.random_ndcg([*q["correct"], *q["wrong"]], set(q["correct"]), rng)
                                               for q in questions]))
    out["perfect_order_ndcg5"] = 1.0
    return out, {k: [{"id": q["id"], "office": q["office"], **r} for q, r in zip(questions, v)] for k, v in runs.items()}


def models():
    from fastembed import SparseTextEmbedding

    from weather_rag.embeddings import get_embedder
    bm25 = SparseTextEmbedding("Qdrant/bm25", cache_dir=str(settings.cache_dir / "fastembed"))
    as_dict = lambda v: dict(zip(v.indices.tolist(), v.values.tolist()))
    return get_embedder(), lambda ts: [as_dict(v) for v in bm25.embed(ts)], lambda t: as_dict(next(iter(bm25.query_embed(t))))


def embed(corpus):
    """Dense vectors and BM25 tokens of all chunks, cached under the hash of the texts."""
    key = hashlib.sha256("\0".join([settings.embed_model, *corpus.chunks]).encode()).hexdigest()[:16]
    path = CACHE / f"{key}.npz"
    embedder, sparse_docs, sparse_query = models()
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        start, vectors = time.monotonic(), []
        order = sorted(range(len(corpus.chunks)), key=lambda i: len(corpus.chunks[i]))
        for i in range(0, len(order), 1024):
            vectors += embedder.embed_documents([corpus.chunks[j] for j in order[i:i + 1024]])
            print(f"{len(vectors)}/{len(order)} chunks, {time.monotonic() - start:.0f} s", flush=True)
        dense = np.empty((len(order), embedder.dim), dtype=np.float32)
        dense[order] = vectors
        np.savez(path, dense=dense / np.linalg.norm(dense, axis=1, keepdims=True))
    return Search(corpus, np.load(path)["dense"], sparse_docs(corpus.chunks), embedder.embed_query, sparse_query)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in ("freeze", "embed", "tune", "test"):
        raise SystemExit(__doc__)
    if stage == "freeze":
        if FREEZE.exists():
            raise SystemExit("already frozen")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        FREEZE.write_text(json.dumps({"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                      "commit_before": commit, "sha256": hashes()}, indent=2) + "\n")
        print(FREEZE.read_text())
        return
    if stage != "embed":
        check_freeze()
    search = embed(Corpus(load("history", STAMP)))
    if stage == "embed":
        return
    questions = [q for q in json.loads((ROOT / "eval/questions_search.json").read_text()) if q["split"] == stage]
    if stage == "tune":
        result = tune(search, questions)
        TUNING.write_text(json.dumps(result, indent=2) + "\n")
    else:
        result, rows = test(search, questions, json.loads(TUNING.read_text()))
        (ROOT / "results/search_test.json").write_text(json.dumps(result, indent=2) + "\n")
        (ROOT / "results/search_test_rows.json").write_text(json.dumps(rows) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
