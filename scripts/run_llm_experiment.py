"""LLM comparison (question 4 of the plan): Qwen3 8B, Claude Haiku 5.5 and no LLM.

    python scripts/run_llm_experiment.py contexts            retrieve the alerts once, same for every model
    python scripts/run_llm_experiment.py answer qwen         3 runs; also: haiku, extractive
    python scripts/run_llm_experiment.py answer qwen --pilot 3 questions, 1 run, separate file
    python scripts/run_llm_experiment.py blind               20 answers without model names, to score by hand
    python scripts/run_llm_experiment.py summary             after scripts/judge_answers.py

There is no fallback: if a model fails, the run stops. Finished answers are kept, so the
same command continues where it stopped.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_eval as se
from check_live_alerts import ROOT

OUT = ROOT / "results/llm"
CONTEXTS = ROOT / "eval/llm_contexts.json"
MODELS = {"qwen": "qwen3:8b", "haiku": "claude-haiku-5-5", "extractive": None}
EFFORT, QWEN_THINKS, RUNS = "low", False, 3
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}   # dollars per million tokens
BUDGET = 20.0
PILOT = ("B07", "B26", "B37")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def cost(model, usage):
    if model not in PRICE:
        return 0.0
    return (usage["input_tokens"] * PRICE[model][0] + usage["output_tokens"] * PRICE[model][1]) / 1e6


def spent():
    return sum(r["cost"] for f in OUT.glob("*.jsonl") for r in read_jsonl(f))


def check_budget():
    if spent() >= BUDGET:
        raise SystemExit(f"stopped: {spent():.2f} dollars spent, the limit is {BUDGET:.0f}")


def citations(text):
    """Numbers of the context items cited in the answer: [1], [1, 3], [1-3]."""
    found = set()
    for group in re.findall(r"\[(\d+(?:\s*[,\-\u2013]\s*\d+)*)\]", text):
        for part in group.split(","):
            ends = [int(n) for n in re.findall(r"\d+", part)]
            found.update(range(ends[0], ends[-1] + 1))
    return found


def build_contexts():
    from datetime import timezone

    from qdrant_client import QdrantClient, models
    from run_search_experiments import STAMP, Corpus, embed, load

    from weather_rag.generator import _user_message, extractive_answer
    from weather_rag.retriever import RetrievalParams, Retriever
    from weather_rag.schema import parse_iso
    from weather_rag.sources import nws
    from weather_rag.vector_store import VectorStore, point_id

    questions = json.loads((ROOT / "eval/questions_llm.json").read_text())
    features = load("history", STAMP)
    search = embed(Corpus(features))
    corpus, zones = search.c, {z for q in questions for z in q["zones"]}
    store = VectorStore(QdrantClient(":memory:"), "llm_eval")
    store.ensure_collection(search.dense.shape[1])
    points = []
    for f in features:
        alert_id = f["properties"]["id"]
        if not zones & corpus.alerts[alert_id]["zones"]:
            continue
        ev, ids = nws.feature_to_event(f, parse_iso(f["properties"]["sent"])), corpus.chunks_of[alert_id]
        for i, c in enumerate(ids):
            payload = store.build_payload(ev, corpus.chunks[c], i, len(ids), ev.ingest_time)
            if alert_id in corpus.replaced:
                payload["superseded_at_ts"] = int(corpus.replaced[alert_id])
            points.append(models.PointStruct(id=point_id(ev.event_id, i), vector=search.dense[c].tolist(), payload=payload))
    store.upsert(points)
    retriever = Retriever(store)
    rows = []
    for q in questions:
        now = parse_iso(q["time"]).astimezone(timezone.utc)
        hits = retriever.retrieve(q["question"], zones=q["zones"], now=now, params=RetrievalParams(clock_skew_s=0))
        ids = [h.payload["alert_id"] for h in hits]
        if not set(ids) <= {*q["correct"], *q["wrong"], *q["not_scored"]}:
            raise SystemExit(f"{q['id']}: retrieved an alert that is not live")
        rows.append({"id": q["id"], "kind": q["kind"], "office": q["office"], "question": q["question"],
                     "correct_items": [n for n, a in enumerate(ids, 1) if a in q["correct"]], "alert_ids": ids,
                     "message": _user_message(q["question"], hits, now, q["place"]),
                     "extractive": extractive_answer(q["question"], hits, now, q["place"]).text})
    CONTEXTS.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(rows)} contexts, {sum(bool(r['correct_items']) for r in rows)} contain a correct alert, "
          f"longest message {max(len(r['message']) for r in rows)} characters")


def ask(name, row, run):
    from weather_rag import generator
    if name == "extractive":
        return generator.Answer(text=row["extractive"], backend="extractive", model=None, generate_ms=0.0)
    if name == "qwen":
        return generator.call_ollama(row["message"], MODELS[name], think=QWEN_THINKS, seed=run)
    return generator.call_claude(row["message"], MODELS[name], EFFORT)


def answer(name, pilot, ask=ask):
    path = OUT / ("pilot_answers.jsonl" if pilot else "answers.jsonl")
    rows = [r for r in json.loads(CONTEXTS.read_text()) if not pilot or r["id"] in PILOT]
    runs = 1 if pilot or name == "extractive" else RUNS
    done = {(r["model"], r["id"], r["run"]) for r in read_jsonl(path)}
    OUT.mkdir(parents=True, exist_ok=True)
    if name != "extractive":
        ask(name, rows[0], 0)   # not counted: loads the model
    with path.open("a") as f:
        for run in range(1, runs + 1):
            for row in rows:
                if (name, row["id"], run) in done:
                    continue
                check_budget()
                a = ask(name, row, run)
                if a.model != MODELS[name]:
                    raise SystemExit(f"{row['id']}: asked {MODELS[name]}, answered by {a.model}")
                usage = a.usage or {"input_tokens": 0, "output_tokens": 0}
                f.write(json.dumps({"id": row["id"], "model": name, "run": run, "model_id": a.model,
                                    "effort": EFFORT if name == "haiku" else None,
                                    "thinking": QWEN_THINKS if name == "qwen" else None, "text": a.text,
                                    "ms": round(a.generate_ms), **usage, "cost": cost(a.model, usage)}) + "\n")
                f.flush()
    mine = [r for r in read_jsonl(path) if r["model"] == name]
    print(f"{name}: {len(mine)} answers, median {np.median([r['ms'] for r in mine]) / 1000:.1f} s, "
          f"{sum(r['cost'] for r in mine):.4f} dollars")


def blind():
    """10 questions with an answer, the first Qwen and Haiku answer to each, in random order."""
    rng = random.Random(42)
    rows = {r["id"]: r for r in json.loads(CONTEXTS.read_text())}
    answers = {(r["id"], r["model"]): r for r in read_jsonl(OUT / "answers.jsonl") if r["run"] == 1}
    chosen = rng.sample(sorted(i for i, r in rows.items() if r["kind"] == "answer"), 10)
    items = [(i, m) for i in chosen for m in ("qwen", "haiku")]
    rng.shuffle(items)
    sheet, key = [], {}
    for n, (i, m) in enumerate(items, 1):
        key[f"S{n:02d}"] = {"id": i, "model": m}
        sheet.append({"code": f"S{n:02d}", "message": rows[i]["message"], "answer": answers[i, m]["text"]})
    (OUT / "blind_sheet.json").write_text(json.dumps(sheet, indent=1, ensure_ascii=False) + "\n")
    (OUT / "blind_key.json").write_text(json.dumps(key, indent=1) + "\n")


def per_question(rows, model, field, ids):
    """Mean over the runs of each question; None when no run has a value."""
    out = []
    for i in ids:
        v = [r[field] for r in rows if r["model"] == model and r["id"] == i and r[field] is not None]
        out.append(float(np.mean(v)) if v else None)
    return out


def summarize(contexts, answers, scores, human=None):
    by_id = {c["id"]: c for c in contexts}
    score = {(s["id"], s["model"], s["run"]): s for s in scores}
    rows = []
    for a in answers:
        s, c = score[a["id"], a["model"], a["run"]], by_id[a["id"]]
        rows.append({**a, "faithfulness": s["faithfulness"], "relevancy": s["relevancy"], "declines": float(s["declines"]),
                     "cites_correct": float(bool(citations(a["text"]) & set(c["correct_items"])))})
    can = [c["id"] for c in contexts if c["kind"] == "answer"]
    cannot = [c["id"] for c in contexts if c["kind"] != "answer"]
    mean = lambda v: round(float(np.mean([x for x in v if x is not None])), 4) if any(x is not None for x in v) else None
    out = {"models": {}}
    for m in dict.fromkeys(a["model"] for a in answers):
        mine = [r for r in rows if r["model"] == m]
        out["models"][m] = {
            "answers": len(mine), "without_faithfulness_score": sum(r["faithfulness"] is None for r in mine),
            "faithfulness": mean(per_question(rows, m, "faithfulness", can)),
            "relevancy": mean(per_question(rows, m, "relevancy", can)),
            "cites_a_correct_alert": mean(per_question(rows, m, "cites_correct", can)),
            "wrongly_declines": mean(per_question(rows, m, "declines", can)),
            "correctly_declines": mean(per_question(rows, m, "declines", cannot)),
            "median_s": round(float(np.median([r["ms"] for r in mine])) / 1000, 2),
            "p95_s": round(float(np.percentile([r["ms"] for r in mine], 95)) / 1000, 2),
            "dollars_per_1000_answers": round(1000 * float(np.mean([r["cost"] for r in mine])), 3)}
    q, h = per_question(rows, "qwen", "faithfulness", can), per_question(rows, "haiku", "faithfulness", can)
    pairs = [(x - y, by_id[i]["office"]) for x, y, i in zip(q, h, can) if x is not None and y is not None]
    ci = se.office_bootstrap([d for d, _ in pairs], [o for _, o in pairs])
    out["qwen_minus_haiku_faithfulness"] = {**ci, "verdict": se.verdict(ci)}
    if human:
        judged = {(r["id"], r["model"]): r["faithfulness"] for r in rows if r["run"] == 1}
        both = [(k["model"], judged[k["id"], k["model"]], k["score"] / 2) for k in human if judged[k["id"], k["model"]] is not None]
        gap = {m: float(np.mean([j - x for mm, j, x in both if mm == m])) for m in ("qwen", "haiku")}
        out["judge_check"] = {"answers": len(both), "mean_absolute_difference": round(float(np.mean([abs(j - x) for _, j, x in both])), 3),
                              "judge_minus_human": {m: round(v, 3) for m, v in gap.items()},
                              "kinder_to_haiku_by": round(gap["haiku"] - gap["qwen"], 3)}
    return out


def summary():
    human = OUT / "human_scores.json"
    key = json.loads((OUT / "blind_key.json").read_text()) if human.exists() else {}
    marks = [{**key[c], "score": s} for c, s in json.loads(human.read_text()).items()] if human.exists() else None
    out = summarize(json.loads(CONTEXTS.read_text()), read_jsonl(OUT / "answers.jsonl"), read_jsonl(OUT / "scores.jsonl"), marks)
    out["total_dollars"] = round(spent(), 2)
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("contexts", "answer", "blind", "summary"))
    ap.add_argument("model", nargs="?", choices=tuple(MODELS))
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if args.stage == "answer":
        if not args.model:
            ap.error("answer needs a model")
        answer(args.model, args.pilot)
    else:
        {"contexts": build_contexts, "blind": blind, "summary": summary}[args.stage]()


if __name__ == "__main__":
    main()
