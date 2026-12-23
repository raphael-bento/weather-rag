"""LLM comparison code, checked with stand-ins for the models (no network, no cost)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_llm_experiment as ex

from weather_rag import generator
from weather_rag.schema import utcnow


@pytest.fixture
def ollama(monkeypatch):
    calls, body = [], {"model": "qwen3:8b", "message": {"content": " As of 12:00 UTC [1] "}, "done_reason": "stop",
                       "prompt_eval_count": 900, "eval_count": 60}

    def post(url, json, timeout):
        calls.append(json)
        return NS(raise_for_status=lambda: None, json=lambda: body)
    monkeypatch.setattr(generator.requests, "post", post)
    return calls, body


@pytest.fixture
def claude(monkeypatch):
    calls = []
    reply = NS(stop_reason="end_turn", model="claude-haiku-5-5", usage=NS(input_tokens=1000, output_tokens=200),
               content=[NS(type="thinking"), NS(type="text", text="As of 12:00 UTC [2]")])
    import anthropic
    create = lambda **kw: calls.append(kw) or reply
    monkeypatch.setattr(anthropic, "Anthropic", lambda: NS(beta=NS(messages=NS(create=create))))
    return calls, reply


def test_ollama_request_and_answer(ollama):
    calls, _ = ollama
    a = generator.call_ollama("question", "qwen3:8b", seed=2)
    assert (a.text, a.model, a.usage) == ("As of 12:00 UTC [1]", "qwen3:8b", {"input_tokens": 900, "output_tokens": 60})
    assert calls[0]["think"] is False and calls[0]["options"]["seed"] == 2
    assert calls[0]["messages"][0]["content"] == generator.SYSTEM_PROMPT


@pytest.mark.parametrize("change", [{"done_reason": "length"}, {"message": {"content": ""}}, {"prompt_eval_count": 8190}])
def test_ollama_incomplete_answers_are_errors(ollama, change):
    ollama[1].update(change)
    with pytest.raises(generator.GenerationError):
        generator.call_ollama("question", "qwen3:8b")


def test_haiku_has_no_fallback_and_no_temperature(claude):
    calls, reply = claude
    a = generator.call_claude("question", "claude-haiku-5-5", "low")
    assert a.text == "As of 12:00 UTC [2]" and a.model == "claude-haiku-5-5"
    assert calls[0]["output_config"] == {"effort": "low"} and calls[0]["system"] == generator.SYSTEM_PROMPT
    assert not {"fallbacks", "betas", "temperature"} & set(calls[0])
    reply.stop_reason = "refusal"
    with pytest.raises(generator.GenerationError):
        generator.call_claude("question", "claude-haiku-5-5", "low")


def test_live_system_still_answers_when_ollama_is_down(monkeypatch):
    def down(*a, **k):
        raise generator.requests.ConnectionError()
    monkeypatch.setattr(generator.requests, "post", down)
    a = generator.generate("q", [], utcnow(), "Miami", backend="ollama")
    assert a.backend == "extractive" and "Ollama" in a.text


def test_citations():
    assert ex.citations("Rain [1], wind [2, 4] and [6][7], fog [9-11]. In [2026-12-20T] none") == {1, 2, 4, 6, 7, 9, 10, 11}


def context(i, kind="answer", correct=(1,)):
    return {"id": i, "kind": kind, "office": i, "message": f"m {i}\n\nQuestion: q", "question": "q",
            "correct_items": list(correct) if kind == "answer" else [], "extractive": f"text {i}"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "OUT", tmp_path / "llm")
    monkeypatch.setattr(ex, "CONTEXTS", tmp_path / "contexts.json")
    rows = [context(f"B{n:02d}", "answer" if n <= 12 else "no_alert") for n in range(1, 15)]
    (tmp_path / "contexts.json").write_text(json.dumps(rows))
    return tmp_path / "llm"


def reply(name, row, run):
    return generator.Answer(f"{name} {row['id']} {run}", name, ex.MODELS[name], 1500.0, {"input_tokens": 1_000_000, "output_tokens": 100_000})


def test_answers_resume_without_repeats(folder):
    def breaks(name, row, run):
        if (row["id"], run) == ("B05", 2):
            raise generator.GenerationError("stop")
        return reply(name, row, run)
    with pytest.raises(generator.GenerationError):
        ex.answer("haiku", False, ask=breaks)
    assert len(ex.read_jsonl(folder / "answers.jsonl")) == 18
    ex.answer("haiku", False, ask=reply)
    rows = ex.read_jsonl(folder / "answers.jsonl")
    assert len({(r["id"], r["run"]) for r in rows}) == len(rows) == 42
    assert rows[0]["cost"] == pytest.approx(0.15) and rows[0]["effort"] == "low"


def test_another_model_stops_the_run(folder):
    other = lambda name, row, run: generator.Answer("x", "anthropic", "claude-opus-5-5", 1.0, None)
    with pytest.raises(SystemExit, match="answered by claude-opus-5-5"):
        ex.answer("haiku", False, ask=other)


def test_budget_stops_the_run(folder, monkeypatch):
    monkeypatch.setattr(ex, "BUDGET", 0.5)
    with pytest.raises(SystemExit, match="limit"):
        ex.answer("haiku", False, ask=reply)
    assert len(ex.read_jsonl(folder / "answers.jsonl")) == 4


def test_blind_sheet_hides_the_model(folder):
    for m in ("qwen", "haiku"):
        ex.answer(m, False, ask=lambda name, row, run: generator.Answer(f"answer {row['id']}", name, ex.MODELS[name], 1.0, None))
    ex.blind()
    sheet, key = (json.loads((folder / f"blind_{n}.json").read_text()) for n in ("sheet", "key"))
    assert len(sheet) == 20 and "qwen" not in json.dumps(sheet) and "haiku" not in json.dumps(sheet)
    assert sorted(k["model"] for k in key.values()) == ["haiku"] * 10 + ["qwen"] * 10
    assert len({k["id"] for k in key.values()}) == 10


def made_up(gap):
    contexts = [context(f"B{n:02d}", "answer" if n <= 32 else "no_alert") for n in range(1, 41)]
    answers, scores = [], []
    for c in contexts:
        for m, runs, f in (("qwen", 3, 0.9 - gap), ("haiku", 3, 0.9), ("extractive", 1, 1.0)):
            for run in range(1, runs + 1):
                ident = {"id": c["id"], "model": m, "run": run}
                answers.append({**ident, "text": "yes [1]" if m != "qwen" else "yes [2]", "ms": 1000 * run, "cost": 0.001})
                scores.append({**ident, "faithfulness": f + 0.02 * (run - 2), "relevancy": 0.5, "declines": c["kind"] != "answer" and m != "qwen"})
    return contexts, answers, scores


def test_summary_finds_a_built_in_difference():
    contexts, answers, scores = made_up(0.2)
    scores[0]["faithfulness"] = None
    out = ex.summarize(contexts, answers, scores)
    d = out["qwen_minus_haiku_faithfulness"]
    assert d["mean"] == pytest.approx(-0.2, abs=0.002) and d["verdict"] == "hurts" and d["n"] == 32
    q, h = out["models"]["qwen"], out["models"]["haiku"]
    assert (q["cites_a_correct_alert"], h["cites_a_correct_alert"]) == (0, 1)
    assert (q["correctly_declines"], h["correctly_declines"], h["wrongly_declines"]) == (0, 1, 0)
    assert q["without_faithfulness_score"] == 1 and h["median_s"] == 2 and h["dollars_per_1000_answers"] == 1
    assert ex.summarize(*made_up(0))["qwen_minus_haiku_faithfulness"]["verdict"] == "no clear difference"


def test_each_question_is_the_mean_of_its_runs():
    rows = [{"id": "B01", "model": "qwen", "run": n, "f": v} for n, v in ((1, 0.0), (2, None), (3, 1.0))]
    rows += [{"id": "B02", "model": "qwen", "run": 1, "f": None}, {"id": "B01", "model": "haiku", "run": 1, "f": 9.0}]
    assert ex.per_question(rows, "qwen", "f", ["B01", "B02"]) == [0.5, None]


def test_judge_check_shows_who_is_favoured():
    contexts, answers, scores = made_up(0)
    human = [{"id": f"B{n:02d}", "model": m, "score": 2 if m == "qwen" else 1} for n in range(1, 11) for m in ("qwen", "haiku")]
    check = ex.summarize(contexts, answers, scores, human)["judge_check"]
    assert check["judge_minus_human"] == {"qwen": pytest.approx(-0.12), "haiku": pytest.approx(0.38)}
    assert check["kinder_to_haiku_by"] == pytest.approx(0.5) and check["answers"] == 20
