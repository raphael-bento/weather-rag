"""RAGAS scoring with a stand-in judge. Runs only where requirements-eval.txt is installed."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("ragas")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import judge_answers as ja


class FakeClient:
    """Three statements, two of them supported; every generated question equals the original."""

    def __init__(self, model=ja.JUDGE, stop="end_turn"):
        self.calls, self.model, self.stop = [], model, stop
        self.messages = NS(parse=self.parse)

    async def parse(self, **kw):
        self.calls.append(kw)
        name, make = kw["output_format"].__name__, kw["output_format"].model_validate
        out = {"StatementGeneratorOutput": {"statements": ["a", "b", "c"]},
               "NLIStatementOutput": {"statements": [{"statement": s, "reason": "", "verdict": v} for s, v in zip("abc", (1, 1, 0))]},
               "AnswerRelevanceOutput": {"question": "is it safe?", "noncommittal": 0},
               "Declines": {"declines": False}}[name]
        return NS(model=self.model, stop_reason=self.stop, usage=NS(input_tokens=1000, output_tokens=100), parsed_output=make(out))


class FakeEmbedding(ja.BaseRagasEmbedding):
    def embed_text(self, text, **kw):
        return [1.0, 0.0] if text == "is it safe?" else [0.0, 1.0]

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)


ROW = {"id": "B01", "question": "is it safe?", "message": "Current time: 12:00\n\nContext:\n[1] gale\n\nQuestion: is it safe?"}
ANSWER = {"id": "B01", "model": "qwen", "run": 1, "text": "No [1]"}


def test_scores_and_cost():
    client = FakeClient()
    s = asyncio.run(ja.score(ROW, ANSWER, client, FakeEmbedding()))
    assert s["faithfulness"] == pytest.approx(2 / 3) and s["relevancy"] == pytest.approx(1) and s["declines"] is False
    assert len(client.calls) == 6 and s["cost"] == pytest.approx((6000 * 2 + 600 * 10) / 1e6)
    assert all(c["model"] == "claude-sonnet-5-5" and "temperature" not in c for c in client.calls)


def test_judge_sees_the_time_and_alerts_and_never_the_model_name():
    client = FakeClient()
    asyncio.run(ja.score(ROW, ANSWER, client, FakeEmbedding()))
    prompts = [c["messages"][0]["content"] for c in client.calls]
    assert "Current time: 12:00" in prompts[1] and "gale" in prompts[1]
    assert not any("qwen" in p.lower() for p in prompts)


@pytest.mark.parametrize("bad", [{"stop": "refusal"}, {"stop": "max_tokens"}, {"model": "claude-opus-5-5"}])
def test_judge_failure_stops_the_run(bad):
    with pytest.raises(SystemExit):
        asyncio.run(ja.score(ROW, ANSWER, FakeClient(**bad), FakeEmbedding()))


def test_scoring_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(ja, "ROOT", tmp_path), monkeypatch.setattr(ja, "OUT", tmp_path)
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval/llm_contexts.json").write_text(json.dumps([ROW]))
    answers = [{**ANSWER, "run": n, "cost": 0} for n in range(1, 7)]
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers[:3]))
    go = lambda c: asyncio.run(ja.run(tmp_path / "answers.jsonl", tmp_path / "scores.jsonl", c, FakeEmbedding()))
    go(FakeClient())
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(a) + "\n" for a in answers))
    second = FakeClient()
    go(second)
    assert len(second.calls) == 18
    assert [json.loads(x)["run"] for x in (tmp_path / "scores.jsonl").read_text().splitlines()] == [1, 2, 3, 4, 5, 6]
