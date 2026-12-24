"""Score the saved answers with RAGAS, Claude Sonnet 5.5 as judge.

RAGAS needs its own environment (requirements-eval.txt):
    python scripts/judge_answers.py [--pilot]

Per answer: faithfulness and answer relevancy (RAGAS), and whether the answer says that
the information is not available. Finished scores are kept.
"""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path

os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from pydantic import BaseModel, Field
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/llm"
JUDGE, EFFORT, BUDGET = "claude-sonnet-5-5", "medium", 20.0
PRICE = (2.0, 10.0)
PARALLEL = 4


class Declines(BaseModel):
    declines: bool = Field(description="true if the answer says that what was asked is not reported or not available")


DECLINES_PROMPT = """A user asked a weather assistant a question. Decide if the assistant's answer says that what the user asked about is not reported, not active or not available in its data.
Answer true also when it says so and then mentions other alerts. Answer false when it answers the question from an alert, or only lists alerts without saying that the information is missing.

Question: {question}

Answer: {answer}"""


class ClaudeJudge(InstructorBaseRagasLLM):
    def __init__(self, client):
        self.client, self.used = client, [0, 0]

    def generate(self, prompt, response_model):
        return asyncio.run(self.agenerate(prompt, response_model))

    async def agenerate(self, prompt, response_model):
        r = await self.client.messages.parse(model=JUDGE, max_tokens=16000, output_config={"effort": EFFORT},
                                             messages=[{"role": "user", "content": prompt}], output_format=response_model)
        self.used[0] += r.usage.input_tokens
        self.used[1] += r.usage.output_tokens
        if r.model != JUDGE or r.stop_reason != "end_turn" or r.parsed_output is None:
            raise SystemExit(f"judge stopped with {r.stop_reason} from {r.model}")
        return r.parsed_output


class LocalEmbedding(BaseRagasEmbedding):
    def __init__(self):
        super().__init__()
        from fastembed import TextEmbedding
        self.model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(ROOT / "data/cache/fastembed"))

    def embed_text(self, text, **kwargs):
        return next(iter(self.model.embed([text]))).tolist()

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


def context_of(message):
    """Everything the model was given except the question: time, place and alerts."""
    return message.rsplit("\n\nQuestion: ", 1)[0]


async def score(row, answer, client, embeddings):
    judge = ClaudeJudge(client)
    faith = await Faithfulness(llm=judge).ascore(user_input=row["question"], response=answer["text"],
                                                 retrieved_contexts=[context_of(row["message"])])
    relevancy = await AnswerRelevancy(llm=judge, embeddings=embeddings).ascore(user_input=row["question"], response=answer["text"])
    declines = await judge.agenerate(DECLINES_PROMPT.format(question=row["question"], answer=answer["text"]), Declines)
    value = lambda m: None if math.isnan(m.value) else float(m.value)
    return {"id": answer["id"], "model": answer["model"], "run": answer["run"], "judge": JUDGE, "effort": EFFORT,
            "faithfulness": value(faith), "relevancy": value(relevancy), "declines": declines.declines,
            "input_tokens": judge.used[0], "output_tokens": judge.used[1],
            "cost": (judge.used[0] * PRICE[0] + judge.used[1] * PRICE[1]) / 1e6}


def spent():
    return sum(json.loads(line)["cost"] for f in OUT.glob("*.jsonl") for line in f.read_text().splitlines())


async def run(answers_path, scores_path, client, embeddings):
    rows = {r["id"]: r for r in json.loads((ROOT / "eval/llm_contexts.json").read_text())}
    read = lambda p: [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    done = {(s["id"], s["model"], s["run"]) for s in read(scores_path)}
    todo = [a for a in read(answers_path) if (a["id"], a["model"], a["run"]) not in done]
    with scores_path.open("a") as f:
        for i in range(0, len(todo), PARALLEL):
            if spent() >= BUDGET:
                raise SystemExit(f"stopped: {spent():.2f} dollars spent, the limit is {BUDGET:.0f}")
            for s in await asyncio.gather(*(score(rows[a["id"]], a, client, embeddings) for a in todo[i:i + PARALLEL])):
                f.write(json.dumps(s) + "\n")
            f.flush()
            print(f"{min(i + PARALLEL, len(todo))}/{len(todo)} answers scored, {spent():.2f} dollars so far", flush=True)


def main():
    import anthropic
    from dotenv import load_dotenv

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    prefix = "pilot_" if args.pilot else ""
    asyncio.run(run(OUT / f"{prefix}answers.jsonl", OUT / f"{prefix}scores.jsonl", anthropic.AsyncAnthropic(), LocalEmbedding()))


if __name__ == "__main__":
    main()
