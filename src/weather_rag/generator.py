"""Answer generation from retrieved context.

Backends
  anthropic   Claude (default claude-haiku-5-5, effort "low" to keep query->answer latency
              small). Server-side refusal fallbacks are enabled for models that have them.
  ollama      open model on this machine (default qwen3:8b), free.
  extractive  no LLM: a deterministic, templated digest of the top hits. Used when no
              Claude credentials are available, and as the no-LLM baseline in the report.

Both answers start from the timestamp of the newest evidence ("As of 17:05 UTC, ...")
as required by the brief, and cite evidence as [n].
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime

import requests

from .config import settings
from .retriever import Hit
from .schema import parse_iso

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a real-time severe weather advisory assistant for the United States.
You answer from a context of live National Weather Service (NWS) alerts and 15-minute precipitation/wind nowcasts that were ingested seconds to minutes ago.

Rules:
- Use only the numbered context items. Cite them as [n]. If the context does not contain the answer (for example road closures, which these feeds rarely report), say so plainly instead of guessing.
- Begin with "As of HH:MM UTC," using the issue time of the newest context item you rely on.
- Prefer the most recent items; an alert marked as expiring before the current time is no longer in effect.
- For likelihood questions (e.g. flash flooding in the next 30 minutes), combine active warnings/watches with the nowcast rainfall totals and state the likelihood in plain words (low / moderate / high) with the evidence.
- When a hazard is present, finish with the official precautionary actions from the alerts, briefly.
- Be concise: at most about 150 words. No preamble."""


@dataclass
class Answer:
    text: str
    backend: str
    model: str | None
    generate_ms: float
    usage: dict | None = None


def _hhmm(iso: str) -> str:
    return parse_iso(iso).strftime("%H:%M")


def format_context(hits: list[Hit], now: datetime) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        kind = {"nws_alert": "NWS alert", "road_event": "Road report"}.get(h.source, "Nowcast")
        meta = [kind]
        if p.get("event"):
            meta.append(p["event"])
        if p.get("severity"):
            meta.append(f"severity {p['severity']}")
        if p.get("message_type") and p["message_type"] != "Alert":
            meta.append(p["message_type"])
        meta.append(f"issued {_hhmm(h.event_time)} UTC ({h.age_s / 60:.0f} min ago)")
        if h.valid_until:
            meta.append(f"valid until {parse_iso(h.valid_until):%Y-%m-%d %H:%M} UTC")
        lines.append(f"[{i}] ({'; '.join(meta)})\n{h.text}")
    return "\n\n".join(lines)


def _user_message(question: str, hits: list[Hit], now: datetime, place: str | None) -> str:
    return (f"Current time: {now:%Y-%m-%d %H:%M:%S} UTC\n"
            f"User location: {place or 'not specified'}\n\n"
            f"Context:\n{format_context(hits, now) if hits else '(no matching alerts or nowcasts)'}\n\n"
            f"Question: {question}")


def extractive_answer(question: str, hits: list[Hit], now: datetime, place: str | None = None,
                      note: str = "") -> Answer:
    if not hits:
        text = (f"As of {now:%H:%M} UTC, no active NWS alert or recent nowcast matches "
                f"{place or 'this query'}.")
    else:
        newest = max(hits, key=lambda h: h.event_time)
        bullets = []
        for i, h in enumerate(hits[:5], 1):
            body = " ".join(h.text.split("\n", 1)[-1].split())   # drop the [title] header line
            snippet = body if len(body) <= 220 else body[:220].rsplit(" ", 1)[0] + " ..."
            bullets.append(f"[{i}] {h.title} (issued {_hhmm(h.event_time)} UTC): {snippet}")
        text = f"As of {_hhmm(newest.event_time)} UTC, the most relevant live updates are:\n" + "\n".join(bullets)
    if note:
        text += f"\n({note})"
    return Answer(text=text, backend="extractive", model=None, generate_ms=0.0)


class GenerationError(RuntimeError):
    """The model did not return a complete answer."""


def call_claude(message: str, model: str, effort: str) -> Answer:
    import anthropic

    client = anthropic.Anthropic()
    # Claude Haiku has no server-side refusal fallback
    extra = {} if "haiku" in model else {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    t0 = time.perf_counter()
    response = client.beta.messages.create(
        model=model, max_tokens=4000, output_config={"effort": effort}, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": message}], **extra)
    ms = (time.perf_counter() - t0) * 1000
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if response.stop_reason != "end_turn" or not text:
        raise GenerationError(f"{model} stopped with {response.stop_reason}")
    usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    return Answer(text=text, backend="anthropic", model=response.model, generate_ms=ms, usage=usage)


def call_ollama(message: str, model: str, think: bool = False, seed: int | None = None,
                num_ctx: int = 8192) -> Answer:
    options = {"num_ctx": num_ctx, "num_predict": 4000 if think else 1000}
    if seed is not None:
        options["seed"] = seed
    t0 = time.perf_counter()
    r = requests.post(f"{settings.ollama_url}/api/chat", timeout=600, json={
        "model": model, "stream": False, "think": think, "options": options, "keep_alive": "30m",
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": message}]})
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    body = r.json()
    text = body["message"]["content"].strip()
    usage = {"input_tokens": body.get("prompt_eval_count", 0), "output_tokens": body.get("eval_count", 0)}
    if body.get("done_reason") != "stop" or not text:
        raise GenerationError(f"{model} stopped with {body.get('done_reason')}")
    if usage["input_tokens"] + usage["output_tokens"] >= num_ctx:
        raise GenerationError(f"{model}: the prompt does not fit in {num_ctx} tokens")
    return Answer(text=text, backend="ollama", model=body["model"], generate_ms=ms, usage=usage)


def generate(question: str, hits: list[Hit], now: datetime, place: str | None = None,
             backend: str | None = None) -> Answer:
    backend = backend or settings.llm_backend
    if backend == "extractive":
        return extractive_answer(question, hits, now, place)
    message = _user_message(question, hits, now, place)
    if backend == "ollama":
        try:
            return call_ollama(message, settings.ollama_model)
        except (requests.RequestException, GenerationError) as e:
            log.warning("Ollama unavailable (%s); falling back to extractive answer", e)
            return extractive_answer(question, hits, now, place, note="LLM unavailable: Ollama")
    import anthropic
    try:
        return call_claude(message, settings.llm_model, settings.llm_effort)
    except GenerationError as e:
        note = str(e)
    except (anthropic.AuthenticationError, TypeError):  # TypeError: no credential source configured at all
        note = "no Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY"
    except anthropic.RateLimitError:
        note = "Claude rate limit reached"
    except anthropic.APIStatusError as e:
        note = f"Claude API error {e.status_code}"
    except anthropic.APIConnectionError:
        note = "Claude API unreachable"
    log.warning("LLM unavailable (%s); falling back to extractive answer", note)
    return extractive_answer(question, hits, now, place, note=f"LLM unavailable: {note}")
