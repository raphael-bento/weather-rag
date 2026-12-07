"""Split an event's text into retrieval chunks.

NWS alert texts are already structured in short paragraphs ("HAZARD...",
"IMPACT...", "* WHERE..."), so we pack whole paragraphs greedily up to
`max_chars` and only fall back to sentence splitting for an oversized paragraph.
Every chunk is prefixed with the event title (a "contextual header"): a chunk
like "IMPACT...Gusty winds could knock down tree limbs" is meaningless for
retrieval without knowing which alert and which area it belongs to.
"""
from __future__ import annotations

import re

from .schema import WeatherEvent

MAX_CHARS = 1000  # bge-small has a 512-token window (~2000 chars); keep well below


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?;])\s+", paragraph)
    out, buf = [], ""
    for s in sentences:
        if buf and len(buf) + 1 + len(s) > max_chars:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        out.append(buf)
    # a single "sentence" longer than max_chars is hard-cut
    return [piece[i:i + max_chars] for piece in out for i in range(0, len(piece), max_chars)]


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    pieces = []
    for p in filter(None, paragraphs):
        pieces.extend(_split_long(p, max_chars) if len(p) > max_chars else [p])
    chunks, buf = [], ""
    for p in pieces:
        if buf and len(buf) + 2 + len(p) > max_chars:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        chunks.append(buf)
    return chunks


def chunk_event(ev: WeatherEvent, max_chars: int = MAX_CHARS) -> list[str]:
    header = f"[{ev.title}]"
    return [f"{header}\n{c}" for c in split_text(ev.text, max_chars)]
