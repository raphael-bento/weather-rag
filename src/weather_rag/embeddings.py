"""Local sentence embeddings with fastembed (ONNX runtime, CPU, no torch).

Default model BAAI/bge-small-en-v1.5: 384 dimensions, ~130 MB, a good
speed/quality trade-off for a streaming indexer that has to keep up with the feed.
`query_embed` adds the instruction prefix bge expects for queries.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # harmless on Windows without Developer Mode

import numpy as np
from fastembed import TextEmbedding

from .config import settings

log = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embed_model
        log.info("loading embedding model %s (downloaded on first use) ...", self.model_name)
        self._m = TextEmbedding(self.model_name, cache_dir=str(settings.cache_dir / "fastembed"))
        self.dim = len(next(iter(self._m.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        """Embed in length-sorted order (less padding per ONNX batch), return in input order.

        Cost grows with token length (attention is quadratic and a batch is padded to its
        longest text): on a 16-core laptop CPU bge-small runs ~240 texts/s at 100 chars but
        ~18 texts/s at 1000 chars.
        """
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = list(self._m.embed([texts[i] for i in order], batch_size=batch_size))
        out: list[list[float]] = [None] * len(texts)  # type: ignore[list-item]
        for pos, i in enumerate(order):
            out[i] = vecs[pos].tolist()
        return out

    def embed_query(self, text: str) -> list[float]:
        v: np.ndarray = next(iter(self._m.query_embed(text)))
        return v.tolist()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
