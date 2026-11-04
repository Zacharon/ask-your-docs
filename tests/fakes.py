"""TEST-ONLY stand-ins for the models, so unit tests need no download.

These live under tests/ on purpose: the application cannot import them, and they set
is_real = False, which makes the report writers refuse to run. No number in the README
comes from them.
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Deterministic bag-of-words hashed into a vector. It has no notion of meaning."""

    name = "test-only-hash-embedder"
    is_real = False

    def __init__(self, dimensions: int = 4096) -> None:
        self.dimensions = dimensions
        self.unloads = 0

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in TOKEN.findall(text.lower()):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:4], "little") % self.dimensions] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self._vector(text) for text in texts])

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_passages(texts)

    def unload(self) -> None:
        self.unloads += 1


class OverlapReranker:
    """Scores by the number of distinct shared words."""

    name = "test-only-overlap-reranker"
    is_real = False

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        query_tokens = set(TOKEN.findall(query.lower()))
        return [float(len(query_tokens & set(TOKEN.findall(text.lower())))) for text in texts]

    def unload(self) -> None:
        pass
