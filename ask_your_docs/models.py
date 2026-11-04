"""Pluggable embedder and reranker, plus the real fastembed (ONNX, CPU) versions.

Any object with the same methods can be plugged in. The real models load lazily and
can be unloaded, so that only one is in memory at a time on a small machine.
"""

from __future__ import annotations

import gc
from typing import Protocol, Sequence

import numpy as np

from . import config
from .errors import AskYourDocsError


class Embedder(Protocol):
    name: str
    is_real: bool

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...
    def unload(self) -> None: ...


class Reranker(Protocol):
    name: str
    is_real: bool

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...
    def unload(self) -> None: ...


def _load_failure(model: str, error: Exception) -> AskYourDocsError:
    return AskYourDocsError(
        f"could not load model {model}: {error}. The first run downloads it from Hugging Face, "
        "so check the network connection and free disk and memory."
    )


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class FastEmbedEmbedder:
    # From the model card: bge-*-v1.5 recommends this prefix for short queries and none
    # for passages. fastembed 0.9.1's query_embed does not add it, so it is added here.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
    is_real = True

    def __init__(self, name: str = config.EMBED_MODEL) -> None:
        self.name = name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    self.name, cache_dir=str(config.model_cache_dir()), threads=config.THREADS
                )
            except Exception as error:  # fastembed raises many types here (network, disk, ONNX).
                raise _load_failure(self.name, error) from error
        return self._model

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._load().embed(list(texts), batch_size=config.EMBED_BATCH)
        return _normalize(np.array(list(vectors), dtype=np.float32))

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([self.QUERY_PREFIX + text for text in texts])

    def unload(self) -> None:
        self._model = None
        gc.collect()


class FastEmbedReranker:
    is_real = True

    def __init__(self, name: str = config.RERANK_MODEL) -> None:
        self.name = name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._model = TextCrossEncoder(
                    self.name, cache_dir=str(config.model_cache_dir()), threads=config.THREADS
                )
            except Exception as error:
                raise _load_failure(self.name, error) from error
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._load().rerank(query, list(texts), batch_size=config.RERANK_BATCH)]

    def unload(self) -> None:
        self._model = None
        gc.collect()
