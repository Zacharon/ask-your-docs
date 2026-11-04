"""Four ways to rank chunks: BM25, embeddings, hybrid (RRF), and hybrid plus rerank."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from . import config
from .bm25 import BM25
from .corpus import Chunk, fingerprint
from .errors import AskYourDocsError
from .models import Embedder, Reranker

MODES = ("bm25", "embeddings", "hybrid", "hybrid+rerank")


def reciprocal_rank_fusion(rankings: Iterable[Sequence[int]], k: int = config.RRF_K) -> list[int]:
    """Merge ranked lists by summing 1 / (k + rank). Ties break by index, for stable output."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def build_vectors(chunks: list[Chunk], embedder: Embedder, use_store: bool = True) -> tuple[np.ndarray, bool]:
    """Return chunk vectors, reusing the stored ones if corpus and model are unchanged.

    The second value says whether the store was reused. Only real models use the store.
    """
    key = fingerprint(chunks, embedder.name)
    path = config.INDEX_DIR / "vectors.npz"
    use_store = use_store and embedder.is_real
    if use_store and path.exists():
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["key"]) == key:
                return stored["vectors"], True
    vectors = embedder.embed_passages([chunk.text for chunk in chunks])
    if use_store:
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, vectors=vectors, key=np.array(key))
    return vectors, False


class Retriever:
    """Holds the indexes. Query vectors are passed in, so the embedder can be unloaded first."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, reranker: Reranker) -> None:
        if len(chunks) != len(vectors):
            raise AskYourDocsError("stored vectors do not match the corpus; run the build again")
        self.chunks = chunks
        self.vectors = vectors
        self.reranker = reranker
        self.bm25 = BM25([chunk.text for chunk in chunks])

    def rank_bm25(self, query: str) -> list[int]:
        return self.bm25.rank(query)

    def rank_embeddings(self, query_vector: np.ndarray) -> list[int]:
        similarity = self.vectors @ query_vector
        return [int(i) for i in np.argsort(-similarity, kind="stable")]

    def confidence(self, query_vector: np.ndarray) -> float:
        """Best cosine similarity to any chunk. This drives the not-found decision."""
        return float((self.vectors @ query_vector).max())

    def rank_hybrid(self, query: str, query_vector: np.ndarray) -> list[int]:
        return reciprocal_rank_fusion(
            [
                self.rank_bm25(query)[: config.CANDIDATES],
                self.rank_embeddings(query_vector)[: config.CANDIDATES],
            ]
        )

    def rank_reranked(self, query: str, query_vector: np.ndarray) -> tuple[list[int], list[float]]:
        """Rerank the fused candidates. Returns indices and their logits, best first."""
        candidates = self.rank_hybrid(query, query_vector)[: config.CANDIDATES]
        logits = self.reranker.score(query, [self.chunks[i].text for i in candidates])
        order = sorted(range(len(candidates)), key=lambda j: (-logits[j], candidates[j]))
        return [candidates[j] for j in order], [logits[j] for j in order]
