"""The application core. The CLI, the demo and the eval all call these same methods."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import config
from .answer import Answer, answer_question, require_question
from .corpus import Chunk, load_corpus
from .models import Embedder, FastEmbedEmbedder, FastEmbedReranker, Reranker
from .retrieval import Retriever, build_vectors


class Engine:
    """Corpus plus models. Holds at most one model in memory at any point."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, reranker: Reranker) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker
        self._retriever: Retriever | None = None
        self.reused_store = False

    def retriever(self) -> Retriever:
        if self._retriever is None:
            vectors, self.reused_store = build_vectors(self.chunks, self.embedder)
            self._retriever = Retriever(self.chunks, vectors, self.reranker)
        return self._retriever

    def embed_queries(self, questions: Sequence[str]) -> np.ndarray:
        """Embed a batch of questions, then free the embedder before anything else loads."""
        self.retriever()
        vectors = self.embedder.embed_queries(list(questions))
        self.embedder.unload()
        return vectors

    def build(self) -> dict:
        self.retriever()
        self.embedder.unload()
        return {
            "documents": len({chunk.file for chunk in self.chunks}),
            "sections": len(self.chunks),
            "embedder": self.embedder.name,
            "reranker": self.reranker.name,
            "vectors_reused": self.reused_store,
            "model_cache_mb": cache_size_mb(),
        }

    def ask_many(
        self, questions: Sequence[str], threshold: float = config.NOT_FOUND_THRESHOLD, use_llm: bool = False
    ) -> list[Answer]:
        questions = [require_question(q) for q in questions]
        query_vectors = self.embed_queries(questions)
        retriever = self.retriever()
        answers = []
        for question, vector in zip(questions, query_vectors):
            order, logits = retriever.rank_reranked(question, vector)
            answers.append(
                answer_question(
                    question,
                    [self.chunks[i] for i in order],
                    logits,
                    self.reranker,
                    retriever.confidence(vector),
                    threshold,
                    use_llm,
                )
            )
        self.reranker.unload()
        return answers

    def ask(self, question: str, use_llm: bool = False) -> Answer:
        return self.ask_many([question], use_llm=use_llm)[0]


def cache_size_mb() -> float:
    cache = config.model_cache_dir()
    if not cache.is_dir():
        return 0.0
    # Skip symlinks: the Hugging Face cache links snapshot files to blobs, and following
    # the links counts each model twice.
    total = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file() and not p.is_symlink())
    return round(total / 1_000_000, 1)


def make_engine() -> Engine:
    """The real system: fastembed models on the committed corpus."""
    return Engine(load_corpus(config.CORPUS_DIR), FastEmbedEmbedder(), FastEmbedReranker())
