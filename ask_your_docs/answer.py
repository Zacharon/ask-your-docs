"""Turn retrieved chunks into an answer: extractive by default, or not found."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import config
from .corpus import Chunk
from .errors import AskYourDocsError
from .llm import generate_answer
from .models import Reranker

NOT_FOUND = "not found in the docs"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`])")
INLINE_MARKUP = re.compile(r"[*_]{1,2}")


def split_sentences(body: str) -> list[str]:
    """Split a section body into sentences. Each list item counts as one."""
    sentences: list[str] = []
    in_fence = False
    for block in re.split(r"\n\s*\n", body):
        if block.lstrip().startswith("```"):
            in_fence = not in_fence if block.count("```") % 2 else in_fence
            continue
        if in_fence:
            continue
        for line in block.splitlines() if re.match(r"\s*([-*]|\d+\.)\s", block) else [" ".join(block.split())]:
            line = re.sub(r"^\s*([-*]|\d+\.)\s+", "", line).strip()
            sentences.extend(part.strip() for part in SENTENCE_END.split(line) if part.strip())
    return sentences


@dataclass
class Answer:
    question: str
    status: str  # "answered" or "not_found"
    text: str
    citations: list[str] = field(default_factory=list)
    confidence: float = 0.0
    threshold: float = 0.0
    generator: str = "extractive"
    sentences: list[dict] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "status": self.status,
            "answer": self.text,
            "citations": self.citations,
            "confidence": shown_confidence(self.confidence),
            "threshold": self.threshold,
            "generator": self.generator,
            "sentences": self.sentences,
            "retrieved": self.retrieved,
            "note": self.note,
        }


def shown_confidence(value: float) -> float:
    """Three decimals, rounded down. Plain rounding could print a refused score as equal
    to a threshold it fell below, such as 0.6216 as 0.622."""
    return math.floor(value * 1000) / 1000


def extract(question: str, ranked: list[Chunk], reranker: Reranker) -> list[dict]:
    """Pick the sentences from the top chunks that the cross-encoder scores highest.

    Every sentence is copied word for word from the corpus, with its source. The
    heading is scored with the sentence because a sentence alone can lose its subject.
    """
    pool = [
        (rank, position, chunk, sentence)
        for rank, chunk in enumerate(ranked[: config.ANSWER_CHUNKS])
        for position, sentence in enumerate(split_sentences(chunk.body))
    ]
    if not pool:
        return []
    scores = reranker.score(question, [f"{p[2].section}: {p[3]}" for p in pool])
    best = max(scores)
    # The top section may always contribute. Other sections must score close to the best
    # sentence, so that the answer is not padded with unrelated text.
    eligible = [i for i in range(len(pool)) if pool[i][0] == 0 or scores[i] >= best - config.SENTENCE_MARGIN]
    chosen = sorted(eligible, key=lambda i: (-scores[i], i))[: config.ANSWER_MAX_SENTENCES]
    return [
        {"text": pool[i][3], "citation": pool[i][2].citation, "section": pool[i][2].section}
        for i in sorted(chosen, key=lambda i: (pool[i][0], pool[i][1]))
    ]


def answer_question(
    question: str,
    ranked: list[Chunk],
    logits: list[float],
    reranker: Reranker,
    confidence: float,
    threshold: float = config.NOT_FOUND_THRESHOLD,
    use_llm: bool = False,
) -> Answer:
    """The single answer path behind the CLI, the demo and the eval."""
    retrieved = [
        {"citation": chunk.citation, "section": chunk.section, "score": round(logit, 3)}
        for chunk, logit in list(zip(ranked, logits))[:5]
    ]
    base = {"question": question, "confidence": confidence, "threshold": threshold, "retrieved": retrieved}
    if not logits or confidence < threshold:
        return Answer(status="not_found", text=NOT_FOUND, **base)

    sentences = extract(question, ranked, reranker)
    if not sentences:
        return Answer(status="not_found", text=NOT_FOUND, **base)
    citations = list(dict.fromkeys(s["citation"] for s in sentences))
    text = " ".join(f"{s['text']} [{s['citation']}]" for s in sentences)
    extractive = Answer(status="answered", text=text, citations=citations, sentences=sentences, **base)
    if not use_llm:
        return extractive

    context = ranked[: config.ANSWER_CHUNKS]
    generated = generate_answer(question, context)
    if generated.text.strip().rstrip(".").lower() == NOT_FOUND:
        return Answer(status="not_found", text=NOT_FOUND, generator=f"llm:{generated.model}", **base)
    if not generated.citations:
        extractive.note = "The LLM answer cited no retrieved section, so it was discarded."
        return extractive
    return Answer(
        status="answered",
        text=generated.text,
        citations=generated.citations,
        generator=f"llm:{generated.model}",
        note=generated.note,
        **base,
    )


def check_citations(answer: dict, known_citations: set[str]) -> list[str]:
    """Return any citation in the answer that is not a real section. Empty means clean."""
    return [c for c in answer["citations"] if c not in known_citations]


def require_question(question: str) -> str:
    question = question.strip()
    if not question:
        raise AskYourDocsError("the question is empty; pass some text, for example: ask \"How do refunds work?\"")
    return question
