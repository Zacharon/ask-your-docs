"""Retrieval eval, abstention eval, threshold calibration, and their reports."""

from __future__ import annotations

import json
import math
import random
from typing import Sequence

from . import config
from .answer import shown_confidence
from .engine import Engine
from .errors import AskYourDocsError
from .retrieval import MODES

KS = (1, 3, 5)
CONTROL = "random order (control)"
CONTROL_SHUFFLES = 200


# ---- metrics: pure functions over ranked citation lists -----------------------------


def rank_of_first_hit(ranked: Sequence[str], expected: Sequence[str]) -> int | None:
    for position, citation in enumerate(ranked[: config.TOP_K], start=1):
        if citation in expected:
            return position
    return None


def metrics_from_ranks(ranks: Sequence[int | None]) -> dict:
    """hit-rate@k and MRR. A miss (None) scores zero."""
    n = len(ranks)
    if n == 0:
        raise AskYourDocsError("no questions to score")
    result = {f"hit@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in KS}
    result["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return result


def shuffled_control(citations: Sequence[str], questions: Sequence[dict], shuffles: int = CONTROL_SHUFFLES) -> dict:
    """Score seeded random orderings, averaged. This is the score of a retriever that knows nothing."""
    totals: dict[str, float] = {}
    for seed in range(shuffles):
        rng = random.Random(seed)
        ranks = []
        for question in questions:
            order = list(citations)
            rng.shuffle(order)
            ranks.append(rank_of_first_hit(order, question["expected"]))
        for key, value in metrics_from_ranks(ranks).items():
            totals[key] = totals.get(key, 0.0) + value
    return {key: value / shuffles for key, value in totals.items()}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 percent interval for a proportion. Included to show how wide n=15 leaves things."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def paired_comparison(better: Sequence[int | None], base: Sequence[int | None]) -> dict:
    """Per question, did `better` put the right section higher than `base`?"""
    to_rank = lambda r: r if r is not None else config.TOP_K + 1
    improved = sum(1 for a, b in zip(better, base) if to_rank(a) < to_rank(b))
    worsened = sum(1 for a, b in zip(better, base) if to_rank(a) > to_rank(b))
    return {"improved": improved, "worsened": worsened, "unchanged": len(base) - improved - worsened}


# ---- running ---------------------------------------------------------------------------


def load_json(name: str) -> dict:
    path = config.EVAL_DIR / name
    if not path.is_file():
        raise AskYourDocsError(f"eval file not found: eval/{name}")
    return json.loads(path.read_text(encoding="utf-8"))


def rank_all_modes(engine: Engine, questions: Sequence[dict]) -> dict[str, list[list[str]]]:
    """For each mode, the ranked citations for each question."""
    texts = [q["question"] for q in questions]
    vectors = engine.embed_queries(texts)
    retriever = engine.retriever()
    citation = lambda indices: [engine.chunks[i].citation for i in indices]
    ranked: dict[str, list[list[str]]] = {mode: [] for mode in MODES}
    for text, vector in zip(texts, vectors):
        ranked["bm25"].append(citation(retriever.rank_bm25(text)))
        ranked["embeddings"].append(citation(retriever.rank_embeddings(vector)))
        ranked["hybrid"].append(citation(retriever.rank_hybrid(text, vector)))
        ranked["hybrid+rerank"].append(citation(retriever.rank_reranked(text, vector)[0]))
    engine.reranker.unload()
    return ranked


def evaluate(engine: Engine, questions: Sequence[dict], out_of_corpus: Sequence[dict], threshold: float) -> dict:
    """The whole eval, as data. The Markdown report and README block render from this."""
    ranked = rank_all_modes(engine, questions)
    ranks = {
        mode: [rank_of_first_hit(lists[i], q["expected"]) for i, q in enumerate(questions)]
        for mode, lists in ranked.items()
    }
    n = len(questions)
    modes = {mode: metrics_from_ranks(r) for mode, r in ranks.items()}
    modes[CONTROL] = shuffled_control([c.citation for c in engine.chunks], questions)

    final_hit3 = sum(1 for r in ranks["hybrid+rerank"] if r is not None and r <= 3)
    low, high = wilson_interval(final_hit3, n)

    answers = engine.ask_many([q["question"] for q in questions], threshold=threshold)
    outside = engine.ask_many([q["question"] for q in out_of_corpus], threshold=threshold)
    per_question = []
    for i, (q, a) in enumerate(zip(questions, answers)):
        per_question.append(
            {
                "id": q["id"],
                "question": q["question"],
                "hard": q["hard"],
                "expected": q["expected"],
                "ranks": {mode: ranks[mode][i] for mode in MODES},
                "status": a.status,
                "confidence": shown_confidence(a.confidence),
                "cited_expected": any(c in q["expected"] for c in a.citations),
                "has_fact": q["answer_contains"].lower() in a.text.lower(),
            }
        )
    near = [o for o in out_of_corpus if o["near_miss"]]
    return {
        "synthetic": True,
        "embedder": engine.embedder.name,
        "reranker": engine.reranker.name,
        "documents": len({c.file for c in engine.chunks}),
        "sections": len(engine.chunks),
        "questions": n,
        "hard_questions": sum(1 for q in questions if q["hard"]),
        "top_k": config.TOP_K,
        "modes": {mode: {k: round(v, 3) for k, v in m.items()} for mode, m in modes.items()},
        "hit3_95ci": [round(low, 3), round(high, 3)],
        "rerank_vs_hybrid": paired_comparison(ranks["hybrid+rerank"], ranks["hybrid"]),
        "answers": {
            "threshold": threshold,
            "in_corpus_answered": sum(1 for a in answers if a.status == "answered"),
            "answers_with_expected_fact": sum(1 for p in per_question if p["status"] == "answered" and p["has_fact"]),
            "answers_citing_expected_source": sum(1 for p in per_question if p["cited_expected"]),
            "citations_total": sum(len(a.citations) for a in answers),
            "citations_to_other_sections": sum(
                1 for q, a in zip(questions, answers) for c in a.citations if c not in q["expected"]
            ),
            "out_of_corpus": len(out_of_corpus),
            "out_of_corpus_refused": sum(1 for a in outside if a.status == "not_found"),
            "near_miss": len(near),
            "near_miss_refused": sum(
                1 for o, a in zip(out_of_corpus, outside) if o["near_miss"] and a.status == "not_found"
            ),
        },
        "per_question": per_question,
        "out_of_corpus_detail": [
            {
                "id": o["id"],
                "question": o["question"],
                "near_miss": o["near_miss"],
                "status": a.status,
                "confidence": shown_confidence(a.confidence),
                "closest": a.retrieved[0]["citation"] if a.retrieved else None,
            }
            for o, a in zip(out_of_corpus, outside)
        ],
    }


def choose_threshold(in_scores: Sequence[float], out_scores: Sequence[float]) -> dict:
    """Pick the cut with the best balanced accuracy. Ties go to the middle tied cut."""
    values = sorted(set(in_scores) | set(out_scores))
    if len(values) < 2:
        raise AskYourDocsError("calibration needs at least two distinct scores")
    cuts = [(a + b) / 2 for a, b in zip(values, values[1:])]
    table = []
    for cut in cuts:
        kept = sum(1 for s in in_scores if s >= cut) / len(in_scores)
        refused = sum(1 for s in out_scores if s < cut) / len(out_scores)
        table.append({"threshold": round(cut, 3), "in_corpus_kept": round(kept, 3), "out_of_corpus_refused": round(refused, 3), "balanced_accuracy": round((kept + refused) / 2, 3)})
    best = max(row["balanced_accuracy"] for row in table)
    tied = [row for row in table if row["balanced_accuracy"] == best]
    chosen = tied[len(tied) // 2]
    return {"chosen": chosen["threshold"], "balanced_accuracy": best, "sweep": table}


def calibrate(engine: Engine) -> dict:
    """Score the calibration questions and pick the threshold. Touches no held-out question."""
    data = load_json("calibration.json")
    texts = [q["question"] for q in data["in_corpus"]] + data["out_of_corpus"]
    vectors = engine.embed_queries(texts)
    retriever = engine.retriever()
    top = [retriever.confidence(vector) for vector in vectors]
    split = len(data["in_corpus"])
    in_scores, out_scores = top[:split], top[split:]
    result = choose_threshold(in_scores, out_scores)
    result.update(
        {
            "signal": "best cosine similarity",
            "embedder": engine.embedder.name,
            "in_corpus_scores": [round(s, 3) for s in in_scores],
            "out_of_corpus_scores": [round(s, 3) for s in out_scores],
        }
    )
    return result


# ---- rendering and writing -----------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{value:.3f}"


def render_table(report: dict) -> str:
    lines = ["| Retrieval mode | hit@1 | hit@3 | hit@5 | MRR |", "|---|---:|---:|---:|---:|"]
    for mode, m in report["modes"].items():
        lines.append(f"| {mode} | {_pct(m['hit@1'])} | {_pct(m['hit@3'])} | {_pct(m['hit@5'])} | {_pct(m['mrr'])} |")
    return "\n".join(lines)


def render_summary(report: dict) -> str:
    a = report["answers"]
    c = report["rerank_vs_hybrid"]
    ci = report["hit3_95ci"]
    return "\n".join(
        [
            f"Corpus: {report['documents']} synthetic documents, {report['sections']} sections. "
            f"Eval: {report['questions']} questions, {report['hard_questions']} marked hard. "
            f"MRR is cut off at rank {report['top_k']}.",
            f"Models: `{report['embedder']}` and `{report['reranker']}`.",
            "",
            render_table(report),
            "",
            f"- 95% Wilson interval on the hybrid+rerank hit@3: {_pct(ci[0])} to {_pct(ci[1])}.",
            f"- Rerank against plain hybrid, per question: {c['improved']} improved, {c['worsened']} worsened, {c['unchanged']} unchanged.",
            f"- Not-found threshold: {a['threshold']} (best cosine similarity, picked on the separate calibration set).",
            f"- In-corpus questions answered: {a['in_corpus_answered']} of {report['questions']}. "
            f"Answers citing an expected source: {a['answers_citing_expected_source']}. "
            f"Answers containing the expected fact: {a['answers_with_expected_fact']}.",
            f"- Citations given on those answers: {a['citations_total']}, of which {a['citations_to_other_sections']} point at a section other than the expected one.",
            f"- Out-of-corpus questions refused: {a['out_of_corpus_refused']} of {a['out_of_corpus']}. "
            f"Near-miss questions refused: {a['near_miss_refused']} of {a['near_miss']}.",
        ]
    )


def render_report(report: dict) -> str:
    lines = [
        "# Eval report",
        "",
        "Generated by `python -m ask_your_docs eval`. All data is synthetic. The same author wrote the corpus and the questions.",
        "",
        render_summary(report),
        "",
        "## Rank of the first expected section, per question",
        "",
        "`-` means not in the top " + str(report["top_k"]) + ". `*` marks a question written to be hard.",
        "",
        "| id | question | bm25 | embeddings | hybrid | rerank | answer | cites source | has fact |",
        "|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    show = lambda r: "-" if r is None else str(r)
    for p in report["per_question"]:
        r = p["ranks"]
        star = "*" if p["hard"] else ""
        lines.append(
            f"| {p['id']}{star} | {p['question']} | {show(r['bm25'])} | {show(r['embeddings'])} | {show(r['hybrid'])} "
            f"| {show(r['hybrid+rerank'])} | {p['status']} ({p['confidence']}) | {'yes' if p['cited_expected'] else 'no'} | {'yes' if p['has_fact'] else 'no'} |"
        )
    lines += [
        "",
        "## Out-of-corpus questions",
        "",
        "| id | question | near miss | result | similarity | closest section |",
        "|---|---|---|---|---:|---|",
    ]
    for o in report["out_of_corpus_detail"]:
        lines.append(
            f"| {o['id']} | {o['question']} | {'yes' if o['near_miss'] else 'no'} | {o['status']} | {o['confidence']} | {o['closest']} |"
        )
    return "\n".join(lines) + "\n"


def write_json(path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_report(report: dict, engine: Engine) -> None:
    """Write the committed report. Refuses anything but real models."""
    if not (engine.embedder.is_real and engine.reranker.is_real):
        raise AskYourDocsError("refusing to write the committed report from a test-only model")
    write_json(config.REPORTS_DIR / "eval_report.json", report)
    (config.REPORTS_DIR / "eval_report.md").write_text(render_report(report), encoding="utf-8", newline="\n")


def run_eval(engine: Engine, write: bool = True) -> dict:
    report = evaluate(
        engine,
        load_json("questions.json")["questions"],
        load_json("abstain_test.json")["questions"],
        config.NOT_FOUND_THRESHOLD,
    )
    if write:
        write_report(report, engine)
    return report


def run_calibration(engine: Engine, write: bool = True) -> dict:
    result = calibrate(engine)
    if write:
        if not engine.embedder.is_real:
            raise AskYourDocsError("refusing to write the calibration report from a test-only model")
        write_json(config.REPORTS_DIR / "calibration.json", result)
    return result


def render_calibration(result: dict) -> str:
    lines = [
        f"Chosen threshold: {result['chosen']} (balanced accuracy {result['balanced_accuracy']} on the calibration set).",
        f"In-corpus best similarities: {sorted(result['in_corpus_scores'])}",
        f"Out-of-corpus best similarities: {sorted(result['out_of_corpus_scores'])}",
    ]
    return "\n".join(lines)
