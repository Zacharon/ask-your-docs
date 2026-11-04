"""Metrics, threshold selection and the negative controls."""

import json
import random

import pytest

from ask_your_docs import config
from ask_your_docs import eval as eval_module
from ask_your_docs.eval import (
    CONTROL,
    choose_threshold,
    metrics_from_ranks,
    paired_comparison,
    rank_of_first_hit,
    shuffled_control,
    wilson_interval,
)
from ask_your_docs.retrieval import Retriever


def questions():
    return eval_module.load_json("questions.json")["questions"]


def outside():
    return eval_module.load_json("abstain_test.json")["questions"]


def test_rank_of_first_hit():
    assert rank_of_first_hit(["a", "b", "c"], ["c", "b"]) == 2
    assert rank_of_first_hit(["a"], ["z"]) is None


def test_rank_beyond_the_cutoff_counts_as_a_miss():
    assert rank_of_first_hit(["x"] * config.TOP_K + ["hit"], ["hit"]) is None


def test_metrics_by_hand():
    m = metrics_from_ranks([1, 2, 4, None])
    assert m["hit@1"] == 0.25
    assert m["hit@3"] == 0.5
    assert m["hit@5"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0.25) / 4)


def test_paired_comparison_treats_a_miss_as_worst():
    assert paired_comparison([1, None, 3], [2, 1, 3]) == {"improved": 1, "worsened": 1, "unchanged": 1}


def test_wilson_interval_is_wide_at_small_n():
    low, high = wilson_interval(12, 15)
    assert 0.5 < low < 0.8 < high < 0.97


def test_choose_threshold_separates_and_picks_a_middle_cut():
    result = choose_threshold([0.8, 0.9], [0.1, 0.2])
    assert result["balanced_accuracy"] == 1.0
    assert 0.2 < result["chosen"] < 0.8


def test_choose_threshold_reports_imperfect_overlap():
    assert choose_threshold([0.3, 0.9], [0.1, 0.5])["balanced_accuracy"] < 1.0


class ShuffledRetriever(Retriever):
    """Deliberately broken: every mode returns the corpus in a random order."""

    def _random(self, query):
        order = list(range(len(self.chunks)))
        random.Random(query).shuffle(order)
        return order

    def rank_bm25(self, query):
        return self._random(query)

    def rank_embeddings(self, query_vector):
        return self._random(query_vector.tobytes().hex())


def test_negative_control_eval_score_falls_when_retrieval_is_broken(engine):
    """If the eval could not see broken retrieval, its numbers would mean nothing."""
    healthy = eval_module.evaluate(engine, questions(), outside(), threshold=0.0)["modes"]

    retriever = engine.retriever()
    engine._retriever = ShuffledRetriever(retriever.chunks, retriever.vectors, retriever.reranker)
    broken = eval_module.evaluate(engine, questions(), outside(), threshold=0.0)["modes"]

    assert healthy["bm25"]["mrr"] - broken["bm25"]["mrr"] > 0.1
    assert healthy["bm25"]["hit@5"] - broken["bm25"]["hit@5"] > 0.1


def test_shuffled_control_is_near_chance_and_deterministic(engine):
    citations = [c.citation for c in engine.chunks]
    first = shuffled_control(citations, questions(), shuffles=50)
    assert first == shuffled_control(citations, questions(), shuffles=50)
    assert first["hit@1"] == pytest.approx(1 / len(citations), abs=0.02)


def test_report_includes_the_control_row_below_real_modes(engine):
    report = eval_module.evaluate(engine, questions(), outside(), threshold=0.0)
    assert report["modes"]["bm25"]["mrr"] > report["modes"][CONTROL]["mrr"]
    assert CONTROL in eval_module.render_table(report)


def test_negative_control_removing_the_gate_makes_refusals_vanish(engine):
    """With the threshold removed, out-of-corpus questions get answered, and the report shows it."""
    gated = eval_module.evaluate(engine, questions()[:2], outside(), threshold=config.NOT_FOUND_THRESHOLD)
    assert gated["answers"]["out_of_corpus_refused"] > 0
    report = eval_module.evaluate(engine, questions()[:2], outside(), threshold=-1.0)
    assert report["answers"]["out_of_corpus_refused"] == 0


# ---- committed artifacts stay consistent with the code ----------------------------------


def committed_report():
    return json.loads((config.REPORTS_DIR / "eval_report.json").read_text(encoding="utf-8"))


def test_threshold_constant_matches_the_committed_calibration():
    calibration = json.loads((config.REPORTS_DIR / "calibration.json").read_text(encoding="utf-8"))
    assert config.NOT_FOUND_THRESHOLD == calibration["chosen"]


def test_committed_report_came_from_the_real_models_and_current_threshold():
    report = committed_report()
    assert report["embedder"] == config.EMBED_MODEL
    assert report["reranker"] == config.RERANK_MODEL
    assert report["answers"]["threshold"] == config.NOT_FOUND_THRESHOLD
    assert "test-only" not in json.dumps(report)


def test_committed_markdown_report_matches_the_json():
    report = committed_report()
    markdown = (config.REPORTS_DIR / "eval_report.md").read_text(encoding="utf-8")
    assert markdown == eval_module.render_report(report)


def test_readme_numbers_match_the_committed_report():
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- results:start -->")[1].split("<!-- results:end -->")[0].strip()
    assert block == eval_module.render_summary(committed_report())


def test_committed_query_log_has_the_exact_schema():
    lines = (config.LOGS_DIR / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines
    for line in lines:
        record = json.loads(line)
        assert list(record) == ["id", "ts", "source", "prompt", "response"]
        assert record["source"] == "ask-your-docs"
