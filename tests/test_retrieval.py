"""BM25, fusion, and memory behaviour of the engine."""

import pytest

from ask_your_docs.bm25 import BM25, tokenize
from ask_your_docs.errors import AskYourDocsError
from ask_your_docs.retrieval import Retriever, reciprocal_rank_fusion


def test_tokenize_drops_stopwords_and_plural_s_but_keeps_short_words_and_double_s():
    assert tokenize("What are the Refunds for gas and loss?") == ["refund", "gas", "loss"]


def test_bm25_ranks_the_matching_document_first():
    bm25 = BM25(["the cat sat", "dogs chase cats", "refund policy for lanterns"])
    assert bm25.rank("lantern refund")[0] == 2


def test_bm25_rare_term_outweighs_common_term():
    docs = ["apple common", "banana common", "cherry common", "durian common rare"]
    assert BM25(docs).rank("common rare")[0] == 3


def test_bm25_returns_nothing_when_no_term_matches_or_query_is_only_stopwords():
    bm25 = BM25(["alpha beta", "gamma"])
    assert bm25.rank("zeta") == []
    assert bm25.rank("the of and") == []


def test_rrf_rewards_agreement_between_lists():
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 2, 9]])[0] in (2, 3)
    assert reciprocal_rank_fusion([[1, 2], [2, 1], [2, 5]])[0] == 2


def test_rrf_uses_the_published_formula():
    # Item 7 at rank 1 in one list: 1/61. Item 8 at rank 2 in two lists: 2/62. So 8 wins.
    assert reciprocal_rank_fusion([[7, 8], [9, 8]], k=60)[0] == 8


def test_rrf_handles_an_empty_list():
    assert reciprocal_rank_fusion([[], [4, 5]]) == [4, 5]


def test_rerank_order_follows_reranker_scores(engine):
    retriever = engine.retriever()
    vector = engine.embedder.embed_queries(["refund payment method"])[0]
    order, logits = retriever.rank_reranked("refund payment method", vector)
    assert logits == sorted(logits, reverse=True)
    assert engine.chunks[order[0]].citation == "policies/returns-and-warranty.md#refund-timing"


def test_mismatched_vectors_are_an_error(engine):
    with pytest.raises(AskYourDocsError):
        Retriever(engine.chunks, engine.retriever().vectors[:3], engine.reranker)


def test_embedder_is_released_before_the_reranker_runs(engine):
    engine.ask("How do refunds work?")
    assert engine.embedder.unloads == 1


def test_report_writers_refuse_test_only_models(engine):
    from ask_your_docs import eval as eval_module

    with pytest.raises(AskYourDocsError, match="test-only"):
        eval_module.write_report({}, engine)
    with pytest.raises(AskYourDocsError, match="test-only"):
        eval_module.run_calibration(engine, write=True)
