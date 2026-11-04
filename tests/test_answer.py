"""Extractive answers, citations and the not-found path."""

import pytest

from ask_your_docs import config
from ask_your_docs.answer import NOT_FOUND, answer_question, check_citations, split_sentences
from ask_your_docs.corpus import Chunk
from ask_your_docs.errors import AskYourDocsError


def test_split_sentences_keeps_decimals_and_commands_together():
    assert split_sentences("It costs 1,000 dollars. Run `x.y` now. Done!") == [
        "It costs 1,000 dollars.",
        "Run `x.y` now.",
        "Done!",
    ]


def test_split_sentences_treats_list_items_as_sentences_and_skips_code():
    body = "Steps:\n\n- First thing\n- Second thing\n\n```bash\nrm nothing\n```\n\nEnd."
    assert split_sentences(body) == ["Steps:", "First thing", "Second thing", "End."]


def test_answer_cites_real_sections_and_copies_sentences_word_for_word(engine):
    answer = engine.ask_many(["How do refunds reach the original payment method?"], threshold=0.0)[0]
    assert answer.status == "answered"
    by_citation = {c.citation: c for c in engine.chunks}
    assert answer.sentences
    for sentence in answer.sentences:
        assert sentence["text"] in " ".join(by_citation[sentence["citation"]].body.split())
        assert f"[{sentence['citation']}]" in answer.text
    assert answer.citations[0] == "policies/returns-and-warranty.md#refund-timing"


def test_low_confidence_returns_not_found_and_cites_nothing(engine):
    # The threshold is above any possible cosine similarity, so nothing can pass.
    answer = engine.ask_many(["How do refunds work?"], threshold=1.5)[0]
    assert answer.status == "not_found"
    assert answer.text == NOT_FOUND
    assert answer.citations == []
    assert answer.sentences == []


def test_unrelated_question_is_refused_at_the_gate(engine):
    # Shares no word with the corpus, so the hash embedder gives a similarity near zero.
    answer = engine.ask_many(["zebra xylophone quokka"], threshold=0.2)[0]
    assert answer.status == "not_found"


def test_section_with_only_code_gives_not_found_instead_of_an_empty_answer():
    chunk = Chunk("x.md", "S", "s", "T", "```\ncode\n```")

    class Scorer:
        def score(self, query, texts):
            return [1.0 for _ in texts]

    answer = answer_question("q", [chunk], [5.0], Scorer(), confidence=0.9, threshold=0.5)
    assert answer.status == "not_found"


def test_check_citations_catches_a_fabricated_source(engine):
    known = {c.citation for c in engine.chunks}
    clean = {"citations": ["handbook/time-off.md#carryover"]}
    fake = {"citations": ["handbook/time-off.md#unlimited-vacation"]}
    assert check_citations(clean, known) == []
    assert check_citations(fake, known) == ["handbook/time-off.md#unlimited-vacation"]


def test_every_answer_on_the_eval_set_cites_only_real_sections(engine):
    from ask_your_docs import eval as eval_module

    known = {c.citation for c in engine.chunks}
    questions = [q["question"] for q in eval_module.load_json("questions.json")["questions"]]
    for answer in engine.ask_many(questions, threshold=config.NOT_FOUND_THRESHOLD):
        assert check_citations(answer.to_dict(), known) == []


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_is_rejected(engine, question):
    with pytest.raises(AskYourDocsError, match="empty"):
        engine.ask(question)


def test_a_refused_score_is_never_printed_as_equal_to_the_threshold():
    from ask_your_docs.answer import shown_confidence

    assert shown_confidence(0.6216) == 0.621
    assert shown_confidence(0.622) <= 0.622
    assert shown_confidence(0.6229) == 0.622
