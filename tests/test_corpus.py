"""Chunking rules, and integrity checks on the committed corpus and eval sets."""

import json
import re
from pathlib import Path

from ask_your_docs.corpus import chunk_markdown, load_corpus, slugify

ROOT = Path(__file__).resolve().parent.parent
LABEL = "SYNTHETIC DOCUMENT"


def corpus():
    return load_corpus(ROOT / "corpus")


def test_chunks_by_heading_and_cites_file_and_section():
    chunks = chunk_markdown("a/b.md", "# Title\n\nIntro text.\n\n## First Part\n\nOne.\n\n### Sub Part\n\nTwo.\n")
    assert [c.citation for c in chunks] == ["a/b.md#title", "a/b.md#first-part", "a/b.md#sub-part"]
    assert chunks[1].body == "One."
    assert chunks[2].title == "Title"


def test_hash_inside_code_fence_is_not_a_heading():
    md = "# T\n\n## Real\n\n```bash\n# just a comment\nrun\n```\n\nAfter.\n"
    chunks = chunk_markdown("x.md", md)
    assert [c.section for c in chunks] == ["Real"]
    assert "# just a comment" in chunks[0].body
    assert "After." in chunks[0].body


def test_duplicate_headings_get_distinct_slugs():
    chunks = chunk_markdown("x.md", "## Steps\n\nA.\n\n## Steps\n\nB.\n")
    assert [c.slug for c in chunks] == ["steps", "steps-1"]


def test_empty_heading_is_skipped_and_html_comment_is_not_indexed():
    chunks = chunk_markdown("x.md", "<!-- hidden -->\n# T\n\n## Empty\n\n## Full\n\nText.\n")
    assert [c.section for c in chunks] == ["Full"]
    assert "hidden" not in chunks[0].text


def test_slug_handles_punctuation_and_backticks():
    assert slugify("Re-Sync After `Recovery`!") == "re-sync-after-recovery"


def test_corpus_has_twenty_labelled_documents_and_unique_citations():
    files = sorted(p for p in (ROOT / "corpus").rglob("*.md") if p.name != "README.md")
    assert len(files) == 20
    for path in files:
        assert LABEL in path.read_text(encoding="utf-8").splitlines()[0], path.name
    citations = [c.citation for c in corpus()]
    assert len(citations) == len(set(citations))


def load_questions():
    return json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]


def test_eval_set_has_fifteen_questions_with_real_sources():
    questions = load_questions()
    citations = {c.citation for c in corpus()}
    assert len(questions) == 15
    for q in questions:
        for source in q["expected"]:
            assert source in citations, f"{q['id']}: {source}"


def test_expected_fact_is_really_in_the_expected_section():
    by_citation = {c.citation: c for c in corpus()}
    for q in load_questions():
        bodies = " ".join(by_citation[s].body for s in q["expected"])
        assert q["answer_contains"].lower() in bodies.lower(), q["id"]


def words(text):
    return re.findall(r"\w+", text.lower())


def test_questions_are_paraphrased_no_four_word_run_copied_from_the_source():
    by_citation = {c.citation: c for c in corpus()}
    for q in load_questions():
        q_words = words(q["question"])
        body = " ".join(words(" ".join(by_citation[s].text for s in q["expected"])))
        for i in range(len(q_words) - 3):
            run = " ".join(q_words[i : i + 4])
            assert run not in body, f"{q['id']} copies '{run}'"


def test_development_questions_have_real_sources_and_facts():
    calibration = json.loads((ROOT / "eval" / "calibration.json").read_text(encoding="utf-8"))
    by_citation = {c.citation: c for c in corpus()}
    for q in calibration["in_corpus"]:
        body = " ".join(by_citation[s].body for s in q["expected"]).lower()
        assert q["answer_contains"].lower() in body, q["question"]


def test_calibration_and_test_questions_do_not_overlap():
    calibration = json.loads((ROOT / "eval" / "calibration.json").read_text(encoding="utf-8"))
    abstain = json.loads((ROOT / "eval" / "abstain_test.json").read_text(encoding="utf-8"))
    dev = {q["question"] for q in calibration["in_corpus"]} | set(calibration["out_of_corpus"])
    held_out = {q["question"] for q in load_questions()} | {q["question"] for q in abstain["questions"]}
    assert not dev & held_out
