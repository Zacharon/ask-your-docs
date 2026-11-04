"""CLI behaviour: text and JSON from the same result, readable errors, non-zero exits."""

import json
import subprocess
import sys

import pytest

import demo
from ask_your_docs import config
from ask_your_docs.cli import main
from ask_your_docs.errors import AskYourDocsError
from ask_your_docs.models import FastEmbedEmbedder, FastEmbedReranker


def test_ask_text_and_json_describe_the_same_answer(engine, capsys):
    question = "How do refunds reach the original payment method?"
    assert main(["ask", question, "--json"], make=lambda: engine) == 0
    result = json.loads(capsys.readouterr().out)
    assert main(["ask", question], make=lambda: engine) == 0
    text = capsys.readouterr().out
    assert result["question"] == question
    if result["status"] == "answered":
        for citation in result["citations"]:
            assert citation in text
    else:
        assert result["answer"] in text


def test_build_reports_corpus_shape_as_json(engine, capsys):
    assert main(["build", "--json"], make=lambda: engine) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["documents"] == 20
    assert result["sections"] == len(engine.chunks)


def test_eval_no_write_runs_and_prints_the_table(engine, capsys):
    assert main(["eval", "--no-write"], make=lambda: engine) == 0
    assert "hybrid+rerank" in capsys.readouterr().out


def test_model_failure_gives_a_message_and_non_zero_exit(capsys):
    def broken():
        raise AskYourDocsError("could not load model X")

    assert main(["ask", "anything"], make=broken) == 1
    captured = capsys.readouterr()
    assert "could not load model X" in captured.err
    assert "Traceback" not in captured.err


def test_error_is_json_when_json_was_asked_for(capsys):
    assert main(["ask", "   ", "--json"]) == 1
    assert "empty" in json.loads(capsys.readouterr().out)["error"]


def test_empty_question_fails_before_any_model_loads():
    result = subprocess.run(
        [sys.executable, "-m", "ask_your_docs", "ask", ""],
        capture_output=True,
        text=True,
        cwd=config.ROOT,
    )
    assert result.returncode == 1
    assert "empty" in result.stderr


def test_unknown_command_exits_non_zero():
    result = subprocess.run(
        [sys.executable, "-m", "ask_your_docs", "nonsense"], capture_output=True, text=True, cwd=config.ROOT
    )
    assert result.returncode != 0


@pytest.mark.parametrize(
    "model, target",
    [(FastEmbedEmbedder, "fastembed.TextEmbedding"), (FastEmbedReranker, "fastembed.rerank.cross_encoder.TextCrossEncoder")],
)
def test_real_model_load_failure_is_wrapped(monkeypatch, model, target):
    def boom(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(target, boom)
    instance = model()
    with pytest.raises(AskYourDocsError, match="no network"):
        instance.embed_queries(["q"]) if model is FastEmbedEmbedder else instance.score("q", ["t"])


def test_demo_core_logs_the_exact_schema_with_a_deterministic_clock():
    answers = [{"question": "q1", "answer": "a1"}, {"question": "q2", "answer": "a2"}]
    first = demo.query_log_lines(answers)
    assert first == demo.query_log_lines(answers)
    assert list(first[0]) == ["id", "ts", "source", "prompt", "response"]
    assert first[1]["ts"] == "2026-01-01T00:02:00Z"
    assert first[0]["source"] == "ask-your-docs"


def test_demo_flags_a_fabricated_citation_and_exits_non_zero(engine, monkeypatch, tmp_path, capsys):
    """Negative control for the demo's own check: a broken answer must fail the demo."""
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path)
    monkeypatch.setattr(demo, "make_engine", lambda: engine)
    monkeypatch.setattr(demo.eval_module, "run_eval", lambda e: demo.eval_module.evaluate(e, [], [], 0.0))
    real_ask_many = engine.ask_many

    def corrupt(questions, **kwargs):
        answers = real_ask_many(questions, **kwargs)
        answers[0].citations = ["handbook/none.md#made-up"]
        return answers

    monkeypatch.setattr(engine, "ask_many", corrupt)
    monkeypatch.setattr(demo.eval_module, "render_summary", lambda report: "summary")
    monkeypatch.setattr(
        demo.eval_module,
        "run_eval",
        lambda e: {"stub": True},
    )
    assert demo.main([]) == 1
    assert "FAILED" in capsys.readouterr().out
