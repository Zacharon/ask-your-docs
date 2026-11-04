"""One command: build, ask some questions (one of them out of corpus), run the eval, write the log.

Usage: python demo.py [--json]
Exits non-zero if an answer cites a section that does not exist, or if the out-of-corpus
questions that have nothing to do with the docs get an answer.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone

from ask_your_docs import config
from ask_your_docs import eval as eval_module
from ask_your_docs.answer import check_citations
from ask_your_docs.cli import render_answer, render_build
from ask_your_docs.engine import Engine, make_engine
from ask_your_docs.errors import AskYourDocsError

SOURCE = "ask-your-docs"
# A fixed clock, so that the committed log does not change between runs.
LOG_START = datetime(2026, 1, 1, tzinfo=timezone.utc)

ANSWERABLE = [
    "How many paid sick days do I get, and when do I need a note from a doctor?",
    "What should I do first if the primary card processor stops working?",
    "Who is allowed to sign a contract with a supplier?",
    "Can I take my work laptop abroad for a month?",
    "How long are application logs kept?",
]
UNRELATED = ["What is the capital of Canada?"]
NEAR_MISS = ["Does the company pay for eye tests and glasses?"]


def query_log_lines(answers: list[dict]) -> list[dict]:
    return [
        {
            "id": f"{SOURCE}-{index:04d}",
            "ts": (LOG_START + timedelta(minutes=index)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": SOURCE,
            "prompt": answer["question"],
            "response": answer["answer"],
        }
        for index, answer in enumerate(answers, start=1)
    ]


def write_query_log(lines: list[dict]) -> None:
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (config.LOGS_DIR / "queries.jsonl").write_text(text, encoding="utf-8", newline="\n")


def run_demo(engine: Engine) -> dict:
    """The demo's core. Text and JSON output both render from this result."""
    build = engine.build()
    questions = ANSWERABLE + UNRELATED + NEAR_MISS
    answers = [a.to_dict() for a in engine.ask_many(questions)]
    known = {chunk.citation for chunk in engine.chunks}
    bad_citations = [c for a in answers for c in check_citations(a, known)]
    answered_unrelated = [a["question"] for a in answers if a["question"] in UNRELATED and a["status"] != "not_found"]
    report = eval_module.run_eval(engine)
    write_query_log(query_log_lines(answers))
    return {
        "build": build,
        "answers": answers,
        "eval": report,
        "checks": {"bad_citations": bad_citations, "answered_unrelated": answered_unrelated},
        "ok": not bad_citations and not answered_unrelated,
    }


def render_demo(result: dict) -> str:
    parts = [render_build(result["build"]), ""]
    for answer in result["answers"]:
        parts += [render_answer(answer), ""]
    parts += [eval_module.render_summary(result["eval"]), ""]
    parts.append("Wrote reports/eval_report.md, reports/eval_report.json and logs/queries.jsonl.")
    parts.append("Demo checks: " + ("passed" if result["ok"] else f"FAILED {result['checks']}"))
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    try:
        result = run_demo(make_engine())
    except AskYourDocsError as error:
        if args.json:
            print(json.dumps({"error": str(error)}))
        else:
            print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2) if args.json else render_demo(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
