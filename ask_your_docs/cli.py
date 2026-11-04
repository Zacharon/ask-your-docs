"""Command line. Each command gets a dict from the core, then prints it as text or JSON."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

from . import eval as eval_module
from .answer import require_question
from .engine import Engine, make_engine
from .errors import AskYourDocsError


def render_answer(result: dict) -> str:
    lines = [f"Q: {result['question']}", ""]
    if result["status"] == "not_found":
        lines.append(f"A: {result['answer']}")
        lines.append(f"(best similarity {result['confidence']} is below the threshold {result['threshold']})")
        if result["retrieved"]:
            lines.append(f"Closest section, not cited as an answer: {result['retrieved'][0]['citation']}")
    else:
        lines.append(f"A ({result['generator']}, best similarity {result['confidence']}):")
        if result["sentences"]:
            lines.extend(f"  - {s['text']}\n    source: {s['citation']}" for s in result["sentences"])
        else:
            lines.append(f"  {result['answer']}")
            lines.extend(f"  source: {c}" for c in result["citations"])
    if result["note"]:
        lines.append(f"Note: {result['note']}")
    return "\n".join(lines)


def render_build(result: dict) -> str:
    state = "reused stored vectors" if result["vectors_reused"] else "embedded the corpus"
    return (
        f"Build: {result['documents']} synthetic documents, {result['sections']} sections, {state}.\n"
        f"Models: {result['embedder']}, {result['reranker']} ({result['model_cache_mb']} MB on disk)."
    )


def cmd_ask(args, make: Callable[[], Engine]) -> tuple[dict, str]:
    question = require_question(args.question)
    result = make().ask(question, use_llm=args.llm).to_dict()
    return result, render_answer(result)


def cmd_build(args, make: Callable[[], Engine]) -> tuple[dict, str]:
    result = make().build()
    return result, render_build(result)


def cmd_eval(args, make: Callable[[], Engine]) -> tuple[dict, str]:
    report = eval_module.run_eval(make(), write=not args.no_write)
    return report, eval_module.render_summary(report)


def cmd_calibrate(args, make: Callable[[], Engine]) -> tuple[dict, str]:
    result = eval_module.run_calibration(make(), write=not args.no_write)
    return result, eval_module.render_calibration(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ask_your_docs", description="Ask a synthetic handbook; get cited answers.")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="answer a question with citations, or say it is not in the docs")
    ask.add_argument("question")
    ask.add_argument("--llm", action="store_true", help="generate the answer with the LLM_* endpoint")
    ask.set_defaults(run=cmd_ask)

    build = commands.add_parser("build", help="download the models if needed and embed the corpus")
    build.set_defaults(run=cmd_build)

    evaluate = commands.add_parser("eval", help="score all retrieval modes and write reports/")
    evaluate.add_argument("--no-write", action="store_true", help="print only; leave reports/ alone")
    evaluate.set_defaults(run=cmd_eval)

    calibrate = commands.add_parser("calibrate", help="pick the not-found threshold from eval/calibration.json")
    calibrate.add_argument("--no-write", action="store_true", help="print only; leave reports/ alone")
    calibrate.set_defaults(run=cmd_calibrate)

    for sub in (ask, build, evaluate, calibrate):
        sub.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser


def main(argv: list[str] | None = None, make: Callable[[], Engine] = make_engine) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        result, text = args.run(args, make)
    except AskYourDocsError as error:
        if args.json:
            print(json.dumps({"error": str(error)}))
        else:
            print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2) if args.json else text)
    return 0
