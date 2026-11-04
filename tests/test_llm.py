"""The LLM slot, against a local stub HTTP server. No real model is involved."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ask_your_docs.answer import NOT_FOUND
from ask_your_docs.errors import AskYourDocsError
from ask_your_docs.llm import generate_answer


class Stub:
    def __init__(self):
        self.reply = "ok"
        self.status = 200
        self.raw = None
        self.requests = []


@pytest.fixture
def stub(monkeypatch):
    state = Stub()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
            payload = state.raw or json.dumps({"choices": [{"message": {"content": state.reply}}]})
            self.send_response(state.status)
            self.end_headers()
            self.wfile.write(payload.encode("utf-8"))

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_MODEL", "stub-model")
    monkeypatch.setenv("LLM_API_KEY", "stub-key")
    yield state
    server.shutdown()
    server.server_close()


QUESTION = "How do refunds reach the original payment method?"
SOURCE = "policies/returns-and-warranty.md#refund-timing"


def test_context_and_citations_are_sent_and_a_valid_citation_is_kept(engine, stub):
    stub.reply = f"Within 5 business days. [{SOURCE}]"
    answer = engine.ask_many([QUESTION], threshold=0.0, use_llm=True)[0]
    sent = stub.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer stub-key"
    assert sent["body"]["model"] == "stub-model"
    assert f"[{SOURCE}]" in sent["body"]["messages"][1]["content"]
    assert "5 business days" in sent["body"]["messages"][1]["content"]
    assert answer.generator == "llm:stub-model"
    assert answer.citations == [SOURCE]


def test_made_up_citation_discards_the_llm_answer_and_falls_back_to_extractive(engine, stub):
    stub.reply = "Refunds take a year. [policies/fake.md#nope]"
    answer = engine.ask_many([QUESTION], threshold=0.0, use_llm=True)[0]
    assert answer.generator == "extractive"
    assert "a year" not in answer.text
    assert "discarded" in answer.note


def test_uncited_llm_answer_is_discarded(engine, stub):
    stub.reply = "Trust me, refunds are instant."
    answer = engine.ask_many([QUESTION], threshold=0.0, use_llm=True)[0]
    assert answer.generator == "extractive"


def test_mixed_citations_keep_only_the_real_one_and_say_so(engine, stub):
    stub.reply = f"Five days [{SOURCE}] or so [made/up.md#x]."
    answer = engine.ask_many([QUESTION], threshold=0.0, use_llm=True)[0]
    assert answer.citations == [SOURCE]
    assert "made/up.md#x" in answer.note


def test_llm_saying_not_found_is_respected(engine, stub):
    stub.reply = "Not found in the docs."
    answer = engine.ask_many([QUESTION], threshold=0.0, use_llm=True)[0]
    assert answer.status == "not_found"
    assert answer.citations == []


def test_llm_is_never_called_when_confidence_is_low(engine, stub):
    answer = engine.ask_many([QUESTION], threshold=1.5, use_llm=True)[0]
    assert answer.text == NOT_FOUND
    assert stub.requests == []


def test_http_error_is_a_readable_failure(engine, stub):
    stub.status = 500
    with pytest.raises(AskYourDocsError, match="HTTP 500"):
        engine.ask_many([QUESTION], threshold=0.0, use_llm=True)


def test_malformed_response_is_a_readable_failure(engine, stub):
    stub.raw = json.dumps({"nope": 1})
    with pytest.raises(AskYourDocsError, match="unexpected response"):
        engine.ask_many([QUESTION], threshold=0.0, use_llm=True)


def test_missing_configuration_is_a_readable_failure(monkeypatch, engine):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(AskYourDocsError, match="LLM_BASE_URL"):
        generate_answer("q", engine.chunks[:1])


def test_unreachable_endpoint_is_a_readable_failure(monkeypatch, engine):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    with pytest.raises(AskYourDocsError, match="could not reach"):
        generate_answer("q", engine.chunks[:1], timeout=2)


def test_a_citation_outside_the_context_is_removed_from_the_text_too(engine, monkeypatch):
    import io
    import json as json_module

    chunk = engine.chunks[0]
    reply = f"Five days [{chunk.citation}] or so [made/up.md#x]."
    body = json_module.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv("LLM_BASE_URL", "http://stub.invalid")
    monkeypatch.setenv("LLM_MODEL", "stub-model")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: Response(body))
    generated = generate_answer("How long?", [chunk])
    assert generated.text == f"Five days [{chunk.citation}] or so."
    assert "made/up.md" not in generated.text
    assert f"[{chunk.citation}]" in generated.text
    assert generated.citations == [chunk.citation]
    assert "made/up.md#x" in generated.note
