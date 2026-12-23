import json

import pytest

from backend import llm
from backend.config import settings


def test_openai_payload_shape():
    p = llm.build_openai_payload("hi", temperature=0.1, max_tokens=50, stream=True, model="m")
    assert p["model"] == "m" and p["stream"] is True
    assert p["messages"] == [{"role": "user", "content": "hi"}]


def test_parse_sse_lines_yields_deltas_and_stops_at_done():
    lines = [
        b"",
        b": keep-alive",
        ("data: " + json.dumps({"choices": [{"delta": {"content": "Hel"}}]})).encode(),
        ("data: " + json.dumps({"choices": [{"delta": {"content": "lo"}}]})).encode(),
        ("data: " + json.dumps({"choices": [{"delta": {}}]})).encode(),
        b"data: [DONE]",
        ("data: " + json.dumps({"choices": [{"delta": {"content": "NOT SEEN"}}]})).encode(),
    ]
    assert "".join(llm.parse_sse_lines(lines)) == "Hello"


def test_parse_sse_ignores_malformed_json():
    assert list(llm.parse_sse_lines([b"data: {not json"])) == []


def test_missing_base_url_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "openai_compatible")
    monkeypatch.setattr(settings, "llm_api_base_url", "")
    with pytest.raises(RuntimeError, match="LLM_API_BASE_URL"):
        llm.complete("x")


def test_ollama_host_comes_from_settings(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, host):
            seen["host"] = host

        def chat(self, **kw):
            return {"message": {"content": " ok "}}

    import sys, types

    fake = types.ModuleType("ollama")
    fake.Client = FakeClient
    monkeypatch.setitem(sys.modules, "ollama", fake)
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "ollama_base_url", "http://ollama:11434")
    monkeypatch.setattr(llm, "_ollama_client", None)
    assert llm.complete("x") == "ok"
    assert seen["host"] == "http://ollama:11434"
