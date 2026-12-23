"""
End-to-end API tests with stand-in models.

The real FAISS index, BM25 index, cross-encoder and LLM are replaced by
tiny fakes, so these tests run in a second and need no downloads. They
check the WIRING of backend/api.py: scope refusal, answer-cache policy,
telemetry and the feedback endpoint. They say nothing about retrieval
quality - that is what eval/evaluate_retrieval.py measures.
"""

import importlib
import json
import sys
import types

import pytest
from langchain_core.documents import Document
from fastapi.testclient import TestClient

DOC = Document(
    page_content=(
        "Service: Prepaid\nTopic: Recharge\n\n"
        "Question: How can I recharge my Airtel prepaid number?\n\n"
        "Answer: Open the Airtel Thanks app and choose Recharge."
    ),
    metadata={
        "service": "prepaid",
        "topic": "Recharge",
        "source_file": "prepaid.json",
        "question": "How can I recharge my Airtel prepaid number?",
    },
)


@pytest.fixture()
def client(monkeypatch, tmp_path):
    calls = {"llm": 0, "retrieval": 0}

    # Fake heavy retrieval modules BEFORE api.py imports them.
    sem = types.ModuleType("backend.retrieval.semantic")
    sem.semantic_search = lambda q, service=None: (calls.__setitem__("retrieval", calls["retrieval"] + 1) or [(DOC, 0.9)])
    kw = types.ModuleType("backend.retrieval.keyword")
    kw.keyword_search = lambda q, service=None: [(DOC, 3.0)]
    rr = types.ModuleType("backend.retrieval.reranker")
    rr.rerank = lambda q, docs: list(docs)[:5]
    for name, mod in (
        ("backend.retrieval.semantic", sem),
        ("backend.retrieval.keyword", kw),
        ("backend.retrieval.reranker", rr),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    from backend.config import settings

    monkeypatch.setattr(settings, "request_log_path", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(settings, "feedback_log_path", str(tmp_path / "feedback.jsonl"))
    monkeypatch.setattr(settings, "scope_check_mode", "rules+llm")

    sys.modules.pop("backend.api", None)
    api = importlib.import_module("backend.api")

    def fake_stream(prompt):
        calls["llm"] += 1
        yield "Open the Airtel Thanks app and choose Recharge."

    monkeypatch.setattr(api, "stream_answer", fake_stream)
    # The scope LLM says NO to anything the rules did not recognise.
    monkeypatch.setattr("backend.llm.complete", lambda *a, **k: "NO")
    monkeypatch.setattr(api, "rewrite_query", lambda q, h: q)
    monkeypatch.setattr(api, "classify_intent", lambda q, h: "new_query")

    api.answer_cache.clear()
    api.answer_query_counts.clear()
    api.conversation_state.clear()

    tc = TestClient(api.app)
    tc.calls = calls
    tc.api = api
    tc.tmp = tmp_path
    return tc


def ask(tc, question, conv="c1", history=None):
    r = tc.post(
        "/chat/stream",
        json={"question": question, "conversation_id": conv, "history": history or []},
    )
    assert r.status_code == 200
    text, meta = "", None
    for line in r.text.splitlines():
        if not line.startswith("data: "):
            continue
        d = json.loads(line[6:])
        if d.get("token"):
            text += d["token"]
        if d.get("done"):
            meta = d
    return text, meta


def test_in_scope_question_is_answered_with_sources(client):
    text, meta = ask(client, "how do i recharge my prepaid number")
    assert "Airtel Thanks app" in text
    assert meta["sources"], "an answered question must carry sources"
    assert client.calls["llm"] == 1


def test_out_of_scope_gets_fixed_refusal_and_no_llm_answer(client):
    text, meta = ask(client, "weather today")
    assert "only help with Airtel" in text
    assert meta["sources"] == []
    assert client.calls["llm"] == 0, "the answering LLM must not run"
    assert client.calls["retrieval"] == 0, "no retrieval for refused questions"


def test_competitor_comparison_is_refused(client):
    text, _ = ask(client, "compare airtel and jio")
    assert "only help with Airtel" in text


def test_porting_from_competitor_is_not_refused(client):
    text, _ = ask(client, "how do i port my jio number to airtel")
    assert "only help with Airtel" not in text


def test_request_log_has_one_line_per_turn(client):
    ask(client, "how do i recharge my prepaid number")
    ask(client, "weather today")
    lines = (client.tmp / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(x) for x in lines]
    assert len(records) == 2
    assert records[0]["refused"] is False and "total_ms" in records[0]
    assert records[1]["refused"] is True and records[1]["scope_reason"].startswith(("llm", "rule"))


def test_followup_is_never_served_from_answer_cache(client):
    # Promote a standalone question into the cache (threshold = 3 repeats).
    for _ in range(4):
        ask(client, "how do i recharge my prepaid number", conv="a")
    assert client.api.answer_cache, "standalone question should be cached"
    llm_before = client.calls["llm"]
    # A follow-up inside another chat must reach the LLM, not the cache.
    history = [{"role": "user", "content": "what is airtel black"}]
    text, _ = ask(client, "what are its benefits", conv="b", history=history)
    assert client.calls["llm"] == llm_before + 1
    assert "only help with Airtel" not in text, "in-chat follow-ups are not out of scope"


def test_followup_answers_are_not_stored_in_cache(client):
    history = [{"role": "user", "content": "what is airtel black"}]
    for _ in range(4):
        ask(client, "what are its benefits", conv="b", history=history)
    assert not client.api.answer_cache


def test_feedback_endpoint_writes_a_record(client):
    r = client.post("/feedback", json={"conversation_id": "c1", "rating": "down", "question": "q"})
    assert r.json()["ok"] is True
    rec = json.loads((client.tmp / "feedback.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["rating"] == "down"
    assert client.post("/feedback", json={"rating": "meh"}).json()["ok"] is False


def test_debug_endpoints_are_off_by_default(client):
    assert client.get("/cache").status_code == 404
    assert client.get("/routes").status_code == 404
    health = client.get("/health").json()
    assert health["status"] == "ok" and "llm_provider" in health


def test_startup_fails_fast_when_hosted_llm_is_not_configured(client, monkeypatch):
    from backend.config import settings

    monkeypatch.setattr(settings, "llm_provider", "openai_compatible")
    monkeypatch.setattr(settings, "llm_api_base_url", "https://example.test/v1")
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "llm_api_model", "some-model")
    import backend.api as api

    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        with TestClient(api.app):
            pass

    monkeypatch.setattr(settings, "llm_api_key", "k")
    with TestClient(api.app) as c:          # now it starts
        assert c.get("/health").json()["llm_provider"] == "openai_compatible"
