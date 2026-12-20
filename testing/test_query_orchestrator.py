"""
Unit tests for backend/multi_query/retrieval_orchestrator.py

These tests mock `retrieve_fn` (your existing rewrite->FAISS->BM25->RRF->
rerank pipeline) rather than depending on a real index, so they run fast
and in isolation. What they verify is ORCHESTRATION behavior:
  - single question -> exactly 1 call, unchanged shape of result
  - multi question -> N calls, one per sub-query, merged + deduped
  - conversation_history is threaded through unchanged to every call
  - logging fires as specified

Run with: pytest tests/test_retrieval_orchestrator.py -v
"""

import sys
import os
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.multiquery.query_orchestrator import DualQueryOrchestrator
from backend.multiquery.prompt_context_formattor import format_retrieved_context


class FakeDoc:
    def __init__(self, doc_id, text):
        self.id = doc_id
        self.text = text


class RecordingRetriever:
    """Stand-in for the existing full retrieval pipeline function."""

    def __init__(self):
        self.calls = []  # list of (query, history) tuples, in call order

    def __call__(self, query, conversation_history=None):
        self.calls.append((query, conversation_history))
        # Return a deterministic fake doc per query so we can assert on it.
        return [FakeDoc(doc_id=f"doc-{query[:10]}", text=f"context for: {query}")]


class TestSingleQuestionBackwardCompatibility:
    def test_single_question_calls_pipeline_exactly_once(self):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        result = orchestrator.process("My Airtel Fiber is slow.", conversation_history=["h1"])

        assert len(retriever.calls) == 1
        assert retriever.calls[0] == ("My Airtel Fiber is slow.", ["h1"])
        assert result.is_multi is False
        assert result.sub_queries == ["My Airtel Fiber is slow."]
        assert len(result.merged_documents) == 1

    def test_single_question_context_format_is_unchanged(self):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        result = orchestrator.process("How do I recharge?")
        context_text = format_retrieved_context(result)

        # Must be the ORIGINAL single-context format, no numbering.
        assert context_text.startswith("Retrieved Context:\n")
        assert "Retrieved Context 1" not in context_text


class TestMultiQuestion:
    def test_two_questions_calls_pipeline_twice(self):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        result = orchestrator.process(
            "My Airtel Fiber is slow and my recharge failed.",
            conversation_history=["h1"],
        )

        assert len(retriever.calls) == 2
        assert result.is_multi is True
        assert len(result.sub_queries) == 2
        # conversation_history passed through unchanged to BOTH calls
        assert all(h == ["h1"] for _, h in retriever.calls)

    def test_merged_documents_are_deduped(self):
        # Simulate both sub-queries retrieving the SAME document.
        def retrieve_fn(query, history=None):
            return [FakeDoc(doc_id="shared-doc", text="shared context")]

        orchestrator = DualQueryOrchestrator(retrieve_fn=retrieve_fn)
        result = orchestrator.process(
            "My Airtel Fiber is slow and my recharge failed."
        )

        assert result.is_multi is True
        assert len(result.merged_documents) == 1  # deduped, not 2

    def test_multi_question_prompt_context_is_numbered(self):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        result = orchestrator.process(
            "What are Airtel Black plans and how do I replace my SIM?"
        )
        context_text = format_retrieved_context(result)

        assert "Retrieved Context 1:" in context_text
        assert "Retrieved Context 2:" in context_text

    def test_three_questions_calls_pipeline_three_times(self):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        result = orchestrator.process(
            "My recharge failed and my KYC failed and my SIM is not working"
        )

        assert len(retriever.calls) == 3
        assert len(result.sub_queries) == 3


class TestLogging:
    def test_multi_query_logs_expected_messages(self, caplog):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        with caplog.at_level(logging.INFO, logger="multi_query"):
            orchestrator.process(
                "My Airtel Fiber is slow and my recharge failed."
            )

        messages = "\n".join(caplog.messages)
        assert "MULTI QUERY DETECTED" in messages
        assert "Sub Query 1" in messages
        assert "Sub Query 2" in messages
        assert "Running Retrieval #1" in messages
        assert "Running Retrieval #2" in messages
        assert "Merged Context Size" in messages

    def test_single_query_does_not_log_multi_query_messages(self, caplog):
        retriever = RecordingRetriever()
        orchestrator = DualQueryOrchestrator(retrieve_fn=retriever)

        with caplog.at_level(logging.INFO, logger="multi_query"):
            orchestrator.process("My Airtel Fiber is slow.")

        messages = "\n".join(caplog.messages)
        assert "MULTI QUERY DETECTED" not in messages


class TestRetrievalCacheReuse:
    def test_each_subquery_can_reuse_an_independent_cache(self):
        """
        The orchestrator doesn't implement caching itself -- it just calls
        retrieve_fn once per sub-query. This test simulates retrieve_fn
        having its OWN internal cache (as your existing pipeline already
        does) and confirms the orchestrator correctly triggers a cache
        hit path when the same sub-query repeats.
        """
        cache = {}

        def cached_retrieve_fn(query, history=None):
            if query in cache:
                cache[query]["hits"] += 1
                return cache[query]["docs"]
            docs = [FakeDoc(doc_id=query, text=f"context: {query}")]
            cache[query] = {"docs": docs, "hits": 0}
            return docs

        orchestrator = DualQueryOrchestrator(retrieve_fn=cached_retrieve_fn)

        # Same multi-query message processed twice.
        msg = "My Airtel Fiber is slow and my recharge failed."
        orchestrator.process(msg)
        orchestrator.process(msg)

        # Each of the 2 sub-queries should show exactly 1 cache hit
        # (i.e. the 2nd run reused the cache), proving independent reuse.
        assert len(cache) == 2
        assert all(entry["hits"] == 1 for entry in cache.values())