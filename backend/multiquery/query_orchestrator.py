"""
DualQueryOrchestrator
======================

Wraps your EXISTING end-to-end single-query retrieval function --
the one that already does:

    Query Rewrite -> FAISS -> BM25 -> RRF -> CrossEncoder -> Top Documents

including its own retrieval-cache lookups -- and decides whether to call
it once (single question: identical to pre-Phase-8 behavior) or multiple
times (multi-question: new behavior), then merges the results.

This module does NOT reimplement retrieval, rewriting, reranking, or
caching. It only calls through to whatever function you inject as
`retrieve_fn`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from .query_splitter import split_query, MAX_SUB_QUERIES_DEFAULT

logger = logging.getLogger("multi_query")


@dataclass
class SubQueryResult:
    query: str
    documents: List[Any] = field(default_factory=list)


@dataclass
class MultiQueryResult:
    is_multi: bool
    sub_queries: List[str]
    sub_results: List[SubQueryResult]
    merged_documents: List[Any]


class DualQueryOrchestrator:
    """
    retrieve_fn: Callable[[str, Any], List[document]]
        MUST be your EXISTING full retrieval pipeline function
        (rewrite -> FAISS -> BM25 -> RRF -> rerank -> top docs), called
        with (query_text, conversation_history). This orchestrator does
        not touch its internals or its caching -- it just calls it.

    max_sub_queries:
        Upper bound on how many sub-queries a single message can produce.

    dedupe_key:
        Function to extract a unique identifier from a document, used
        when merging results from multiple sub-queries so the same
        document isn't sent to the prompt twice. Defaults to trying
        common id attributes, falling back to str(doc).
    """

    def __init__(
        self,
        retrieve_fn: Callable[[str, Any], List[Any]],
        max_sub_queries: int = MAX_SUB_QUERIES_DEFAULT,
        dedupe_key: Optional[Callable[[Any], Any]] = None,
    ):
        self.retrieve_fn = retrieve_fn
        self.max_sub_queries = max_sub_queries
        self.dedupe_key = dedupe_key or self._default_dedupe_key

    @staticmethod
    def _default_dedupe_key(doc: Any) -> Any:
        for attr in ("id", "doc_id", "chunk_id"):
            val = getattr(doc, attr, None)
            if val is not None:
                return val
            if isinstance(doc, dict) and attr in doc:
                return doc[attr]
        return str(doc)

    def process(self, user_message: str, conversation_history: Any = None) -> MultiQueryResult:
        sub_queries = split_query(user_message, max_sub_queries=self.max_sub_queries)

        # ------------------------------------------------------------
        # BACKWARD-COMPATIBLE PATH: exactly one sub-query.
        # This is byte-for-byte the same as calling your existing
        # pipeline directly -- one call, no extra work, no added latency.
        # ------------------------------------------------------------
        if len(sub_queries) <= 1:
            docs = self.retrieve_fn(user_message, conversation_history)
            return MultiQueryResult(
                is_multi=False,
                sub_queries=[user_message],
                sub_results=[SubQueryResult(query=user_message, documents=docs)],
                merged_documents=docs,
            )

        # ------------------------------------------------------------
        # MULTI-QUERY PATH (new in Phase 8)
        # ------------------------------------------------------------
        logger.info("MULTI QUERY DETECTED: %d sub-queries", len(sub_queries))
        for i, q in enumerate(sub_queries, 1):
            logger.info("Sub Query %d: %s", i, q)

        sub_results: List[SubQueryResult] = []
        for i, q in enumerate(sub_queries, 1):
            logger.info("Running Retrieval #%d", i)
            # Each sub-query goes through the UNCHANGED existing pipeline:
            # rewrite -> FAISS -> BM25 -> RRF -> rerank -> top docs.
            # Retrieval cache is reused independently per sub-query because
            # retrieve_fn is the same cached function as before.
            docs = self.retrieve_fn(q, conversation_history)
            sub_results.append(SubQueryResult(query=q, documents=docs))

        merged = self._merge(sub_results)
        logger.info("Merged Context Size: %d documents", len(merged))

        return MultiQueryResult(
            is_multi=True,
            sub_queries=sub_queries,
            sub_results=sub_results,
            merged_documents=merged,
        )

    def _merge(self, sub_results: List[SubQueryResult]) -> List[Any]:
        seen = set()
        merged: List[Any] = []
        for res in sub_results:
            for doc in res.documents:
                key = self.dedupe_key(doc)
                if key in seen:
                    continue
                seen.add(key)
                merged.append(doc)
        return merged