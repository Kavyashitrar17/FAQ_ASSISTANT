"""
Formats retrieved documents into the text block your Prompt Builder
inserts in place of "Retrieved Context: ...".

Backward compatible by design:
  - Single question (MultiQueryResult.is_multi == False):
        "Retrieved Context:\n<docs>"
    -- IDENTICAL to pre-Phase-8 output, so single-question prompts are
       byte-for-byte unchanged.
  - Multiple questions (is_multi == True):
        "Retrieved Context 1:\n<docs>\n\nRetrieved Context 2:\n<docs>"
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from .query_orchestrator import MultiQueryResult

DEFAULT_DOC_SEPARATOR = "\n\n"


def _default_doc_to_text(doc: Any) -> str:
    """
    Best-effort text extraction for a retrieved document/chunk. Replace
    with your project's existing doc->text function if you have one --
    pass it in as `doc_to_text` below rather than relying on this default.
    """
    if isinstance(doc, str):
        return doc
    for attr in ("text", "content", "page_content", "chunk_text"):
        val = getattr(doc, attr, None)
        if val:
            return val
        if isinstance(doc, dict) and doc.get(attr):
            return doc[attr]
    return str(doc)


def format_retrieved_context(
    multi_result: MultiQueryResult,
    doc_to_text: Optional[Callable[[Any], str]] = None,
) -> str:
    doc_to_text = doc_to_text or _default_doc_to_text

    if not multi_result.is_multi:
        # ---- UNCHANGED single-question format ----
        docs_text = DEFAULT_DOC_SEPARATOR.join(
            doc_to_text(d) for d in multi_result.merged_documents
        )
        return f"Retrieved Context:\n{docs_text}"

    # ---- NEW multi-question format ----
    blocks = []
    for i, sub_result in enumerate(multi_result.sub_results, 1):
        docs_text = DEFAULT_DOC_SEPARATOR.join(
            doc_to_text(d) for d in sub_result.documents
        )
        blocks.append(f"Retrieved Context {i}:\n{docs_text}")

    return "\n\n".join(blocks)