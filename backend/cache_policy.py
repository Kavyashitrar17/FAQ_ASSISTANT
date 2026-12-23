"""
cache_policy.py - when is it safe to serve/store a cached answer?

The answer cache is keyed on the raw question text. That is only correct
when the answer does not depend on the conversation. A follow-up such as
"what are its benefits?" means different things in different chats, so it
must never be cached or served from cache.
"""

from __future__ import annotations

from backend.generation.query_rewriter import Intent


def is_answer_cacheable(intent: str, question: str, history: list, slot_manager) -> bool:
    if intent != Intent.NEW_QUERY:
        return False
    if history:
        return False
    if slot_manager.is_follow_up(question):
        return False
    return True
