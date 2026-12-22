"""
Lightweight, dependency-free multi-question detector/splitter.

Design goals (per spec):
  - Detect conjunctions: and, also, aur, & , plus, comma
  - Avoid incorrect splits (e.g. "terms and conditions", "black and white",
    "SIM and router" as a plain noun list)
  - If uncertain, do NOT split -> caller gets back a single-item list,
    which is the exact backward-compatible path.

This module does ONLY text processing. It has zero knowledge of FAISS,
BM25, the reranker, or the LLM, so it can be unit tested in isolation and
can never slow down or affect single-question retrieval beyond the cost
of a few regex checks.
"""

from __future__ import annotations

import re
from typing import List

# Hard cap on how many sub-queries we will ever produce from one message.
# Keeps pathological inputs (e.g. a message with 10 commas) bounded and
# keeps latency predictable.
MAX_SUB_QUERIES_DEFAULT = 3

# Conjunctions that MAY indicate a boundary between two independent
# questions. Matched as whole words (case-insensitive), "aur" covers the
# Hinglish case explicitly called out in the spec.
_CONJUNCTION_WORDS = ["and", "also", "aur", "plus"]
_CONJUNCTION_WORD_PATTERN = re.compile(
    r"\s+(" + "|".join(_CONJUNCTION_WORDS) + r")\s+", re.IGNORECASE
)
_AMPERSAND_PATTERN = re.compile(r"\s*&\s*")

# Words that signal "this clause looks like its own question/issue", used
# to validate a candidate split so we don't break up simple noun phrases
# like "terms and conditions" or "black and white".
_QUESTION_WORDS = {
    "what", "how", "why", "when", "where", "which", "who",
    "can", "could", "should", "would", "will",
    "is", "are", "do", "does", "did", "has", "have",
}

# Domain/issue keywords for the Airtel support domain.
# Weak nouns alone (e.g. "router", "SIM") are enough evidence for the
# general clause check used with and/aur/&, but NOT strong enough on
# their own to justify a comma split (too risky -- plain lists like
# "SIM, router, and modem" would false-split). Strong issue phrases are
# a much clearer signal of an independent request and are used for both
# checks.
_WEAK_DOMAIN_NOUNS = {
    "recharge", "sim", "kyc", "fiber", "wifi", "wi-fi", "router", "dth",
    "plan", "plans", "bill", "billing", "port", "porting", "balance",
    "data", "connection", "otp", "network", "los", "modem",
}
_STRONG_ISSUE_PHRASES = {
    "not working", "failed", "slow", "activate", "deactivate", "block",
    "unblock", "replace", "issue", "problem", "complaint", "refund",
    "expired", "broken", "stuck",
}
_DOMAIN_KEYWORDS = _WEAK_DOMAIN_NOUNS | _STRONG_ISSUE_PHRASES

_MIN_WORDS_FOR_SPLIT = 2


def _looks_like_independent_clause(clause: str) -> bool:
    """
    Heuristic gate: does this clause look substantial/independent enough
    to be its own retrieval query? Requires either a question word or a
    domain keyword, AND a minimum word count. This is intentionally
    conservative -- per spec, "if uncertain, do NOT split".
    """
    clause = clause.strip(" ,.?!")
    if not clause:
        return False

    words = clause.split()
    if len(words) < _MIN_WORDS_FOR_SPLIT:
        return False

    lowered = clause.lower()
    lowered_words = set(re.findall(r"[a-z0-9']+", lowered))

    has_question_word = bool(lowered_words & _QUESTION_WORDS)
    has_domain_keyword = any(kw in lowered for kw in _DOMAIN_KEYWORDS)

    return has_question_word or has_domain_keyword


def _looks_like_independent_clause_strict(clause: str) -> bool:
    """
    Stricter gate used only for comma-based splits (the riskiest signal,
    since commas are heavily used for plain lists like "SIM, router, and
    modem"). Requires an actual question word or a strong issue phrase --
    a bare domain noun is NOT enough here -- plus a higher minimum word
    count than the general check.
    """
    clause = clause.strip(" ,.?!")
    if not clause:
        return False

    words = clause.split()
    if len(words) < 3:
        return False

    lowered = clause.lower()
    lowered_words = set(re.findall(r"[a-z0-9']+", lowered))

    has_question_word = bool(lowered_words & _QUESTION_WORDS)
    has_strong_issue_phrase = any(kw in lowered for kw in _STRONG_ISSUE_PHRASES)

    return has_question_word or has_strong_issue_phrase


def _split_on_question_marks(text: str) -> List[str]:
    """
    Strongest signal: 2+ question marks with real content between them,
    e.g. "What are Airtel Black plans? How do I replace my SIM?"
    """
    if text.count("?") < 2:
        return [text]

    # Split but keep the "?" attached to each preceding clause.
    parts = re.split(r"(?<=\?)\s*", text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) < 2:
        return [text]

    if all(_looks_like_independent_clause(p) for p in parts):
        return parts

    return [text]


def _try_split_once(text: str) -> List[str]:
    """
    Attempt exactly one split of `text` into [left, right] using the
    highest-confidence conjunction boundary available. Returns [text]
    (no split) if no confident boundary is found.
    """
    # 1) Try word-conjunctions ("and", "also", "aur", "plus") first --
    #    these are the least ambiguous signal. We scan ALL occurrences and
    #    skip any that are immediately preceded by a comma, since that
    #    pattern ("X, Y, and Z") is almost always a list, not a boundary
    #    between two independent questions -- e.g. "check my SIM, router,
    #    and modem settings" must NOT be split.
    for match in _CONJUNCTION_WORD_PATTERN.finditer(text):
        preceding = text[: match.start()].rstrip()
        if preceding.endswith(","):
            continue  # part of an "A, B, and C" list -- not a real boundary

        left = text[: match.start()].strip()
        right = text[match.end():].strip()
        if _looks_like_independent_clause(left) and _looks_like_independent_clause(right):
            return [left, right]

    # 2) Try "&" as a conjunction.
    if "&" in text:
        amp_match = _AMPERSAND_PATTERN.search(text)
        if amp_match:
            left = text[: amp_match.start()].strip()
            right = text[amp_match.end():].strip()
            if _looks_like_independent_clause(left) and _looks_like_independent_clause(right):
                return [left, right]

    # 3) Comma is the weakest / riskiest signal (lists like "SIM, router,
    #    and modem" must NOT be split). Require BOTH sides to pass the
    #    STRICT check (question word or strong issue phrase, 3+ words),
    #    which filters out simple comma-separated noun lists.
    if "," in text:
        left, _, right = text.partition(",")
        left, right = left.strip(), right.strip()
        if _looks_like_independent_clause_strict(left) and _looks_like_independent_clause_strict(right):
            return [left, right]

    return [text]


def split_query(text: str, max_sub_queries: int = MAX_SUB_QUERIES_DEFAULT) -> List[str]:
    """
    Main entrypoint. Returns a list of sub-queries.

    - Returns [text] unchanged when no confident multi-question boundary
      is found -- this IS the backward-compatible path: callers that see
      a 1-item list should behave exactly as they did before Phase 8.
    - Returns 2 or 3 sub-queries when confident boundaries are found.
    """
    text = (text or "").strip()
    if not text:
        return [text]

    # Strongest signal first: explicit multiple question marks.
    qm_split = _split_on_question_marks(text)
    if len(qm_split) > 1:
        return qm_split[:max_sub_queries]

    # Otherwise, try conjunction-based splitting, recursively attempting
    # to further split the right-hand remainder so that chained cases
    # like "X and Y and Z" can yield up to `max_sub_queries` parts.
    result: List[str] = []
    remainder = text
    while len(result) < max_sub_queries - 1:
        pieces = _try_split_once(remainder)
        if len(pieces) == 1:
            break
        left, right = pieces
        result.append(left)
        remainder = right

    result.append(remainder)

    if len(result) < 2:
        # No confident split found anywhere -> uncertain -> do not split.
        return [text]

    return result


def is_multi_query(text: str, max_sub_queries: int = MAX_SUB_QUERIES_DEFAULT) -> bool:
    """Convenience boolean wrapper."""
    return len(split_query(text, max_sub_queries=max_sub_queries)) > 1