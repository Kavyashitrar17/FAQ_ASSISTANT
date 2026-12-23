"""
scope.py - decide whether a question is about Airtel's own services.

Why this exists: with five retrieved FAQ chunks in the prompt, a small
model happily answers "weather today" with DTH rain-fade advice. A
reranker-score cutoff cannot separate such queries from valid Hinglish
ones (measured on the golden set), so scope is decided here instead:

  1. cheap rules  - distinctive Airtel/telecom vocabulary => in scope; a
                    competitor mentioned without a switching/porting intent,
                    or a clearly different topic (electricity, flights...)
                    => out of scope; generic words alone prove nothing
  2. optional LLM - one short yes/no call, only when the rules are unsure
                    (SCOPE_CHECK_MODE=rules+llm)

The check fails OPEN: if the LLM call errors, the question is treated as
in scope, so an outage never blocks legitimate customers.
"""

from __future__ import annotations

import difflib
import re
from typing import Callable

from backend.config import settings

# Evidence that a question is about Airtel's own products. Only words that
# are distinctive to telecom / DTH / Airtel products count. Generic words
# ("bill", "data", "plan", "account", "payment", "call", "connection",
# "remote", "password", "otp", "balance", "bank", "net", "internet", ...)
# are deliberately NOT here: "pay my electricity bill" or "reset my bank
# password" contain them too. A question whose only evidence is generic
# words is "unsure" and goes to the LLM check (or, in rules-only mode, is
# let through).
_STRONG_TERMS = {
    "airtel", "recharge", "recharged", "prepaid", "postpaid", "sim", "esim",
    "wifi", "wi-fi", "broadband", "fibre", "fiber", "router", "modem",
    "dth", "set-top", "settop", "stb", "xstream", "mnp", "porting",
    "roaming", "dnd", "4g", "5g",
    # common typos that are cheaper to list than to fuzzy-match
    "postpiad", "recharg", "rechage", "rechrage", "brodband", "broadbnd",
    "prepad", "wfi",
}

# Typo tolerance for the longer distinctive words (difflib, same first letter).
_FUZZY_TARGETS = ("airtel", "recharge", "prepaid", "postpaid", "broadband",
                  "roaming", "xstream")
_FUZZY_CUTOFF = 0.84

# Topics that are clearly not Airtel. Checked only when there is no strong
# Airtel evidence, so "pay electricity bill with Airtel Payments Bank" is
# still in scope while "pay my electricity bill" is not.
_OTHER_DOMAIN = re.compile(
    r"\b(electricity|electric|bijli|water\s+bill|gas\s+bill|lpg|cylinder|"
    r"credit\s*card|mutual\s+funds?|share\s+market|stock\s+market|income\s+tax|"
    r"itr|insurance|flights?|train|irctc|movies?|cricket|weather|recipe|"
    r"restaurants?|petrol|diesel|passport|rent|salary|mortgage|home\s+loan|"
    r"car\s+loan|school\s+fees?|property\s+tax)\b",
    re.IGNORECASE,
)

_COMPETITORS = re.compile(
    r"\b(jio|jiofiber|reliance|vodafone|vi|bsnl|mtnl|tata\s*play|tataplay|"
    r"dish\s*tv|d2h|sun\s*direct|act\s*fibernet|hathway)\b",
    re.IGNORECASE,
)

# Mentioning a competitor is fine when the customer is moving to or from it.
_SWITCH_INTENT = re.compile(
    r"\b(port|porting|mnp|switch|switching|shift|leave|leaving|disconnect|"
    r"cancel|close|migrate|convert|transfer)\b",
    re.IGNORECASE,
)

_COMPARE_INTENT = re.compile(
    r"\b(vs|versus|compare|comparison|better|cheaper|best)\b", re.IGNORECASE
)

OUT_OF_SCOPE_REPLY_EN = (
    "I can only help with Airtel services - prepaid, postpaid, WiFi "
    "broadband, DTH, Airtel Payments Bank and Airtel Black. Is there "
    "something about your Airtel connection I can help with?"
)
OUT_OF_SCOPE_REPLY_HI = (
    "Main sirf Airtel services mein help kar sakta hoon - prepaid, "
    "postpaid, WiFi broadband, DTH, Airtel Payments Bank aur Airtel Black. "
    "Aapke Airtel connection se related koi sawaal hai?"
)

_SCOPE_PROMPT = (
    "You are a filter for an Airtel customer-support chatbot. Airtel "
    "services: prepaid and postpaid mobile, WiFi broadband, DTH TV, Airtel "
    "Payments Bank, Airtel Black bundles, SIM, porting, roaming, bills, "
    "recharges, customer support.\n"
    "Is the customer message below a question or problem about those "
    "services? Messages may be English or Hinglish, short, and may contain "
    "typos. If it could plausibly be about a phone, internet, TV or "
    "Airtel bank-account problem, answer YES. Answer NO only when it is "
    "clearly about something else. Answer with exactly one word: YES or NO.\n\n"
    "Message: otp nahi aa raha\nAnswer: YES\n"
    "Message: net bahut slow hai\nAnswer: YES\n"
    "Message: bill galat aaya hai\nAnswer: YES\n"
    "Message: how do I pay my electricity bill\nAnswer: NO\n"
    "Message: weather today\nAnswer: NO\n"
    "Message: best pizza near me\nAnswer: NO\n\n"
    "Message: {question}\nAnswer:"
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9\-]+", text.lower()))


def _has_strong_term(text: str) -> bool:
    tokens = _tokens(text)
    if tokens & _STRONG_TERMS:
        return True
    for tok in tokens:
        if len(tok) >= 5 and tok[0].isalpha():
            for target in _FUZZY_TARGETS:
                if tok[0] == target[0] and difflib.SequenceMatcher(None, tok, target).ratio() >= _FUZZY_CUTOFF:
                    return True
    return False


def rule_verdict(question: str) -> str:
    """Return "in", "out" or "unsure" using only cheap rules."""
    text = question.strip()
    if _COMPETITORS.search(text) and not _SWITCH_INTENT.search(text):
        return "out"
    if _COMPETITORS.search(text) and _COMPARE_INTENT.search(text):
        return "out"
    if _has_strong_term(text):
        return "in"
    if _OTHER_DOMAIN.search(text):
        return "out"
    return "unsure"


def llm_verdict(question: str, complete: Callable[..., str]) -> bool:
    """True if the LLM says the question is about Airtel services."""
    answer = complete(_SCOPE_PROMPT.format(question=question), temperature=0.0, max_tokens=3)
    return answer.strip().upper().startswith("YES")


def is_in_scope(
    question: str,
    *,
    mode: str | None = None,
    complete: Callable[..., str] | None = None,
) -> tuple[bool, str]:
    """
    Returns (in_scope, reason). reason is one of:
    "disabled", "rule-in", "rule-out", "rules-unsure-pass", "llm-in",
    "llm-out", "llm-error".
    """
    mode = settings.scope_check_mode if mode is None else mode
    if mode == "off":
        return True, "disabled"

    verdict = rule_verdict(question)
    if verdict == "in":
        return True, "rule-in"
    if verdict == "out":
        return False, "rule-out"

    if mode != "rules+llm":
        # rules only: unsure questions are let through
        return True, "rules-unsure-pass"

    if complete is None:
        from backend.llm import complete as _complete

        complete = _complete
    try:
        return (True, "llm-in") if llm_verdict(question, complete) else (False, "llm-out")
    except Exception:
        return True, "llm-error"


def refusal_text(language: str) -> str:
    return OUT_OF_SCOPE_REPLY_HI if language == "hinglish" else OUT_OF_SCOPE_REPLY_EN
