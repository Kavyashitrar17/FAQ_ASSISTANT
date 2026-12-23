"""
hallucination.py - lightweight grounding check for generated answers.

What it does (and does not do):
  * It is a LEXICAL check, not a semantic one. It catches the most
    damaging failure for a support bot - an invented number (price, days,
    speed) - and answers that share little vocabulary with the retrieved
    FAQ text.
  * It cannot catch a fluent answer that reuses the right words with the
    wrong meaning. Do not describe it as "hallucination detection".

Hinglish answers skip the word-overlap test (the FAQs are written in
English, so overlap is meaningless) but still get the number check.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document

from backend.config import settings

_UNCERTAINTY_PHRASES = [
    "i could not find",
    "not available in the context",
    "not mentioned",
    "i don't know",
    "no information",
    "mujhe is baare mein koi information nahi mili",
    "i can only help with airtel",
    "main sirf airtel services",
]

GROUNDING_NOTE_EN = (
    "\n\nNote: I could not fully verify part of this answer against Airtel's "
    "FAQ. Please confirm details such as prices and timelines with Airtel "
    "support."
)
GROUNDING_NOTE_HI = (
    "\n\nNote: Is jawab ka kuch hissa main Airtel FAQ se pura verify nahi kar "
    "paya. Price aur timeline jaisi details Airtel support se confirm kar lein."
)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"\b[a-z]{4,}\b")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def grounding_report(answer: str, docs: list[Document]) -> dict:
    """Return overlap, unsupported numbers and whether the model abstained."""
    lowered = answer.lower()
    abstained = any(p in lowered for p in _UNCERTAINTY_PHRASES)

    doc_text = " ".join(d.page_content for d in docs).lower()
    doc_words = set(_WORD.findall(doc_text))
    answer_words = set(_WORD.findall(lowered))
    overlap = (
        len(answer_words & doc_words) / len(answer_words) if answer_words else 0.0
    )

    doc_numbers = _numbers(doc_text)
    unsupported = sorted(n for n in _numbers(answer) if n not in doc_numbers)

    return {
        "abstained": abstained,
        "overlap": round(overlap, 3),
        "unsupported_numbers": unsupported,
    }


def is_grounded(answer: str, docs: list[Document], language: str = "english") -> bool:
    report = grounding_report(answer, docs)
    if report["abstained"]:
        return True
    if report["unsupported_numbers"]:
        return False
    if language == "hinglish":
        return True
    return report["overlap"] >= settings.grounding_min_overlap


def add_confidence_note(
    answer: str, docs: list[Document], language: str = "english"
) -> str:
    """Append a short caution when the answer is not supported by the docs."""
    if not settings.grounding_check_enabled or not answer.strip():
        return answer
    if is_grounded(answer, docs, language):
        return answer
    note = GROUNDING_NOTE_HI if language == "hinglish" else GROUNDING_NOTE_EN
    return answer + note
