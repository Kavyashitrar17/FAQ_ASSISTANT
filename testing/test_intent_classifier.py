"""
Unit tests for backend.generation.query_rewriter.classify_intent.

Covers all six intents: greeting, closing, clarification, affirmative
continuation, negative continuation, and new_query — including the
history-dependent fallback behavior (continuation-type intents require a
prior assistant turn; without one they fall back to new_query).

Run with: pytest backend/tests/test_intent_classifier.py -v
"""
import pytest

from backend.generation.query_rewriter import classify_intent, Intent


ASSISTANT_TURN = [
    {"role": "user", "content": "How do I recharge my prepaid?"},
    {"role": "assistant", "content": "You can recharge via the Airtel Thanks app."},
]

NO_HISTORY: list[dict] = []


# ── GREETING ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["hi", "Hello", "hey", "good morning", "namaste", "Hii!"])
def test_greeting_no_history(text):
    assert classify_intent(text, NO_HISTORY) == Intent.GREETING


def test_greeting_mid_conversation():
    # Greeting should still be detected even with prior history.
    assert classify_intent("hello", ASSISTANT_TURN) == Intent.GREETING


def test_greeting_does_not_match_embedded_question():
    # "hi" is not a standalone greeting here — this should NOT match.
    assert classify_intent(
        "hi, how do I recharge my prepaid plan and check validity",
        NO_HISTORY,
    ) != Intent.GREETING


# ── CLOSING ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "text", ["thanks", "thank you so much", "bye", "that's all", "ok bye", "shukriya"]
)
def test_closing(text):
    assert classify_intent(text, ASSISTANT_TURN) == Intent.CLOSING


def test_closing_no_history():
    assert classify_intent("bye", NO_HISTORY) == Intent.CLOSING


# ── CLARIFICATION (requires prior assistant turn) ────────────────────────

@pytest.mark.parametrize(
    "text",
    ["what do you mean?", "I don't understand", "can you clarify that",
     "explain that again please", "kya matlab"],
)
def test_clarification_with_history(text):
    assert classify_intent(text, ASSISTANT_TURN) == Intent.CLARIFICATION


def test_clarification_without_history_falls_back_to_new_query():
    assert classify_intent("what do you mean?", NO_HISTORY) == Intent.NEW_QUERY


# ── AFFIRMATIVE CONTINUATION (requires prior assistant turn) ─────────────

@pytest.mark.parametrize(
    "text", ["yes", "ok", "continue", "tell me more", "go on", "sure", "haan"]
)
def test_affirmative_continuation_with_history(text):
    assert classify_intent(text, ASSISTANT_TURN) == Intent.CONTINUATION


def test_affirmative_continuation_without_history_falls_back_to_new_query():
    # "yes" as the very first message of a conversation has nothing to
    # continue, so it must be treated as a new query.
    assert classify_intent("yes", NO_HISTORY) == Intent.NEW_QUERY


# ── NEGATIVE CONTINUATION (requires prior assistant turn) ────────────────

@pytest.mark.parametrize(
    "text", ["no", "nope", "nahi", "that didn't work", "still not working"]
)
def test_negative_continuation_with_history(text):
    assert classify_intent(text, ASSISTANT_TURN) == Intent.NEGATIVE_CONTINUATION


def test_negative_continuation_without_history_falls_back_to_new_query():
    assert classify_intent("no", NO_HISTORY) == Intent.NEW_QUERY


# ── NEW_QUERY ──────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "text",
    [
        "How do I check my data balance?",
        "What are the Airtel Black plans?",
        "mera wifi slow hai",
        "How do I port my number to Airtel?",
    ],
)
def test_new_query_with_and_without_history(text):
    assert classify_intent(text, NO_HISTORY) == Intent.NEW_QUERY
    assert classify_intent(text, ASSISTANT_TURN) == Intent.NEW_QUERY


# ── Sanity: every Intent value is reachable and the set is exhaustive ────

def test_all_intents_covered_by_taxonomy():
    expected = {
        Intent.GREETING, Intent.CLOSING, Intent.CLARIFICATION,
        Intent.CONTINUATION, Intent.NEGATIVE_CONTINUATION, Intent.NEW_QUERY,
    }
    assert Intent.ALL == expected


# ── Regression tests ──────────────────────────────────────────────────────
#
# These cover a real false-positive bug: short Hinglish sentences often
# contain "nahi" ("not") as ordinary sentence content, not as a bare "no"
# response. A naive substring/whole-word match on continuation phrases
# misclassified genuinely new questions as NEGATIVE_CONTINUATION whenever
# they happened to contain "nahi" (or similar) within a short message,
# causing retrieval to be skipped and stale docs from an unrelated
# previous turn to be reused.

@pytest.mark.parametrize(
    "text",
    [
        "wifi nahi chal raha hai",          # "wifi isn't working"
        "mera wifi kaam nahi kar raha",     # "my wifi isn't working" (variant phrasing)
        "mera data khatam ho gaya hai",     # "my data has run out"
        "recharge nahi ho raha hai",        # "recharge isn't going through"
        "signal nahi aa raha",              # "no signal coming"
    ],
)
def test_new_hinglish_question_not_misclassified_as_negative_continuation(text):
    # These are brand-new questions that happen to contain common words
    # like "nahi" or "hai" — they must be classified as NEW_QUERY, not
    # NEGATIVE_CONTINUATION, even with a prior assistant turn in history.
    assert classify_intent(text, ASSISTANT_TURN) == Intent.NEW_QUERY


@pytest.mark.parametrize("text", ["nahi", "yes please", "ok sure"])
def test_short_genuine_continuation_replies_still_match(text):
    # Bare continuation replies, optionally with a small filler word, must
    # still be correctly classified — the stricter matching should not
    # over-correct and start missing real continuation signals.
    result = classify_intent(text, ASSISTANT_TURN)
    assert result in {Intent.CONTINUATION, Intent.NEGATIVE_CONTINUATION}


def test_bare_no_is_negative_continuation():
    assert classify_intent("no", ASSISTANT_TURN) == Intent.NEGATIVE_CONTINUATION


def test_no_thanks_classifies_as_closing():
    # "no thanks" reads as a closing/decline remark, not a continuation
    # and not an unrelated new question.
    assert classify_intent("no thanks", ASSISTANT_TURN) == Intent.CLOSING