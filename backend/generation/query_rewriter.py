import re
import ollama
from backend.logger import logger

client = ollama.Client(host="http://localhost:11434")


# ── Intent taxonomy ──────────────────────────────────────────────────────
#
# Six intents, each routed differently in api.py:
#
#   GREETING               -> no retrieval, no docs needed at all
#   CLOSING                -> no retrieval, no docs needed at all
#   CONTINUATION            -> skip retrieval, reuse last_docs, extend answer
#   NEGATIVE_CONTINUATION   -> skip retrieval, reuse last_docs, offer alternative
#   CLARIFICATION           -> skip retrieval, reuse last_docs, re-explain simply
#   NEW_QUERY               -> normal rewrite_query() + full retrieval pipeline
#
# NEGATIVE_CONTINUATION is now a distinct intent value rather than a
# secondary boolean flag layered on top of CONTINUATION. This removes the
# need for a separate is_negative_continuation() helper — the intent
# itself carries that information, and callers (api.py, prompt.py) branch
# on intent value alone.
class Intent:
    GREETING = "greeting"
    CLOSING = "closing"
    CLARIFICATION = "clarification"
    CONTINUATION = "continuation"
    NEGATIVE_CONTINUATION = "negative_continuation"
    NEW_QUERY = "new_query"

    ALL = {
        GREETING, CLOSING, CLARIFICATION,
        CONTINUATION, NEGATIVE_CONTINUATION, NEW_QUERY,
    }

    # Intents that require reusing previously retrieved docs. If no prior
    # docs exist for the conversation, api.py falls back to NEW_QUERY.
    CONTEXT_DEPENDENT = {CONTINUATION, NEGATIVE_CONTINUATION, CLARIFICATION}

    # Intents that need no retrieval AND no previous docs at all.
    NO_RETRIEVAL_NEEDED = {GREETING, CLOSING}


# ── Phrase sets ──────────────────────────────────────────────────────────

_GREETING_PHRASES = {
    "hi", "hii", "hiii", "hello", "hey", "heya", "yo",
    "good morning", "good afternoon", "good evening",
    "namaste", "namaskar", "hola",
}

_CLOSING_PHRASES = {
    "thanks", "thank you", "thankyou", "thanks a lot", "thank you so much",
    "ok thanks", "okay thanks", "great thanks", "that's all", "thats all",
    "that is all", "no more questions", "nothing else", "bye", "goodbye",
    "bye bye", "see you", "shukriya", "dhanyavad", "theek hai bye",
    "ok bye", "done thanks", "all good thanks", "thanks bye",
}

_CLARIFICATION_PHRASES = {
    "what do you mean", "what does that mean", "what do you mean by that",
    "i don't understand", "i dont understand", "can you explain",
    "can you clarify", "please clarify", "please explain",
    "explain that again", "explain again", "not clear", "unclear",
    "i didn't get that", "i didnt get that", "kya matlab",
    "samajh nahi aaya", "samjha nahi", "samajh nahi aya",
    "matlab kya hai", "clarify", "confusing", "i'm confused", "im confused",
}

_AFFIRMATIVE_CONTINUATION_PHRASES = {
    "ha", "haa", "haan", "yes", "ok", "okay", "k", "kk", "sure", "theek",
    "theek hai", "thik", "thik hai", "bilkul", "hnji", "yep", "yup",
    "alright", "achha", "acha",
    "continue", "go on", "go ahead", "keep going", "carry on",
    "tell me more", "more", "more info", "more information",
    "elaborate", "please continue", "and then", "what else",
    "next", "proceed",
}

_NEGATIVE_CONTINUATION_PHRASES = {
    "no", "nope", "nahi", "nai", "naa", "nahin", "na", "not really",
    "that didn't work", "that did not work", "still not working",
    "didn't help", "did not help", "not working", "no luck",
}


def _normalise(text: str) -> str:
    text = text.lower().strip()
    text = text.strip("?!.,;:'\"")
    text = re.sub(r"\s+", " ", text)
    return text


# Small connector/filler words that can legitimately appear alongside a
# continuation phrase without changing its meaning (e.g. "yes please",
# "no thanks", "ok sure"). Deliberately NOT populated with any topical
# words (wifi, recharge, balance, etc.) — those must always disqualify a
# match, which is exactly what causes "wifi nahi chal raha hai" to be
# correctly rejected below.
_FILLER_WORDS = {"please", "plz", "so", "yaar", "bhai", "just", "really", "very"}


def _phrase_vocab(phrases: set[str]) -> set[str]:
    vocab: set[str] = set()
    for phrase in phrases:
        vocab.update(phrase.split())
    return vocab


def _matches(norm: str, phrases: set[str], max_words: int = 6) -> bool:
    """
    True if `norm` exactly equals a known phrase, OR (for short
    multi-word messages only) every word belongs to that phrase set's
    vocabulary AND at least one word is a genuine phrase word.

    Bare single-word messages ("no", "nahi", "ok") are handled by EXACT
    match only (via the `norm in phrases` check above) — they do NOT fall
    through to the vocab-based heuristic below. This matters because a
    generic function word like "no" or "nahi" can appear embedded inside
    an unrelated multi-word phrase in a DIFFERENT category (e.g. "no" is
    part of the closing phrase "no more questions"); without this
    restriction, a bare "no" would incorrectly satisfy the vocab check for
    that other category before ever reaching the category it actually
    belongs to. Requiring single-word messages to be an exact standalone
    entry avoids that cross-category leakage entirely, while multi-word
    messages ("can you clarify that", "wifi nahi chal raha hai") still use
    the fuller vocab check, which is safe there because unrelated content
    words (wifi, chal, raha, hai) reliably fail the all-words-in-vocab test.
    """
    if norm in phrases:
        return True

    words = norm.split()
    if not words or len(words) > max_words:
        return False

    if len(words) == 1:
        # Already checked for exact membership above and failed — a bare
        # single word must not match via the looser multi-word heuristic.
        return False

    vocab = _phrase_vocab(phrases) | _FILLER_WORDS
    if not all(w in vocab for w in words):
        return False

    phrase_words = _phrase_vocab(phrases)
    if not any(w in phrase_words for w in words):
        return False

    return True


def classify_intent(question: str, history: list[dict]) -> str:
    """
    Classifies a user turn into one of the six Intent values.

    Order matters:
      1. GREETING and CLOSING are checked first and do not require any
         prior conversation — a bare "hi" is a greeting whether it's the
         first message or the tenth.
      2. CLARIFICATION, CONTINUATION, and NEGATIVE_CONTINUATION all
         require a prior assistant turn to make sense as concepts —
         there must be something to clarify/continue/push back on. If
         there is no prior assistant turn, these fall through to
         NEW_QUERY instead.
      3. Anything else is NEW_QUERY.
    """
    norm = _normalise(question)

    if _matches(norm, _GREETING_PHRASES, max_words=4):
        logger.info(f"INTENT={Intent.GREETING} | '{question}'")
        return Intent.GREETING

    if _matches(norm, _CLOSING_PHRASES, max_words=6):
        logger.info(f"INTENT={Intent.CLOSING} | '{question}'")
        return Intent.CLOSING

    has_prior_assistant_turn = any(m.get("role") == "assistant" for m in (history or []))

    if has_prior_assistant_turn:
        if _matches(norm, _CLARIFICATION_PHRASES, max_words=8):
            logger.info(f"INTENT={Intent.CLARIFICATION} | '{question}'")
            return Intent.CLARIFICATION

        if _matches(norm, _NEGATIVE_CONTINUATION_PHRASES, max_words=5):
            logger.info(f"INTENT={Intent.NEGATIVE_CONTINUATION} | '{question}'")
            return Intent.NEGATIVE_CONTINUATION

        if _matches(norm, _AFFIRMATIVE_CONTINUATION_PHRASES, max_words=5):
            logger.info(f"INTENT={Intent.CONTINUATION} | '{question}'")
            return Intent.CONTINUATION

    logger.info(f"INTENT={Intent.NEW_QUERY} | '{question}'")
    return Intent.NEW_QUERY


# ── Multi-intent splitter (pre-existing, currently unused by api.py — left
#    as-is, not part of this redesign) ────────────────────────────────────

_SPLIT_MARKERS = [" aur ", " and ", " also ", " bhi ", " + ", " & "]


def split_intents(question: str) -> list[str]:
    """
    Splits a query into sub-intents if conjunctions are found.
    Returns a list with 1 item (original) if no split is needed,
    or 2+ items if multiple intents are detected.
    """
    lower = question.lower()
    for marker in _SPLIT_MARKERS:
        if marker in lower:
            parts = [p.strip() for p in question.split(marker.strip()) if p.strip()]
            if len(parts) >= 2:
                return parts
    return [question]


# ── Existing rewrite template (unchanged) ────────────────────────────────────

_REWRITE_TEMPLATE = """\
You are a query rewriter for a conversational RAG system.

Your tasks:

1. Rewrite the current question ONLY if it depends on previous conversation context.
2. If the query is written in Hinglish (Hindi written in English letters), translate it into clear English.
3. If the query is already standalone and in English, return it unchanged.
4. Preserve Airtel-specific terminology.
5. Do not add information not present in the question or conversation.
6. Output ONLY the rewritten query.

Examples:
If the question is written partially or fully in Hindi/Hinglish,
rewrite it into clear English while preserving meaning.

Examples:

Question:
prepaid recharge kaise karu

Rewrite:
How do I recharge my prepaid connection?

Question:
mera wifi slow hai

Rewrite:
Why is my Wi-Fi slow?

Question:
mera kyc update nahi ho raha

Rewrite:
Why is my KYC update not working?

Question:
international roaming ka charge kya hai

Rewrite:
What are the charges for international roaming?
---

Conversation history:
{history}

Current question:
{question}

Rewritten question:
"""


def rewrite_query(question: str, history: list[dict]) -> str:
    """
    Rewrites a question into a standalone query using conversation history.

    NOTE: Only called for NEW_QUERY intent (see classify_intent). All other
    intents (greeting, closing, clarification, continuation,
    negative_continuation) are handled entirely upstream in api.py without
    calling this function.
    """
    if not history:
        return question

    logger.info(f"REWRITING QUERY: {question}")

    recent = history[-6:]
    history_str = "\n".join(
        f"{m['role']}: {m['content']}" for m in recent
    )

    prompt = _REWRITE_TEMPLATE.format(
        history=history_str,
        question=question
    )

    response = client.chat(
        model="llama3.2:3b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0, "num_predict": 80},
    )

    rewritten = response["message"]["content"].strip()
    logger.info(f"REWRITTEN QUERY: {rewritten}")

    if not rewritten or len(rewritten) < 3 or len(rewritten) > 200:
        return question

    return rewritten