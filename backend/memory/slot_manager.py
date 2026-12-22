"""
slot_manager.py

Adds structured conversational memory ("slots") to an existing RAG chatbot
without changing its architecture. Plugs into the existing Conversation
State object, and is consumed by the existing Retrieval and Prompt
Engineering stages.

No new services. No new endpoints. No frontend/API changes.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# 1. Slot schema
# ---------------------------------------------------------------------------
# "scalar" slots: last known value wins (never overwritten by an empty guess)
# "list" slots:   values accumulate, deduplicated

SLOT_SCHEMA: Dict[str, str] = {
    "service": "scalar",                       # Fiber, DTH, Mobile Prepaid, Mobile Postpaid
    "issue": "scalar",                          # Slow Internet, No Connectivity, Billing Issue, ...
    "plan": "scalar",                           # plan name/id, if mentioned
    "location": "scalar",                       # city / pincode
    "device": "scalar",                         # Router, Set-Top Box, Phone
    "troubleshooting_steps_completed": "list",  # e.g. ["router_restart", "checked_cables"]
    "preferred_language": "scalar",             # Hindi, English, ...
    "current_topic": "scalar",                  # last active topic, derived from issue/service
}


# ---------------------------------------------------------------------------
# 2. Rule-based extraction (fast, deterministic, zero extra LLM cost)
# ---------------------------------------------------------------------------

SERVICE_KEYWORDS: Dict[str, List[str]] = {
    "Fiber": ["airtel fiber", "fiber", "broadband", "wifi", "wi-fi"],
    "DTH": ["dth", "set top box", "set-top box", "digital tv"],
    "Mobile Prepaid": ["prepaid", "recharge"],
    "Mobile Postpaid": ["postpaid", "monthly bill"],
}

ISSUE_KEYWORDS: Dict[str, List[str]] = {
    "Slow Internet": ["slow", "buffering", "lagging", "speed issue", "slow internet"],
    "No Connectivity": ["not working", "no internet", "down", "outage", "no signal", "disconnected", "still not working"],
    "Billing Issue": ["overcharged", "wrong bill", "billing issue", "charged twice", "extra charge"],
    "Recharge Issue": ["recharge failed", "recharge not done", "payment failed", "recharge issue"],
}

DEVICE_KEYWORDS: Dict[str, List[str]] = {
    "Router": ["router", "modem"],
    "Set-Top Box": ["set top box", "set-top box", "stb"],
    "Phone": ["phone", "handset", "mobile"],
}

TROUBLESHOOTING_KEYWORDS: Dict[str, List[str]] = {
    "router_restart": [
        "restarted the router", "restarted router", "rebooted the router",
        "restart the router", "power cycled", "reset the router",
    ],
    "checked_cables": ["checked the cable", "checked cables", "cable connection checked"],
    "reinstalled_app": ["reinstalled the app", "reinstalled app", "reinstalled my app"],
    "checked_recharge_status": ["checked recharge status", "checked my recharge"],
}

LANGUAGE_KEYWORDS: Dict[str, List[str]] = {
    "Hindi": ["hindi mein", "hindi please", "in hindi", "hindi me"],
    "English": ["in english", "english please"],
}

# Simple negation guard so "I have NOT restarted the router" doesn't get
# mis-recorded as completed. This is intentionally lightweight — for higher
# accuracy on negation, rely on the optional LLM extractor below.
NEGATION_WINDOW = re.compile(r"\b(not|haven't|havent|never|didn't|didnt)\b", re.IGNORECASE)


# Slots that describe the person, not the current problem; they survive a
# topic switch.
_PERSON_LEVEL_SLOTS = ("preferred_language", "location")

# Follow-up detection (used to decide whether slot context may be added to a
# retrieval query). "nahi"/"hai" are deliberately NOT cues: they appear in
# ordinary Hinglish questions and would leak old context.
_FOLLOW_UP_MAX_WORDS = 8
_FOLLOW_UP_CUES = re.compile(
    r"\b(still|again|same|it|its|that|this|those|these|also|too|then|yet|"
    r"abhi bhi|phir|fir|wahi|wahi wala)\b",
    re.IGNORECASE,
)


def _find_first_match(text: str, keyword_map: Dict[str, List[str]]) -> Optional[str]:
    for label, keywords in keyword_map.items():
        for kw in keywords:
            if kw in text:
                return label
    return None


def _find_all_matches_guarded(text: str, keyword_map: Dict[str, List[str]]) -> List[str]:
    """Like _find_first_match but returns all matches, skipping ones that
    appear directly negated within a short word window before the match."""
    matches: List[str] = []
    for label, keywords in keyword_map.items():
        for kw in keywords:
            idx = text.find(kw)
            if idx == -1:
                continue
            window = text[max(0, idx - 20): idx]
            if NEGATION_WINDOW.search(window):
                continue
            matches.append(label)
            break
    return matches


def extract_slots_rule_based(user_message: str) -> Dict[str, Any]:
    """Deterministic keyword/regex extraction. Fast, cheap, always runs."""
    text = user_message.lower()

    extracted: Dict[str, Any] = {}

    service = _find_first_match(text, {k: [s.lower() for s in v] for k, v in SERVICE_KEYWORDS.items()})
    if service:
        extracted["service"] = service

    issue = _find_first_match(text, {k: [s.lower() for s in v] for k, v in ISSUE_KEYWORDS.items()})
    if issue:
        extracted["issue"] = issue

    device = _find_first_match(text, {k: [s.lower() for s in v] for k, v in DEVICE_KEYWORDS.items()})
    if device:
        extracted["device"] = device

    language = _find_first_match(text, {k: [s.lower() for s in v] for k, v in LANGUAGE_KEYWORDS.items()})
    if language:
        extracted["preferred_language"] = language

    steps = _find_all_matches_guarded(text, {k: [s.lower() for s in v] for k, v in TROUBLESHOOTING_KEYWORDS.items()})
    if steps:
        extracted["troubleshooting_steps_completed"] = steps

    # current_topic is derived, not independently extracted
    if issue or service:
        extracted["current_topic"] = issue or service

    return extracted


# ---------------------------------------------------------------------------
# 3. Merge logic — this is what guarantees "never duplicate information"
#    and "remember across turns instead of re-asking"
# ---------------------------------------------------------------------------

def merge_slots(existing: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Merge newly extracted slots into existing slots without duplication.

    - scalar slots: only overwritten if the new value is non-empty
    - list slots:   union, deduplicated, order-preserving
    """
    merged = dict(existing) if existing else {}

    for key, value in new.items():
        slot_type = SLOT_SCHEMA.get(key, "scalar")

        if slot_type == "list":
            current_list: List[Any] = list(merged.get(key, []))
            for item in value if isinstance(value, list) else [value]:
                if item not in current_list:
                    current_list.append(item)
            merged[key] = current_list
        else:
            if value:  # never overwrite a known fact with an empty/None guess
                merged[key] = value

    merged["_updated_at"] = time.time()
    return merged


# ---------------------------------------------------------------------------
# 4. Optional LLM-based extractor factory
#    Uses the EXISTING prompt-engineering pillar — just a different prompt —
#    so no new model/service is introduced.
# ---------------------------------------------------------------------------

SLOT_EXTRACTION_SYSTEM_PROMPT = """You extract structured support-conversation slots from a single user \
message. Return ONLY a JSON object (no prose, no markdown fences) with any of these keys you can \
confidently infer from THIS message alone. Omit keys you cannot infer. Do not guess.

Keys and allowed value types:
- service: string (e.g. "Fiber", "DTH", "Mobile Prepaid", "Mobile Postpaid")
- issue: string (e.g. "Slow Internet", "No Connectivity", "Billing Issue", "Recharge Issue")
- plan: string
- location: string
- device: string (e.g. "Router", "Set-Top Box", "Phone")
- troubleshooting_steps_completed: array of short snake_case strings describing steps the user \
says they ALREADY completed (do not include steps they say they have NOT done)
- preferred_language: string
"""


def make_llm_slot_extractor(
    llm_complete: Callable[[str, str], str],
    model: Optional[str] = None,
) -> Callable[[str], Dict[str, Any]]:
    """Wrap your existing LLM completion function into a slot extractor.

    `llm_complete` should be your existing chat-completion call, with the
    signature (system_prompt, user_message) -> raw_text_response. This
    reuses your existing prompt-engineering infrastructure instead of
    introducing a new model integration.
    """
    import json

    def _extract(user_message: str) -> Dict[str, Any]:
        raw = llm_complete(SLOT_EXTRACTION_SYSTEM_PROMPT, user_message)
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw.split("\n", 1)[-1] if "\n" in raw else raw
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return {}
        return {k: v for k, v in data.items() if k in SLOT_SCHEMA}

    return _extract


# ---------------------------------------------------------------------------
# 5. SlotManager — the single integration point for the rest of the app
# ---------------------------------------------------------------------------

@dataclass
class SlotManager:
    llm_extractor: Optional[Callable[[str], Dict[str, Any]]] = None

    def extract(self, user_message: str) -> Dict[str, Any]:
        """Run rule-based extraction, then optionally enrich with LLM extraction."""
        slots = extract_slots_rule_based(user_message)
        if self.llm_extractor is not None:
            try:
                llm_slots = self.llm_extractor(user_message)
                slots = merge_slots(slots, llm_slots)
            except Exception:
                # extraction failures must never break the chat turn
                pass
        return slots

    def update(self, conversation_state: Dict[str, Any], user_message: str) -> Dict[str, Any]:
        """Extract slots from the latest user message and merge into
        conversation_state['slots']. Call this once per turn, right after
        the user message is received — this is the only write path."""
        conversation_state.setdefault("slots", {})
        new_slots = self.extract(user_message)
        existing = conversation_state["slots"]

        # Topic switch: the user now names a DIFFERENT service than the one
        # we were tracking (e.g. Fiber -> Mobile Prepaid). Facts about the old
        # topic (issue, device, plan, completed steps) must not leak into the
        # new one, so drop them and keep only person-level facts.
        new_service = new_slots.get("service")
        old_service = existing.get("service")
        if new_service and old_service and new_service != old_service:
            existing = {k: v for k, v in existing.items() if k in _PERSON_LEVEL_SLOTS}

        conversation_state["slots"] = merge_slots(existing, new_slots)
        return conversation_state["slots"]

    def get(self, conversation_state: Dict[str, Any]) -> Dict[str, Any]:
        return conversation_state.get("slots", {})

    def format_for_prompt(self, slots: Dict[str, Any]) -> str:
        """Render known slots as a compact context block for the system/user prompt."""
        if not slots:
            return ""

        lines = []
        label_map = {
            "service": "Service",
            "issue": "Reported Issue",
            "plan": "Plan",
            "location": "Location",
            "device": "Device",
            "preferred_language": "Preferred Language",
            "current_topic": "Current Topic",
        }
        for key, label in label_map.items():
            if slots.get(key):
                lines.append(f"- {label}: {slots[key]}")

        steps = slots.get("troubleshooting_steps_completed")
        if steps:
            readable = ", ".join(s.replace("_", " ") for s in steps)
            lines.append(f"- Troubleshooting already completed by user: {readable}")

        if not lines:
            return ""

        return (
            "Known context from this conversation (do NOT ask the user to repeat "
            "or redo any of this):\n" + "\n".join(lines)
        )

    def is_follow_up(self, user_message: str) -> bool:
        """True only for a short message that depends on earlier context,
        e.g. 'still not working' or 'it is slow again'. A message that names
        its own service, or that has no follow-up cue ('weather today',
        'what is airtel black'), is self-contained and must NOT be enriched."""
        text = user_message.lower()
        if len(text.split()) > _FOLLOW_UP_MAX_WORDS:
            return False
        own = extract_slots_rule_based(user_message)
        if own.get("service"):
            return False
        return bool(own.get("issue")) or bool(_FOLLOW_UP_CUES.search(text))

    def build_retrieval_query(self, user_message: str, slots: Dict[str, Any]) -> str:
        """Augment the raw user message with slot context so hybrid retrieval
        (BM25 + vector) surfaces the right documents for short follow-ups
        like 'still not working'. Self-contained questions are returned
        unchanged, so old slots can never pollute an unrelated query."""
        if not self.is_follow_up(user_message):
            return user_message
        parts = [user_message]
        if slots.get("service"):
            parts.append(str(slots["service"]))
        if slots.get("issue"):
            parts.append(str(slots["issue"]))
        if slots.get("device"):
            parts.append(str(slots["device"]))
        return " | ".join(parts)

    def excluded_troubleshooting_steps(self, slots: Dict[str, Any]) -> List[str]:
        """Steps already completed — use this to filter/deprioritize retrieved
        troubleshooting docs so the bot doesn't suggest them again."""
        return list(slots.get("troubleshooting_steps_completed", []))