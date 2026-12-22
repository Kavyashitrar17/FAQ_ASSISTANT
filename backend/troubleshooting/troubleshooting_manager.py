"""
TroubleshootingManager — core orchestration for the Guided Troubleshooting
Engine.

============================================================================
INTEGRATION CONTRACT (adapt these to your real classes in api.py)
============================================================================
This manager does not know about your storage layer or Slot Manager
internals. It only needs three things, injected as plain callables/values
per call so nothing here has to import your existing modules (avoiding
any risk of circular imports or accidental edits to them):

1. `state: TroubleshootingState`
   The troubleshooting sub-state for THIS conversation, pulled from your
   existing conversation state object, e.g.:

       ts_state = TroubleshootingState.from_dict(
           conversation_state.get("troubleshooting")
       )

2. `slots: dict`
   The current slot values for this turn, as already produced by your
   existing Slot Manager, expected to optionally contain:
       - "issue"   e.g. "Slow Internet" / "slow_internet"
       - "service" e.g. "Fiber"
       - "device"  e.g. "Router"

3. `user_message: str`
   The raw text the user just sent.

The manager returns a `TroubleshootingTurnResult` containing the reply
text and the (possibly mutated) state to persist back into your
conversation state — persistence itself stays your responsibility, e.g.:

       result = manager.handle_turn(state, slots, user_message)
       conversation_state["troubleshooting"] = result.state.to_dict()
       send_response(result.reply_text)

See the bottom of this file for a `should_trigger_troubleshooting()`
helper you can call from api.py's existing intent-routing branch.
============================================================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
from .models import TroubleshootingState, TroubleshootingStatus
from .flows import FLOWS, ISSUE_KEYWORD_ALIASES


# ----------------------------------------------------------------------
# Recognized user confirmation phrases (case-insensitive, substring match)
# ----------------------------------------------------------------------
_CONFIRMATION_PATTERNS = [
    r"\bdone\b",
    r"\bcompleted\b",
    r"\byes\b",
    r"\bok(ay)?\b",
    r"\bfinished\b",
    r"\balready did\b",
    r"\bi did that\b",
    r"\bi've done\b",
    r"\bhave done\b",
]
_CONFIRMATION_RE = re.compile("|".join(_CONFIRMATION_PATTERNS), re.IGNORECASE)

# Phrases that should NOT be treated as a plain confirmation even though
# they contain "yes"/"no" etc., because they're answering a branch question
# instead (handled separately via branch matching, checked first).


@dataclass
class TroubleshootingTurnResult:
    reply_text: str
    state: TroubleshootingState
    escalated: bool = False


class TroubleshootingManager:
    """Stateless engine — all state is passed in/out explicitly per call."""

    def __init__(self, flows: Optional[Dict[str, Any]] = None):
        self.flows = flows if flows is not None else FLOWS

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------
    def handle_turn(
        self,
        state: TroubleshootingState,
        slots: Dict[str, Any],
        user_message: str,
    ) -> TroubleshootingTurnResult:
        """
        Advance (or start) a troubleshooting flow for this turn.
        """
        user_message = (user_message or "").strip()

        if not state.is_active():
            return self._start_new_flow(state, slots, user_message)

        return self._continue_flow(state, slots, user_message)

    # ------------------------------------------------------------------
    # Starting a flow
    # ------------------------------------------------------------------
    def _start_new_flow(
        self,
        state: TroubleshootingState,
        slots: Dict[str, Any],
        user_message: str,
    ) -> TroubleshootingTurnResult:
        flow_id = self._resolve_flow_id(slots, user_message)

        if not flow_id or flow_id not in self.flows:
            # Nothing we can confidently troubleshoot — caller should fall
            # back to the existing RAG pipeline for this turn.
            return TroubleshootingTurnResult(
                reply_text=(
                    "I can help troubleshoot this step by step, but I need a bit more detail "
                    "about the issue you're facing. Could you describe it in a few words, "
                    "e.g. 'slow internet' or 'no internet'?"
                ),
                state=state,
            )

        flow = self.flows[flow_id]
        state.reset()
        state.flow_id = flow_id
        state.issue = flow["label"]
        state.status = TroubleshootingStatus.IN_PROGRESS
        state.pending_step_id = flow["start"]

        step = flow["steps"][flow["start"]]
        reply = self._render_intro() + self._render_step(step, step_number=1)

        if self._is_terminal(step):
            state.mark_step_completed(step["id"])
            state.pending_step_id = None
            state.status = TroubleshootingStatus.COMPLETED

        return TroubleshootingTurnResult(reply_text=reply, state=state)

    # ------------------------------------------------------------------
    # Continuing an active flow
    # ------------------------------------------------------------------
    def _continue_flow(
        self,
        state: TroubleshootingState,
        slots: Dict[str, Any],
        user_message: str,
    ) -> TroubleshootingTurnResult:
        if state.flow_id is None:
           return self._start_new_flow(state, slots, user_message)
        flow = self.flows.get(state.flow_id)
        if not flow:
            # Defensive: stale/unknown flow id, restart detection.
            state.reset()
            return self._start_new_flow(state, slots, user_message)

        current_step_id = state.pending_step_id
        current_step = flow["steps"].get(current_step_id)
        if not current_step:
            return self._escalate(state, reason="flow_state_error")

        next_step_id, matched = self._resolve_next_step(current_step, user_message, state)

        if not matched:
            # User didn't confirm and didn't give a recognizable branch answer.
            # Re-prompt the same step rather than silently skipping it.
            reply = (
                "No problem — take your time.\n\n"
                + self._render_step(current_step, step_number=None, restate=True)
            )
            return TroubleshootingTurnResult(reply_text=reply, state=state)

        # Mark current step completed (requirement 4: never repeat it)
        if current_step_id is not None:
         state.mark_step_completed(current_step_id)

        if next_step_id is None:
            return self._escalate(state, reason="flow_exhausted")

        next_step = flow["steps"].get(next_step_id)
        if not next_step:
            return self._escalate(state, reason="missing_next_step")

        # Requirement 4: skip any step already completed (defensive, in case
        # of flows with converging branches / re-entrant paths).
        guard = 0
        while state.has_completed(next_step_id) and guard < len(flow["steps"]):
            following = next_step.get("next")
            if following is None:
                return self._escalate(state, reason="flow_exhausted")
            next_step_id = following
            next_step = flow["steps"].get(next_step_id)
            if not next_step:
                return self._escalate(state, reason="missing_next_step")
            guard += 1

        state.pending_step_id = next_step_id
        reply = self._render_acknowledgement() + self._render_step(next_step, step_number=None)

        if self._is_terminal(next_step):
            state.mark_step_completed(next_step_id)
            state.pending_step_id = None
            state.status = TroubleshootingStatus.COMPLETED

        return TroubleshootingTurnResult(reply_text=reply, state=state)

    # ------------------------------------------------------------------
    # Step resolution helpers
    # ------------------------------------------------------------------
    def _resolve_next_step(
        self,
        step: Dict[str, Any],
        user_message: str,
        state: TroubleshootingState,
    ) -> Tuple[Optional[str], bool]:
        """
        Returns (next_step_id_or_None, matched_bool).
        matched=False means we couldn't interpret the user's reply and
        should re-prompt instead of advancing.
        """
        normalized = user_message.strip().lower()

        if step["type"] == "question" and step.get("branches"):
            branch_key = self._match_branch(normalized, step["branches"])
            if branch_key is not None:
                if step.get("context_key"):
                    state.collected_context[step["context_key"]] = user_message.strip()
                return step["branches"][branch_key], True
            # Fall through: maybe they answered with a plain confirmation
            # phrase instead of a branch option — treat as "didn't answer
            # the question", re-prompt rather than guessing.
            return None, False

        # Instruction-type step (or question with no branches): accept
        # standard confirmation phrases as requirement 5 specifies.
        if _CONFIRMATION_RE.search(normalized):
            return step.get("next"), True

        return None, False

    @staticmethod
    def _is_terminal(step: Dict[str, Any]) -> bool:
        """
        True only for steps explicitly flagged `auto_close`: these are
        informational dead-ends (e.g. a branch outcome like "LOS is red ->
        raise a service request") whose own prompt IS the final message,
        so the session should close right after showing it.

        Steps that simply have `next: None` because they're the last
        actionable step in a normal linear chain (e.g. "reset the modem")
        are NOT auto-closed here — they still show "Reply Done" and, once
        confirmed, fall through to the generic requirement-7 escalation
        message via _escalate().
        """
        return bool(step.get("auto_close"))

    @staticmethod
    def _match_branch(normalized_message: str, branches: Dict[str, str]) -> Optional[str]:
        for keyword in branches.keys():
            if keyword in normalized_message:
                return keyword
        return None

    # ------------------------------------------------------------------
    # Issue / flow detection (requirement 2 & 3)
    # ------------------------------------------------------------------
    def _resolve_flow_id(self, slots: Dict[str, Any], user_message: str) -> Optional[str]:
        # 1) Prefer the Slot Manager's resolved "issue" slot.
        raw_issue = (slots or {}).get("issue")
        if raw_issue:
            normalized = self._normalize_issue_label(raw_issue)
            if normalized in self.flows:
                return normalized

        # 2) Fall back to keyword matching against the raw message, so the
        #    engine still works even before the Slot Manager has filled
        #    the "issue" slot on the very first turn.
        lowered = (user_message or "").lower()
        for flow_id, keywords in ISSUE_KEYWORD_ALIASES.items():
            if any(kw in lowered for kw in keywords):
                return flow_id

        return None

    @staticmethod
    def _normalize_issue_label(raw_issue: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", raw_issue.strip().lower()).strip("_")

    # ------------------------------------------------------------------
    # Escalation (requirement 7)
    # ------------------------------------------------------------------
    def _escalate(self, state: TroubleshootingState, reason: str) -> TroubleshootingTurnResult:
        state.status = TroubleshootingStatus.ESCALATED
        reply = (
            "We've completed all available troubleshooting steps for this issue.\n\n"
            "I recommend raising a service request so our team can investigate further."
        )
        return TroubleshootingTurnResult(reply_text=reply, state=state, escalated=True)

    # ------------------------------------------------------------------
    # Rendering helpers (kept simple/plain-text; swap for your existing
    # response formatter if you have one — this does not touch streaming)
    # ------------------------------------------------------------------
    @staticmethod
    def _render_intro() -> str:
        return "Let's troubleshoot this together.\n\n"

    @staticmethod
    def _render_acknowledgement() -> str:
        return "Great, thanks.\n\n"

    @staticmethod
    def _render_step(step: Dict[str, Any], step_number: Optional[int], restate: bool = False) -> str:
        header = f"Step {step_number}\n\n" if step_number else ""
        body = step["prompt"]

        footer = ""
        if step["type"] == "question" and step.get("options"):
            options_block = "\n".join(f"• {opt}" for opt in step["options"])
            footer = f"\n\n{options_block}"
        elif step["type"] == "instruction" and not step.get("auto_close"):
            footer = '\n\nReply "Done" once completed.'

        return f"{header}{body}{footer}"


# ----------------------------------------------------------------------
# Convenience helper for api.py's routing logic
# ----------------------------------------------------------------------
def should_trigger_troubleshooting(
    intent: str,
    existing_state: Optional[TroubleshootingState],
    technical_intents: Optional[set] = None,
) -> bool:
    """
    Decide whether this turn should be routed to the Troubleshooting
    Engine instead of the normal RAG pipeline.

    - If a troubleshooting session is already IN_PROGRESS, always continue it
      (so follow-ups like "Done" or "Green" don't get swallowed by intent
      re-classification).
    - Otherwise, trigger only when the Intent Classifier says this is a
      technical-support turn. Adjust `technical_intents` to match your
      actual 6 intent labels.
    """
    if existing_state and existing_state.is_active():
        return True

    technical_intents = technical_intents or {"technical_support", "troubleshooting"}
    return intent in technical_intents