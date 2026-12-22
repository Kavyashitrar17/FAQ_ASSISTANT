"""
Data models for the Guided Troubleshooting Engine.

TroubleshootingState is designed to be embedded as a single attribute
inside your EXISTING conversation state object, e.g.:

    conversation_state.troubleshooting: Optional[TroubleshootingState]

No new database or storage layer is introduced. If your conversation
state is a dict rather than an object, store it as:

    conversation_state["troubleshooting"] = state.to_dict()

and rehydrate with TroubleshootingState.from_dict(...).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, List, Dict, Any


class TroubleshootingStatus(str, Enum):
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    ESCALATED = "escalated"
    COMPLETED = "completed"


@dataclass
class TroubleshootingState:
    """Per-conversation troubleshooting memory."""

    # Which flow we're running, e.g. "slow_internet"
    flow_id: Optional[str] = None

    # Human-readable issue label, e.g. "Slow Internet"
    issue: Optional[str] = None

    # Step id currently awaiting user action/response
    pending_step_id: Optional[str] = None

    # Step ids the user has already completed (never re-asked)
    completed_steps: List[str] = field(default_factory=list)

    # Free-form facts collected during the flow, e.g. {"los_light": "red"}
    collected_context: Dict[str, Any] = field(default_factory=dict)

    status: TroubleshootingStatus = TroubleshootingStatus.NOT_STARTED

    def is_active(self) -> bool:
        return self.status == TroubleshootingStatus.IN_PROGRESS

    def mark_step_completed(self, step_id: str) -> None:
        if step_id and step_id not in self.completed_steps:
            self.completed_steps.append(step_id)

    def has_completed(self, step_id: str) -> bool:
        return step_id in self.completed_steps

    def reset(self) -> None:
        self.flow_id = None
        self.issue = None
        self.pending_step_id = None
        self.completed_steps = []
        self.collected_context = {}
        self.status = TroubleshootingStatus.NOT_STARTED

    # --- (De)serialization helpers, useful if conversation state is a dict/JSON blob ---

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TroubleshootingState":
        if not data:
            return cls()
        data = dict(data)
        status = data.get("status", TroubleshootingStatus.NOT_STARTED.value)
        data["status"] = TroubleshootingStatus(status)
        return cls(**data)