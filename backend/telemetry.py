"""
telemetry.py - append-only JSON-lines logs for requests and feedback.

One line per request makes latency and quality measurable after the fact
(P50/P95 per stage, refusal rate, cache hit rate) without any extra service.
"""

from __future__ import annotations

import json
import os
import threading
import time

from backend.config import settings

_lock = threading.Lock()


def _append(path: str, record: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with _lock, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass  # logging must never break a chat turn


def log_request(record: dict) -> None:
    _append(settings.request_log_path, {"ts": round(time.time(), 3), **record})


def log_feedback(record: dict) -> None:
    _append(settings.feedback_log_path, {"ts": round(time.time(), 3), **record})
