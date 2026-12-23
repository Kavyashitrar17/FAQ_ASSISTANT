"""
api_client.py - tiny client for the /chat/stream endpoint, shared by the
latency and refusal scripts. Pure helpers (is_refusal, percentile, summarise)
need no server and are unit-tested.
"""

from __future__ import annotations

import json
import time
import uuid

REFUSAL_MARKERS = (
    "i can only help with airtel",             # scope refusal (English)
    "main sirf airtel services",               # scope refusal (Hinglish)
    "i could not find that in my knowledge base",
    "mujhe is baare mein koi information nahi mili",
)


def is_refusal(answer: str) -> bool:
    lowered = " ".join(answer.lower().split())
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (pct in 0-100). Empty list -> nan."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarise(values: list[float]) -> dict:
    return {
        "n": len(values),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "max": round(max(values), 3) if values else float("nan"),
        "mean": round(sum(values) / len(values), 3) if values else float("nan"),
    }


def ask(
    question: str,
    base_url: str = "http://127.0.0.1:8000",
    conversation_id: str | None = None,
    history: list[dict] | None = None,
    timeout: float = 300.0,
) -> dict:
    """Send one question; return answer text, sources and timings (seconds)."""
    import requests

    payload = {
        "question": question,
        "conversation_id": conversation_id or f"eval-{uuid.uuid4().hex[:10]}",
        "history": history or [],
    }
    start = time.perf_counter()
    first_token = None
    answer, meta = "", {}
    with requests.post(
        base_url.rstrip("/") + "/chat/stream", json=payload, stream=True, timeout=timeout
    ) as resp:
        resp.raise_for_status()
        for raw in resp.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            if data.get("token"):
                if first_token is None:
                    first_token = time.perf_counter() - start
                answer += data["token"]
            if data.get("done"):
                meta = data
    total = time.perf_counter() - start
    return {
        "answer": answer,
        "sources": meta.get("sources", []),
        "intent": meta.get("intent"),
        "rewritten_query": meta.get("rewritten_query"),
        "first_token_s": first_token if first_token is not None else total,
        "total_s": total,
    }
