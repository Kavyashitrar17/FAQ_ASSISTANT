"""
llm.py - one place that talks to the language model.

Two providers behind the same two functions:
  * "ollama"            - local Ollama server (default, what the project used)
  * "openai_compatible" - any hosted API with an OpenAI-style
                          /chat/completions endpoint (Groq, OpenRouter, ...)

Select with environment variables (see backend/config.py):
  LLM_PROVIDER=openai_compatible
  LLM_API_BASE_URL=https://api.groq.com/openai/v1
  LLM_API_KEY=...
  LLM_API_MODEL=<model name at that provider>
"""

from __future__ import annotations

import json
from typing import Generator, Iterable

from backend.config import settings

_ollama_client = None


def _get_ollama():
    global _ollama_client
    if _ollama_client is None:
        import ollama  # imported lazily so hosted-only deployments need no Ollama

        _ollama_client = ollama.Client(host=settings.ollama_base_url)
    return _ollama_client


# ── OpenAI-compatible helpers (pure functions so they can be unit-tested) ──

def build_openai_payload(
    prompt: str, *, temperature: float, max_tokens: int, stream: bool, model: str
) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }


def parse_sse_lines(lines: Iterable[bytes | str]) -> Generator[str, None, None]:
    """Yield text deltas from an OpenAI-style server-sent-events stream."""
    for raw in lines:
        if not raw:
            continue
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            return
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        for choice in chunk.get("choices", []):
            delta = (choice.get("delta") or {}).get("content")
            if delta:
                yield delta


def _openai_headers() -> dict:
    return {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }


def _openai_url() -> str:
    if not settings.llm_api_base_url:
        raise RuntimeError(
            "LLM_PROVIDER=openai_compatible but LLM_API_BASE_URL is not set"
        )
    return settings.llm_api_base_url.rstrip("/") + "/chat/completions"


# ── Public API ──────────────────────────────────────────────────────────

def stream_chat(
    prompt: str,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> Generator[str, None, None]:
    """Yield answer tokens one by one."""
    temperature = settings.temperature if temperature is None else temperature
    max_tokens = settings.max_tokens if max_tokens is None else max_tokens

    if settings.llm_provider == "openai_compatible":
        import requests

        payload = build_openai_payload(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            model=settings.llm_api_model,
        )
        with requests.post(
            _openai_url(),
            headers=_openai_headers(),
            json=payload,
            stream=True,
            timeout=settings.llm_timeout_seconds,
        ) as resp:
            resp.raise_for_status()
            yield from parse_sse_lines(resp.iter_lines())
        return

    stream = _get_ollama().chat(
        model=settings.ollama_model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={
            "temperature": temperature,
            "top_p": 0.85,
            "num_predict": max_tokens,
        },
    )
    for chunk in stream:
        token = chunk["message"]["content"]
        if token:
            yield token


def complete(prompt: str, *, temperature: float = 0.0, max_tokens: int = 80) -> str:
    """One short non-streaming completion (query rewriting, scope check)."""
    if settings.llm_provider == "openai_compatible":
        import requests

        payload = build_openai_payload(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
            model=settings.llm_api_model,
        )
        resp = requests.post(
            _openai_url(),
            headers=_openai_headers(),
            json=payload,
            timeout=settings.llm_timeout_seconds,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    response = _get_ollama().chat(
        model=settings.ollama_model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature, "num_predict": max_tokens},
    )
    return response["message"]["content"].strip()
