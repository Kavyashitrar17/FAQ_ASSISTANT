from typing import Generator

from backend.llm import stream_chat


def stream_answer(prompt: str) -> Generator[str, None, None]:
    """Yield tokens one by one from the configured LLM provider."""
    yield from stream_chat(prompt)
