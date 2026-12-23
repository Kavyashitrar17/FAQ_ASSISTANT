from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Every field can be overridden with an environment variable of the same
    # name (e.g. LLM_PROVIDER=openai_compatible) or a local .env file.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Models
    ollama_model: str = "llama3.2:3b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM provider: "ollama" (local, default) or "openai_compatible"
    # (any hosted API that speaks the OpenAI chat-completions protocol).
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    llm_api_base_url: str = ""          # e.g. https://api.groq.com/openai/v1
    llm_api_key: str = ""
    llm_api_model: str = ""             # model name at that provider
    llm_timeout_seconds: float = 120.0

    # Retrieval
    semantic_top_k: int = 10       # fetch wide, filter narrow
    bm25_top_k: int = 10
    final_top_k: int = 5           # after reranking
    similarity_threshold: float = 0.35   # cosine; below -> discard

    # Memory
    history_window: int = 6        # last N messages kept verbatim
    summarise_after: int = 12      # summarise older turns

    # Generation
    temperature: float = 0.15
    max_tokens: int = 512

    # Scope check: "off" | "rules" | "rules+llm"
    #   rules      - keyword / competitor rules only (no extra LLM call)
    #   rules+llm  - rules first, one short yes/no LLM call for the rest
    scope_check_mode: str = "rules+llm"

    # Grounding note appended to answers whose numbers/words are not in the
    # retrieved FAQ text.
    grounding_check_enabled: bool = True
    grounding_min_overlap: float = 0.35

    # Paths
    faiss_path: str = "vector_store/faiss_index"
    bm25_path: str = "vector_store/bm25_index.pkl"
    request_log_path: str = "logs/requests.jsonl"
    feedback_log_path: str = "logs/feedback.jsonl"

    # Debug-only HTTP endpoints (/cache, /testlog, /routes). Off by default.
    debug_endpoints: bool = False

    def llm_config_problems(self) -> list[str]:
        """Human-readable problems with the LLM settings (empty list = OK)."""
        if self.llm_provider == "ollama":
            return []
        if self.llm_provider != "openai_compatible":
            return [
                f"LLM_PROVIDER={self.llm_provider!r} is not supported "
                "(use 'ollama' or 'openai_compatible')"
            ]
        problems = []
        for env_name, value in (
            ("LLM_API_BASE_URL", self.llm_api_base_url),
            ("LLM_API_KEY", self.llm_api_key),
            ("LLM_API_MODEL", self.llm_api_model),
        ):
            if not value.strip():
                problems.append(f"{env_name} is empty but LLM_PROVIDER=openai_compatible")
        return problems


settings = Settings()
