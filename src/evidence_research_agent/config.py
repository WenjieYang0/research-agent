from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    deepseek_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openai_tracing_enabled: bool = False
    openai_trace_include_sensitive_data: bool = False
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"
    deepseek_fast_model: str = "deepseek-v4-flash"
    fast_router_max_output_tokens: int = Field(default=1500, ge=256, le=16000)
    fast_answer_max_output_tokens: int = Field(default=3000, ge=256, le=16000)
    fast_editor_max_output_tokens: int = Field(default=6000, ge=512, le=32000)
    planner_max_output_tokens: int = Field(default=6000, ge=512, le=32000)
    writer_max_output_tokens: int = Field(default=12000, ge=1000, le=64000)
    synthesis_max_output_tokens: int = Field(default=5000, ge=512, le=32000)
    incremental_planner_max_output_tokens: int = Field(default=5000, ge=512, le=32000)
    incremental_writer_max_output_tokens: int = Field(default=8000, ge=1000, le=32000)

    database_url: str = "postgresql+asyncpg://research:research@localhost:5432/evidence_research"
    artifacts_dir: Path = Path("artifacts")
    max_search_queries: int = Field(default=4, ge=1, le=10)
    max_results_per_query: int = Field(default=5, ge=1, le=20)
    max_sources_per_run: int = Field(default=8, ge=1, le=50)
    max_evidence_per_query: int = Field(default=3, ge=1, le=10)
    max_research_iterations: int = Field(default=3, ge=1, le=4)
    max_total_search_queries: int = Field(default=12, ge=2, le=20)
    min_sources_before_synthesis: int = Field(default=4, ge=1, le=20)
    fetch_concurrency: int = Field(default=3, ge=1, le=10)
    fetch_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)
    max_document_bytes: int = Field(default=8_000_000, ge=100_000)
    max_model_network_retries: int = Field(default=2, ge=0, le=5)
    max_structured_output_retries: int = Field(default=2, ge=0, le=5)
    max_writer_citation_retries: int = Field(default=2, ge=0, le=5)
    max_writer_grounding_retries: int = Field(default=1, ge=0, le=3)
    model_retry_backoff_seconds: float = Field(default=0.5, ge=0.0, le=10.0)
    worker_poll_seconds: float = Field(default=2.0, ge=0.2, le=30.0)
    worker_lease_seconds: int = Field(default=45, ge=15, le=600)
    worker_heartbeat_seconds: int = Field(default=10, ge=2, le=120)
    run_max_attempts: int = Field(default=3, ge=1, le=10)
    run_retry_backoff_seconds: int = Field(default=10, ge=1, le=3600)
    stage_timeout_seconds: float = Field(default=180.0, ge=10.0, le=1800.0)

    hybrid_retrieval_enabled: bool = True
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    embedding_cache_dir: Path = Path(".model_cache/fastembed")
    retrieval_timeout_seconds: float = Field(default=35.0, ge=2.0, le=180.0)
    rerank_candidates: int = Field(default=20, ge=4, le=100)
    coverage_lexical_threshold: float = Field(default=0.04, ge=0.0, le=1.0)
    coverage_semantic_threshold: float = Field(default=0.32, ge=0.0, le=1.0)
    coverage_strong_source_threshold: float = Field(default=0.68, ge=0.0, le=1.0)

    context_window_tokens: int = Field(default=64_000, ge=8_000, le=1_000_000)
    context_compaction_trigger_ratio: float = Field(default=0.70, ge=0.30, le=0.95)
    recent_context_tokens: int = Field(default=8_000, ge=1_000, le=50_000)
    retrieved_history_items: int = Field(default=6, ge=0, le=20)
    memory_summary_max_tokens: int = Field(default=3_000, ge=500, le=12_000)
    context_safety_margin_tokens: int = Field(default=2_048, ge=256, le=32_000)
    max_evidence_context_tokens: int = Field(default=24_000, ge=1_000, le=200_000)

    @property
    def deepseek_key(self) -> str:
        if self.deepseek_api_key is None:
            raise RuntimeError("DEEPSEEK_API_KEY is missing. Copy .env.example to .env and set it.")
        return self.deepseek_api_key.get_secret_value()

    @property
    def tavily_key(self) -> str:
        if self.tavily_api_key is None:
            raise RuntimeError("TAVILY_API_KEY is missing. Copy .env.example to .env and set it.")
        return self.tavily_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
