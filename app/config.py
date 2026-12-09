"""Application configuration loaded from environment variables or .env."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for MCP-RAG-Guard."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "mcp-rag-guard"
    app_env: str = "production"
    log_level: str = "INFO"

    storage_backend: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql://mcp_app_role:mcp_app_password@db:5432/mcp_rag_guard"

    embedding_provider: Literal["local_deterministic", "openai"] = "local_deterministic"
    llm_provider: Literal["local_deterministic", "openai", "anthropic"] = "local_deterministic"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    llm_model: str = "gpt-4o-mini-2024-07-18"

    openai_api_key: str | None = Field(default=None)
    anthropic_api_key: str | None = Field(default=None)

    # Hybrid retrieval and grounding parameters
    rrf_k: int = 60
    default_top_k: int = 5
    grounding_min_bm25: float = 0.35
    grounding_min_vector: float = 0.14
    grounding_min_term_overlap: float = 0.25

    # Token pricing (USD per 1M tokens) and prompt caching economics
    # Modeled on production GPT-4o / Claude 3.5 Sonnet tier rates
    input_cost_per_1m_usd: float = 2.50
    cached_input_cost_per_1m_usd: float = 0.25
    output_cost_per_1m_usd: float = 10.00
    system_prompt_prefix_tokens: int = 1280

    # Rate limit and DLQ defaults
    default_rate_limit_rpm: int = 60
    default_daily_token_budget: int = 500_000
    dlq_max_retries: int = 3
    dlq_base_backoff_seconds: float = 2.0


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
