"""Pydantic v2 domain, RAG, MCP, and telemetry schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RoleScope = Literal["read_only", "write_scoped"]
RAGStatus = Literal["grounded", "insufficient_evidence", "budget_exceeded", "rate_limited"]
MCPCallStatus = Literal[
    "ok",
    "denied_rbac",
    "validation_error",
    "budget_exceeded",
    "rate_limited",
    "queued_dlq",
    "not_found",
]
DLQStatus = Literal["pending", "retrying", "recovered", "exhausted"]


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class TenantConfig(BaseModel):
    """Tenant security boundary, token budget, and rate-limit configuration."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=2, max_length=64)
    name: str = Field(..., min_length=2, max_length=128)
    role_scope: RoleScope = "read_only"
    daily_token_budget: int = Field(default=500_000, gt=0)
    rate_limit_rpm: int = Field(default=60, gt=0)
    prompt_cache_enabled: bool = True


class DocumentChunk(BaseModel):
    """A single tenant-scoped document chunk with 1536-dim embedding."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(..., min_length=2, max_length=64)
    doc_id: str = Field(..., min_length=2, max_length=64)
    chunk_index: int = Field(..., ge=0)
    title: str = Field(..., min_length=1, max_length=200)
    source_uri: str = Field(..., min_length=1, max_length=300)
    content: str = Field(..., min_length=1, max_length=8000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(default_factory=list)

    @property
    def citation_tag(self) -> str:
        """Canonical inline citation marker."""
        return f"[{self.doc_id}:{self.chunk_index}]"


class RetrievedChunk(BaseModel):
    """Ranked chunk returned from hybrid BM25 + vector RRF retrieval."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    chunk_index: int
    citation: str
    title: str
    source_uri: str
    content: str
    bm25_score: float
    vector_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rrf_score: float


class TelemetryRecord(BaseModel):
    """Per-request structured observability and cost accounting record."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(default_factory=utc_now)
    request_id: str
    tenant_id: str
    endpoint: str
    status: str
    latency_ms: float = Field(..., ge=0.0)
    tokens_in: int = Field(..., ge=0)
    tokens_out: int = Field(..., ge=0)
    cached_tokens_in: int = Field(default=0, ge=0)
    cost_usd: float = Field(..., ge=0.0)
    uncached_cost_usd: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    model_name: str = "gpt-4o-mini-2024-07-18"
    tool_name: str | None = None
    dlq_id: str | None = None
    retry_count: int | None = None
    rate_limit_remaining: int | None = None


class RAGQueryRequest(BaseModel):
    """Request payload for /v1/rag/query."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str | None = Field(default=None, min_length=2, max_length=64)
    query: str = Field(..., min_length=3, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=20)
    use_prompt_cache: bool | None = None


class RAGQueryResponse(BaseModel):
    """Grounded response or deterministic insufficient-evidence refusal."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    status: RAGStatus
    answer: str
    citations: list[str] = Field(default_factory=list)
    citation_fidelity_verified: bool = True
    refusal_reason: str | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    telemetry: TelemetryRecord


class MCPToolDescriptor(BaseModel):
    """MCP protocol tool specification exposed to authorized callers."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    required_scope: RoleScope
    estimated_tokens: int
    input_schema: dict[str, Any]


class MCPToolCallRequest(BaseModel):
    """Request payload for /v1/mcp/tools/call."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str | None = Field(default=None, min_length=2, max_length=64)
    actor_role: RoleScope | None = None
    tool_name: str = Field(..., min_length=2, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)


class MCPToolCallResponse(BaseModel):
    """Structured outcome of a permission-scoped MCP tool invocation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    tenant_id: str
    actor_role: RoleScope
    tool_name: str
    status: MCPCallStatus
    result: dict[str, Any] | None = None
    error: str | None = None
    dlq_id: str | None = None
    retry_after_seconds: int | None = None
    telemetry: TelemetryRecord


class ToolAuditLog(BaseModel):
    """Immutable audit record for an MCP tool call."""

    model_config = ConfigDict(extra="forbid")

    id: str
    request_id: str
    tenant_id: str
    actor_role: RoleScope
    tool_name: str
    arguments_hash: str
    status: str
    denial_reason: str | None = None
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    created_at: datetime = Field(default_factory=utc_now)


class DeadLetterRecord(BaseModel):
    """Dead-letter queue entry for transient tool failures."""

    model_config = ConfigDict(extra="forbid")

    id: str
    request_id: str
    tenant_id: str
    tool_name: str
    payload: dict[str, Any]
    error_message: str
    retry_count: int = 0
    max_retries: int = 3
    next_retry_at: datetime
    status: DLQStatus = "pending"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class TelemetrySummary(BaseModel):
    """Aggregated telemetry, cost economics, and queue state."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: str
    total_requests: int
    cache_hits: int
    cache_hit_rate: float
    total_tokens_in: int
    total_tokens_out: int
    total_cached_tokens_in: int
    daily_token_budget: int
    tokens_remaining: int
    total_cost_usd: float
    cost_per_1k_queries_cached_usd: float
    cost_per_1k_queries_uncached_usd: float
    p50_latency_ms: float
    p95_latency_ms: float
    dlq_pending: int
    dlq_recovered: int
    dlq_exhausted: int
    recent_logs: list[TelemetryRecord] = Field(default_factory=list)
    recent_audit_logs: list[ToolAuditLog] = Field(default_factory=list)
