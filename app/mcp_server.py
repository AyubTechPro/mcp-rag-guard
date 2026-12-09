"""Permission-scoped MCP tool registry with RBAC, schema validation, rate limiting, token cap, and DLQ."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import Settings
from app.models import (
    DeadLetterRecord,
    DocumentChunk,
    MCPToolCallRequest,
    MCPToolCallResponse,
    MCPToolDescriptor,
    RAGQueryRequest,
    RoleScope,
    TelemetryRecord,
    ToolAuditLog,
    utc_now,
)
from app.rag_engine import HybridRAGEngine
from app.storage import TenantScopedStore
from app.telemetry import compute_token_cost, emit_telemetry_log, estimate_tokens

SCOPE_PRIORITY: dict[RoleScope, int] = {
    "read_only": 1,
    "write_scoped": 2,
}


class TransientToolError(RuntimeError):
    """Recoverable downstream tool failure routed to the Dead-Letter Queue."""


# --- Strict Pydantic v2 input schemas for registered MCP tools ---


class SearchDocsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class AnswerGroundedArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    use_prompt_cache: bool | None = None


class GetUsageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_recent_audit: bool = False


class UpsertChunkArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[A-Z0-9-]+$")
    chunk_index: int = Field(..., ge=0, le=500)
    title: str = Field(..., min_length=3, max_length=200)
    source_uri: str = Field(..., min_length=5, max_length=300)
    content: str = Field(..., min_length=10, max_length=6000)


class CreateEscalationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: str = Field(..., pattern=r"^SEV-[1-4]$")
    summary: str = Field(..., min_length=5, max_length=300)
    cited_doc_id: str = Field(..., min_length=2, max_length=64)
    simulate_transient_failure: bool = False


class ReplayDLQArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dlq_id: str = Field(..., min_length=4, max_length=64)


@dataclass(frozen=True)
class RegisteredTool:
    """Internal registry entry binding metadata, RBAC scope, schema, and handler."""

    name: str
    description: str
    required_scope: RoleScope
    estimated_tokens: int
    args_model: type[BaseModel]
    handler: Callable[[str, BaseModel, str], dict[str, Any]]


class SlidingWindowRateLimiter:
    """Per-tenant 60-second sliding-window rate limiter."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check_and_consume(self, tenant_id: str, limit_rpm: int) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        now = time.monotonic()
        bucket = self._hits[tenant_id]
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= limit_rpm:
            oldest = bucket[0]
            retry_after = max(1, int(self.window_seconds - (now - oldest)) + 1)
            return False, 0, retry_after

        bucket.append(now)
        remaining = max(0, limit_rpm - len(bucket))
        return True, remaining, 0

    def reset(self, tenant_id: str | None = None) -> None:
        """Reset rate-limit state for tests or maintenance."""
        if tenant_id is None:
            self._hits.clear()
        else:
            self._hits.pop(tenant_id, None)


class PermissionScopedMCPServer:
    """MCP server enforcing per-tenant RBAC, JSON schema validation, rate limits, token caps, and DLQ."""

    def __init__(
        self,
        *,
        store: TenantScopedStore,
        rag_engine: HybridRAGEngine,
        settings: Settings,
        logger: logging.Logger,
    ) -> None:
        self.store = store
        self.rag_engine = rag_engine
        self.settings = settings
        self.logger = logger
        self.rate_limiter = SlidingWindowRateLimiter(window_seconds=60.0)
        self._tools: dict[str, RegisteredTool] = {}
        self._escalations: list[dict[str, Any]] = []
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        self.register_tool(
            RegisteredTool(
                name="rag.search_docs",
                description="Hybrid BM25 + pgvector RRF search strictly scoped to tenant RLS boundary.",
                required_scope="read_only",
                estimated_tokens=320,
                args_model=SearchDocsArgs,
                handler=self._handle_search_docs,
            )
        )
        self.register_tool(
            RegisteredTool(
                name="rag.answer_grounded",
                description="Grounded RAG answer with mandatory [doc_id:chunk] citations and refusal gate.",
                required_scope="read_only",
                estimated_tokens=1650,
                args_model=AnswerGroundedArgs,
                handler=self._handle_answer_grounded,
            )
        )
        self.register_tool(
            RegisteredTool(
                name="tenant.get_usage",
                description="Inspect tenant daily token budget, remaining balance, and DLQ state.",
                required_scope="read_only",
                estimated_tokens=120,
                args_model=GetUsageArgs,
                handler=self._handle_get_usage,
            )
        )
        self.register_tool(
            RegisteredTool(
                name="docs.upsert_chunk",
                description="Index a new or updated document chunk into the tenant pgvector partition.",
                required_scope="write_scoped",
                estimated_tokens=480,
                args_model=UpsertChunkArgs,
                handler=self._handle_upsert_chunk,
            )
        )
        self.register_tool(
            RegisteredTool(
                name="tickets.create_escalation",
                description="Create a compliance or incident escalation ticket with DLQ retry protection.",
                required_scope="write_scoped",
                estimated_tokens=260,
                args_model=CreateEscalationArgs,
                handler=self._handle_create_escalation,
            )
        )
        self.register_tool(
            RegisteredTool(
                name="dlq.replay_job",
                description="Replay a pending dead-letter queue job belonging to the caller tenant.",
                required_scope="write_scoped",
                estimated_tokens=200,
                args_model=ReplayDLQArgs,
                handler=self._handle_replay_dlq,
            )
        )

    def register_tool(self, tool: RegisteredTool) -> None:
        self._tools[tool.name] = tool

    def list_tools(self, actor_role: RoleScope | None = None) -> list[MCPToolDescriptor]:
        """Return MCP tool descriptors (optionally filtered by caller RBAC scope)."""
        descriptors: list[MCPToolDescriptor] = []
        for tool in self._tools.values():
            if actor_role is not None and SCOPE_PRIORITY[actor_role] < SCOPE_PRIORITY[tool.required_scope]:
                continue
            descriptors.append(
                MCPToolDescriptor(
                    name=tool.name,
                    description=tool.description,
                    required_scope=tool.required_scope,
                    estimated_tokens=tool.estimated_tokens,
                    input_schema=tool.args_model.model_json_schema(),
                )
            )
        return descriptors

    def _hash_arguments(self, arguments: dict[str, Any]) -> str:
        raw = json.dumps(arguments, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def _audit(
        self,
        *,
        request_id: str,
        tenant_id: str,
        actor_role: RoleScope,
        tool_name: str,
        arguments: dict[str, Any],
        status: str,
        latency_ms: float,
        denial_reason: str | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        self.store.record_audit_log(
            ToolAuditLog(
                id=f"aud-{uuid.uuid4().hex[:12]}",
                request_id=request_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool_name,
                arguments_hash=self._hash_arguments(arguments),
                status=status,
                denial_reason=denial_reason,
                latency_ms=round(latency_ms, 3),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=cost_usd,
            )
        )

    def _handle_search_docs(self, tenant_id: str, args: BaseModel, request_id: str) -> dict[str, Any]:
        typed = SearchDocsArgs.model_validate(args)
        chunks = self.rag_engine.retrieve(tenant_id=tenant_id, query=typed.query, top_k=typed.top_k)
        return {
            "tenant_id": tenant_id,
            "result_count": len(chunks),
            "chunks": [c.model_dump() for c in chunks],
        }

    def _handle_answer_grounded(self, tenant_id: str, args: BaseModel, request_id: str) -> dict[str, Any]:
        typed = AnswerGroundedArgs.model_validate(args)
        rag_resp = self.rag_engine.query(
            tenant_id=tenant_id,
            request=RAGQueryRequest(
                tenant_id=tenant_id,
                query=typed.query,
                top_k=typed.top_k,
                use_prompt_cache=typed.use_prompt_cache,
            ),
            request_id=request_id,
            endpoint="/v1/mcp/tools/call",
        )
        return {
            "status": rag_resp.status,
            "answer": rag_resp.answer,
            "citations": rag_resp.citations,
            "citation_fidelity_verified": rag_resp.citation_fidelity_verified,
            "refusal_reason": rag_resp.refusal_reason,
            "rag_tokens_in": rag_resp.telemetry.tokens_in,
            "rag_tokens_out": rag_resp.telemetry.tokens_out,
            "rag_cached_tokens_in": rag_resp.telemetry.cached_tokens_in,
            "rag_cache_hit": rag_resp.telemetry.cache_hit,
            "rag_cost_usd": rag_resp.telemetry.cost_usd,
        }

    def _handle_get_usage(self, tenant_id: str, args: BaseModel, request_id: str) -> dict[str, Any]:
        typed = GetUsageArgs.model_validate(args)
        tenant = self.store.get_tenant(tenant_id)
        used = self.store.get_daily_tokens_used(tenant_id)
        budget = tenant.daily_token_budget if tenant else 0
        dlq_items = self.store.list_dead_letters(tenant_id)
        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "daily_token_budget": budget,
            "tokens_used_today": used,
            "tokens_remaining": max(0, budget - used),
            "dlq_pending": sum(1 for d in dlq_items if d.status == "pending"),
            "dlq_recovered": sum(1 for d in dlq_items if d.status == "recovered"),
        }
        if typed.include_recent_audit:
            payload["recent_audit_count"] = len(self.store.list_audit_logs(tenant_id, limit=20))
        return payload

    def _handle_upsert_chunk(self, tenant_id: str, args: BaseModel, request_id: str) -> dict[str, Any]:
        typed = UpsertChunkArgs.model_validate(args)
        chunk = DocumentChunk(
            tenant_id=tenant_id,
            doc_id=typed.doc_id,
            chunk_index=typed.chunk_index,
            title=typed.title,
            source_uri=typed.source_uri,
            content=typed.content,
            metadata={"ingested_via": "mcp_tool", "request_id": request_id},
        )
        indexed = self.rag_engine.index_document(chunk)
        return {
            "indexed": True,
            "tenant_id": tenant_id,
            "citation": indexed.citation_tag,
            "embedding_dimensions": len(indexed.embedding),
        }

    def _handle_create_escalation(self, tenant_id: str, args: BaseModel, request_id: str) -> dict[str, Any]:
        typed = CreateEscalationArgs.model_validate(args)
        if typed.simulate_transient_failure:
            raise TransientToolError("Downstream incident tracker returned HTTP 503 Service Unavailable")
        ticket = {
            "ticket_id": f"ESC-{uuid.uuid4().hex[:8].upper()}",
            "tenant_id": tenant_id,
            "severity": typed.severity,
            "summary": typed.summary,
            "cited_doc_id": typed.cited_doc_id,
            "request_id": request_id,
            "created_at": utc_now().isoformat(),
        }
        self._escalations.append(ticket)
        return ticket

    def _handle_replay_dlq(self, tenant_id: str, args: BaseModel, request_id: str) -> dict[str, Any]:
        typed = ReplayDLQArgs.model_validate(args)
        replayed = self.replay_dead_letter(tenant_id=tenant_id, dlq_id=typed.dlq_id, force=True)
        return replayed

    def call_tool(
        self,
        *,
        tenant_id: str,
        actor_role: RoleScope,
        request: MCPToolCallRequest,
        request_id: str | None = None,
    ) -> MCPToolCallResponse:
        """Execute a permission-scoped MCP tool with full security and reliability controls."""
        started = time.perf_counter()
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        tool = self._tools.get(request.tool_name)
        tenant = self.store.get_tenant(tenant_id)

        if tenant is None:
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="denied_rbac",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=request.tool_name,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.denied_unknown_tenant")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=request.tool_name,
                status="denied_rbac",
                error=f"Unknown tenant '{tenant_id}'.",
                telemetry=telemetry,
            )

        if tool is None:
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="not_found",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=request.tool_name,
            )
            self._audit(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=request.tool_name,
                arguments=request.arguments,
                status="not_found",
                denial_reason="tool_not_registered",
                latency_ms=latency_ms,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.not_found")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=request.tool_name,
                status="not_found",
                error=f"Tool '{request.tool_name}' is not registered.",
                telemetry=telemetry,
            )

        # 1. Strict RBAC enforcement: effective scope is min(tenant.role_scope, actor_role)
        effective_priority = min(SCOPE_PRIORITY[tenant.role_scope], SCOPE_PRIORITY[actor_role])
        required_priority = SCOPE_PRIORITY[tool.required_scope]
        if effective_priority < required_priority:
            latency_ms = (time.perf_counter() - started) * 1000.0
            reason = (
                f"RBAC denied: tool '{tool.name}' requires '{tool.required_scope}', "
                f"caller has actor_role='{actor_role}' on tenant_scope='{tenant.role_scope}'."
            )
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="denied_rbac",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=tool.name,
            )
            self._audit(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                arguments=request.arguments,
                status="denied_rbac",
                denial_reason=reason,
                latency_ms=latency_ms,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.denied_rbac")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                status="denied_rbac",
                error=reason,
                telemetry=telemetry,
            )

        # 2. Per-tenant rate limit check
        allowed_rate, rate_remaining, retry_after = self.rate_limiter.check_and_consume(
            tenant_id, tenant.rate_limit_rpm
        )
        if not allowed_rate:
            latency_ms = (time.perf_counter() - started) * 1000.0
            reason = f"Rate limit exceeded ({tenant.rate_limit_rpm} req/min) for tenant '{tenant_id}'."
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="rate_limited",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=tool.name,
                rate_limit_remaining=0,
            )
            self._audit(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                arguments=request.arguments,
                status="rate_limited",
                denial_reason=reason,
                latency_ms=latency_ms,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.rate_limited")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                status="rate_limited",
                error=reason,
                retry_after_seconds=retry_after,
                telemetry=telemetry,
            )

        # 3. Strict Pydantic v2 JSON schema validation
        try:
            validated_args = tool.args_model.model_validate(request.arguments)
        except ValidationError as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            reason = f"Schema validation failed: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}"
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="validation_error",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=tool.name,
                rate_limit_remaining=rate_remaining,
            )
            self._audit(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                arguments=request.arguments,
                status="validation_error",
                denial_reason=reason,
                latency_ms=latency_ms,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.validation_error")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                status="validation_error",
                error=reason,
                telemetry=telemetry,
            )

        # 4. Per-tenant daily token budget enforcement
        tokens_used_today = self.store.get_daily_tokens_used(tenant_id)
        if tokens_used_today + tool.estimated_tokens > tenant.daily_token_budget:
            latency_ms = (time.perf_counter() - started) * 1000.0
            reason = (
                f"Daily token budget exceeded: used={tokens_used_today}, "
                f"estimated={tool.estimated_tokens}, cap={tenant.daily_token_budget}."
            )
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="budget_exceeded",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=tool.name,
                rate_limit_remaining=rate_remaining,
            )
            self._audit(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                arguments=request.arguments,
                status="budget_exceeded",
                denial_reason=reason,
                latency_ms=latency_ms,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.budget_exceeded")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                status="budget_exceeded",
                error=reason,
                telemetry=telemetry,
            )

        # 5. Execute tool with Dead-Letter Queue capture on transient failure
        try:
            result = tool.handler(tenant_id, validated_args, req_id)
        except TransientToolError as exc:
            dlq_record = self.store.enqueue_dead_letter(
                request_id=req_id,
                tenant_id=tenant_id,
                tool_name=tool.name,
                payload=request.arguments,
                error_message=str(exc),
                max_retries=self.settings.dlq_max_retries,
                base_backoff_seconds=self.settings.dlq_base_backoff_seconds,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="queued_dlq",
                latency_ms=round(latency_ms, 3),
                tokens_in=estimate_tokens(json.dumps(request.arguments)),
                tokens_out=0,
                cost_usd=0.0,
                tool_name=tool.name,
                dlq_id=dlq_record.id,
                retry_count=dlq_record.retry_count,
                rate_limit_remaining=rate_remaining,
            )
            self._audit(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                arguments=request.arguments,
                status="queued_dlq",
                denial_reason=str(exc),
                latency_ms=latency_ms,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.tool.queued_dlq")
            return MCPToolCallResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                actor_role=actor_role,
                tool_name=tool.name,
                status="queued_dlq",
                error=str(exc),
                dlq_id=dlq_record.id,
                telemetry=telemetry,
            )

        latency_ms = (time.perf_counter() - started) * 1000.0
        if tool.name == "rag.answer_grounded":
            tokens_in = int(result.get("rag_tokens_in", 0))
            tokens_out = int(result.get("rag_tokens_out", 0))
            cached_tokens_in = int(result.get("rag_cached_tokens_in", 0))
            cache_hit = bool(result.get("rag_cache_hit", False))
            cost_usd = float(result.get("rag_cost_usd", 0.0))
            _, uncached_cost_usd = compute_token_cost(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=0,
                settings=self.settings,
            )
        else:
            tokens_in = estimate_tokens(json.dumps(request.arguments, default=str)) + 64
            tokens_out = estimate_tokens(json.dumps(result, default=str))
            cached_tokens_in = 0
            cache_hit = False
            cost_usd, uncached_cost_usd = compute_token_cost(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=0,
                settings=self.settings,
            )
            telemetry_entry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint="/v1/mcp/tools/call",
                status="ok",
                latency_ms=round(latency_ms, 3),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=cached_tokens_in,
                cost_usd=cost_usd,
                uncached_cost_usd=uncached_cost_usd,
                cache_hit=cache_hit,
                model_name=self.settings.llm_model,
                tool_name=tool.name,
                rate_limit_remaining=rate_remaining,
            )
            self.store.record_telemetry(telemetry_entry)

        telemetry = TelemetryRecord(
            request_id=req_id,
            tenant_id=tenant_id,
            endpoint="/v1/mcp/tools/call",
            status="ok",
            latency_ms=round(latency_ms, 3),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached_tokens_in=cached_tokens_in,
            cost_usd=cost_usd,
            uncached_cost_usd=uncached_cost_usd,
            cache_hit=cache_hit,
            model_name=self.settings.llm_model,
            tool_name=tool.name,
            rate_limit_remaining=rate_remaining,
        )
        self._audit(
            request_id=req_id,
            tenant_id=tenant_id,
            actor_role=actor_role,
            tool_name=tool.name,
            arguments=request.arguments,
            status="ok",
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
        )
        emit_telemetry_log(self.logger, telemetry, event="mcp.tool.ok")
        return MCPToolCallResponse(
            request_id=req_id,
            tenant_id=tenant_id,
            actor_role=actor_role,
            tool_name=tool.name,
            status="ok",
            result=result,
            telemetry=telemetry,
        )

    def replay_dead_letter(
        self,
        *,
        tenant_id: str,
        dlq_id: str,
        force: bool = False,
        clear_simulated_failure: bool = True,
    ) -> dict[str, Any]:
        """Retry a tenant's dead-letter queue record with exponential backoff tracking."""
        started = time.perf_counter()
        record: DeadLetterRecord | None = self.store.get_dead_letter(tenant_id, dlq_id)
        if record is None:
            return {"dlq_id": dlq_id, "status": "not_found", "recovered": False}

        if record.status in ("recovered", "exhausted"):
            return {
                "dlq_id": record.id,
                "status": record.status,
                "retry_count": record.retry_count,
                "recovered": record.status == "recovered",
            }

        now = utc_now()
        if not force and now < record.next_retry_at:
            return {
                "dlq_id": record.id,
                "status": "backoff_wait",
                "next_retry_at": record.next_retry_at.isoformat(),
                "recovered": False,
            }

        tool = self._tools.get(record.tool_name)
        if tool is None:
            record.status = "exhausted"
            record.error_message = f"Tool '{record.tool_name}' no longer registered."
            self.store.update_dead_letter(record)
            return {"dlq_id": record.id, "status": "exhausted", "recovered": False}

        payload = dict(record.payload)
        if clear_simulated_failure and "simulate_transient_failure" in payload:
            payload["simulate_transient_failure"] = False

        record.retry_count += 1
        record.status = "retrying"
        self.store.update_dead_letter(record)

        try:
            validated = tool.args_model.model_validate(payload)
            output = tool.handler(tenant_id, validated, f"replay-{record.request_id}")
            record.status = "recovered"
            record.error_message = ""
            self.store.update_dead_letter(record)
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=f"replay-{record.request_id}",
                tenant_id=tenant_id,
                endpoint="/v1/mcp/dlq/replay",
                status="recovered",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                tool_name=record.tool_name,
                dlq_id=record.id,
                retry_count=record.retry_count,
            )
            emit_telemetry_log(self.logger, telemetry, event="mcp.dlq.recovered")
            return {
                "dlq_id": record.id,
                "status": "recovered",
                "retry_count": record.retry_count,
                "recovered": True,
                "result": output,
            }
        except (TransientToolError, ValidationError, RuntimeError, ValueError) as exc:
            record.error_message = str(exc)
            if record.retry_count >= record.max_retries:
                record.status = "exhausted"
            else:
                record.status = "pending"
                backoff = self.settings.dlq_base_backoff_seconds * (2 ** record.retry_count)
                record.next_retry_at = utc_now() + timedelta(seconds=backoff)
            self.store.update_dead_letter(record)
            return {
                "dlq_id": record.id,
                "status": record.status,
                "retry_count": record.retry_count,
                "recovered": False,
                "error": str(exc),
            }
