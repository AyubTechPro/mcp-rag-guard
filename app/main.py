"""FastAPI application exposing grounded RAG, permission-scoped MCP, and telemetry endpoints."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse

from app.config import Settings, get_settings
from app.mcp_server import PermissionScopedMCPServer
from app.models import (
    MCPToolCallRequest,
    MCPToolCallResponse,
    MCPToolDescriptor,
    RAGQueryRequest,
    RAGQueryResponse,
    RoleScope,
    TelemetrySummary,
)
from app.playground import PLAYGROUND_HTML
from app.rag_engine import HybridRAGEngine, build_embedder
from app.seed_data import get_seed_documents, get_seed_tenants
from app.storage import InMemoryTenantStore, PostgresTenantStore, TenantScopedStore
from app.telemetry import configure_json_logger


@dataclass
class AppRuntime:
    """Container holding live application services."""

    settings: Settings
    store: TenantScopedStore
    rag_engine: HybridRAGEngine
    mcp_server: PermissionScopedMCPServer


def build_runtime(settings: Settings | None = None, seed: bool = True) -> AppRuntime:
    """Initialize storage, embedder, hybrid RAG engine, and permission-scoped MCP server."""
    cfg = settings or get_settings()
    logger = configure_json_logger(level=cfg.log_level)

    if cfg.storage_backend == "postgres":
        store: TenantScopedStore = PostgresTenantStore(cfg.database_url)
    else:
        store = InMemoryTenantStore()

    embedder = build_embedder(cfg)
    rag_engine = HybridRAGEngine(
        store=store,
        embedder=embedder,
        settings=cfg,
        logger=logger,
    )
    mcp_server = PermissionScopedMCPServer(
        store=store,
        rag_engine=rag_engine,
        settings=cfg,
        logger=logger,
    )

    if seed:
        for tenant in get_seed_tenants():
            store.upsert_tenant(tenant)
        for doc in get_seed_documents():
            rag_engine.index_document(doc)

    return AppRuntime(
        settings=cfg,
        store=store,
        rag_engine=rag_engine,
        mcp_server=mcp_server,
    )


def _resolve_tenant_id(header_tenant: str | None, body_tenant: str | None) -> str:
    """Resolve and cross-check tenant identity to prevent header/body spoofing."""
    if header_tenant and body_tenant and header_tenant != body_tenant:
        raise HTTPException(
            status_code=403,
            detail="Tenant mismatch between X-Tenant-ID header and request payload.",
        )
    resolved = header_tenant or body_tenant
    if not resolved:
        raise HTTPException(
            status_code=400,
            detail="Missing tenant identity. Provide X-Tenant-ID header or tenant_id field.",
        )
    return resolved


def create_app(settings: Settings | None = None, seed: bool = True) -> FastAPI:
    """FastAPI app factory supporting clean dependency isolation in tests and production."""
    runtime = build_runtime(settings=settings, seed=seed)
    app = FastAPI(
        title="MCP-RAG-Guard",
        version="1.0.0",
        description=(
            "Production RAG and Permission-Scoped MCP Server with PostgreSQL/pgvector RLS, "
            "hybrid BM25 + vector RRF retrieval, citation grounding, and token cost telemetry."
        ),
    )
    app.state.runtime = runtime

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def playground() -> HTMLResponse:
        return HTMLResponse(content=PLAYGROUND_HTML)

    @app.get("/health")
    def health() -> dict[str, Any]:
        rt: AppRuntime = app.state.runtime
        return {
            "status": "ok",
            "service": rt.settings.app_name,
            "version": "1.0.0",
            "storage_backend": rt.settings.storage_backend,
            "rls_enforced": True,
            "embedding_provider": rt.settings.embedding_provider,
            "llm_provider": rt.settings.llm_provider,
            "rrf_k": rt.settings.rrf_k,
            "tenants_loaded": len(rt.store.list_tenant_ids()),
        }

    @app.post("/v1/rag/query", response_model=RAGQueryResponse)
    def rag_query(
        payload: RAGQueryRequest,
        request: Request,
        x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
    ) -> RAGQueryResponse:
        rt: AppRuntime = app.state.runtime
        tenant_id = _resolve_tenant_id(x_tenant_id, payload.tenant_id)
        return rt.rag_engine.query(
            tenant_id=tenant_id,
            request=payload,
            request_id=getattr(request.state, "request_id", None),
            endpoint="/v1/rag/query",
        )

    @app.get("/v1/mcp/tools", response_model=list[MCPToolDescriptor])
    def mcp_list_tools(
        x_actor_role: Annotated[RoleScope | None, Header(alias="X-Actor-Role")] = None,
    ) -> list[MCPToolDescriptor]:
        rt: AppRuntime = app.state.runtime
        return rt.mcp_server.list_tools(actor_role=x_actor_role)

    @app.post("/v1/mcp/tools/call", response_model=MCPToolCallResponse)
    def mcp_call_tool(
        payload: MCPToolCallRequest,
        request: Request,
        response: Response,
        x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
        x_actor_role: Annotated[RoleScope | None, Header(alias="X-Actor-Role")] = None,
    ) -> MCPToolCallResponse:
        rt: AppRuntime = app.state.runtime
        tenant_id = _resolve_tenant_id(x_tenant_id, payload.tenant_id)
        actor_role: RoleScope = x_actor_role or payload.actor_role or "read_only"

        outcome = rt.mcp_server.call_tool(
            tenant_id=tenant_id,
            actor_role=actor_role,
            request=payload,
            request_id=getattr(request.state, "request_id", None),
        )
        if outcome.status == "denied_rbac":
            response.status_code = 403
        elif outcome.status == "rate_limited":
            response.status_code = 429
            if outcome.retry_after_seconds is not None:
                response.headers["Retry-After"] = str(outcome.retry_after_seconds)
        elif outcome.status == "budget_exceeded":
            response.status_code = 402
        elif outcome.status == "validation_error":
            response.status_code = 422
        elif outcome.status == "not_found":
            response.status_code = 404
        elif outcome.status == "queued_dlq":
            response.status_code = 202
        return outcome

    @app.post("/v1/mcp/dlq/{dlq_id}/replay")
    def mcp_replay_dlq(
        dlq_id: str,
        x_tenant_id: Annotated[str, Header(alias="X-Tenant-ID")],
        force: Annotated[bool, Query()] = True,
    ) -> dict[str, Any]:
        rt: AppRuntime = app.state.runtime
        return rt.mcp_server.replay_dead_letter(
            tenant_id=x_tenant_id,
            dlq_id=dlq_id,
            force=force,
        )

    @app.get("/v1/telemetry", response_model=TelemetrySummary)
    def get_telemetry(
        x_tenant_id: Annotated[str | None, Header(alias="X-Tenant-ID")] = None,
        tenant_id: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> TelemetrySummary:
        rt: AppRuntime = app.state.runtime
        resolved_tenant = _resolve_tenant_id(x_tenant_id, tenant_id)
        tenant_cfg = rt.store.get_tenant(resolved_tenant)
        if tenant_cfg is None:
            raise HTTPException(status_code=404, detail=f"Tenant '{resolved_tenant}' not found.")

        logs = rt.store.list_telemetry(resolved_tenant, limit=limit)
        audits = rt.store.list_audit_logs(resolved_tenant, limit=25)
        dlq_items = rt.store.list_dead_letters(resolved_tenant)

        total_requests = len(logs)
        cache_hits = sum(1 for row in logs if row.cache_hit)
        total_tokens_in = sum(row.tokens_in for row in logs)
        total_tokens_out = sum(row.tokens_out for row in logs)
        total_cached_in = sum(row.cached_tokens_in for row in logs)
        total_cost = sum(row.cost_usd for row in logs)
        total_uncached_cost = sum(row.uncached_cost_usd for row in logs)

        latencies = [row.latency_ms for row in logs]
        p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0

        cost_1k_cached = (total_cost / total_requests * 1000.0) if total_requests else 0.0
        cost_1k_uncached = (total_uncached_cost / total_requests * 1000.0) if total_requests else 0.0
        used_today = rt.store.get_daily_tokens_used(resolved_tenant)

        return TelemetrySummary(
            tenant_id=resolved_tenant,
            total_requests=total_requests,
            cache_hits=cache_hits,
            cache_hit_rate=round(cache_hits / total_requests, 4) if total_requests else 0.0,
            total_tokens_in=total_tokens_in,
            total_tokens_out=total_tokens_out,
            total_cached_tokens_in=total_cached_in,
            daily_token_budget=tenant_cfg.daily_token_budget,
            tokens_remaining=max(0, tenant_cfg.daily_token_budget - used_today),
            total_cost_usd=round(total_cost, 6),
            cost_per_1k_queries_cached_usd=round(cost_1k_cached, 4),
            cost_per_1k_queries_uncached_usd=round(cost_1k_uncached, 4),
            p50_latency_ms=round(p50, 3),
            p95_latency_ms=round(p95, 3),
            dlq_pending=sum(1 for d in dlq_items if d.status == "pending"),
            dlq_recovered=sum(1 for d in dlq_items if d.status == "recovered"),
            dlq_exhausted=sum(1 for d in dlq_items if d.status == "exhausted"),
            recent_logs=logs[:20],
            recent_audit_logs=audits[:20],
        )

    return app


app = create_app()
