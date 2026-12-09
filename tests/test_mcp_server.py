"""Tests for MCP RBAC enforcement, Pydantic schema validation, rate limiting, token caps, and DLQ."""

from __future__ import annotations

from app.main import build_runtime
from app.models import MCPToolCallRequest, TenantConfig


def test_rbac_blocks_read_only_actor_and_read_only_tenant_from_write_tools() -> None:
    rt = build_runtime(seed=True)

    # 1. read_only actor on write_scoped tenant is denied write tool
    denied_actor = rt.mcp_server.call_tool(
        tenant_id="acme-fin",
        actor_role="read_only",
        request=MCPToolCallRequest(
            tool_name="docs.upsert_chunk",
            arguments={
                "doc_id": "FIN-NEW-99",
                "chunk_index": 0,
                "title": "Unauthorized Draft",
                "source_uri": "s3://acme/draft.md",
                "content": "Unauthorized write attempt from read-only agent.",
            },
        ),
    )
    assert denied_actor.status == "denied_rbac"
    assert "requires 'write_scoped'" in (denied_actor.error or "")

    # 2. write_scoped actor on read_only tenant (medcore-rx) is STILL denied (effective scope = min)
    denied_tenant = rt.mcp_server.call_tool(
        tenant_id="medcore-rx",
        actor_role="write_scoped",
        request=MCPToolCallRequest(
            tool_name="tickets.create_escalation",
            arguments={
                "severity": "SEV-2",
                "summary": "Attempt write on read-only clinical tenant",
                "cited_doc_id": "MED-HIPAA-01",
            },
        ),
    )
    assert denied_tenant.status == "denied_rbac"
    audits = rt.store.list_audit_logs("medcore-rx")
    assert len(audits) == 1
    assert audits[0].status == "denied_rbac"


def test_pydantic_schema_validation_rejects_extra_and_malformed_arguments() -> None:
    rt = build_runtime(seed=True)

    bad_resp = rt.mcp_server.call_tool(
        tenant_id="acme-fin",
        actor_role="write_scoped",
        request=MCPToolCallRequest(
            tool_name="tickets.create_escalation",
            arguments={
                "severity": "CRITICAL-99",
                "summary": "Bad severity pattern and unexpected field",
                "cited_doc_id": "FIN-INC-03",
                "injected_sql": "DROP TABLE documents;",
            },
        ),
    )
    assert bad_resp.status == "validation_error"
    assert bad_resp.error is not None


def test_per_tenant_rate_limiter_enforces_rpm_cap() -> None:
    rt = build_runtime(seed=True)
    rt.store.upsert_tenant(
        TenantConfig(
            tenant_id="rate-limited-co",
            name="Rate Limited Corp",
            role_scope="read_only",
            daily_token_budget=100_000,
            rate_limit_rpm=2,
        )
    )
    req = MCPToolCallRequest(tool_name="tenant.get_usage", arguments={})
    r1 = rt.mcp_server.call_tool(tenant_id="rate-limited-co", actor_role="read_only", request=req)
    r2 = rt.mcp_server.call_tool(tenant_id="rate-limited-co", actor_role="read_only", request=req)
    r3 = rt.mcp_server.call_tool(tenant_id="rate-limited-co", actor_role="read_only", request=req)

    assert r1.status == "ok"
    assert r2.status == "ok"
    assert r3.status == "rate_limited"
    assert r3.retry_after_seconds is not None and r3.retry_after_seconds >= 1


def test_dlq_captures_transient_failure_and_recovers_on_replay() -> None:
    rt = build_runtime(seed=True)

    failed = rt.mcp_server.call_tool(
        tenant_id="acme-fin",
        actor_role="write_scoped",
        request=MCPToolCallRequest(
            tool_name="tickets.create_escalation",
            arguments={
                "severity": "SEV-1",
                "summary": "ACH gateway 503 during settlement window",
                "cited_doc_id": "FIN-API-04",
                "simulate_transient_failure": True,
            },
        ),
    )
    assert failed.status == "queued_dlq"
    assert failed.dlq_id is not None

    replay = rt.mcp_server.replay_dead_letter(
        tenant_id="acme-fin",
        dlq_id=failed.dlq_id,
        force=True,
    )
    assert replay["status"] == "recovered"
    assert replay["recovered"] is True
    assert replay["retry_count"] == 1
    assert replay["result"]["ticket_id"].startswith("ESC-")


def test_write_scoped_upsert_makes_new_chunk_immediately_searchable() -> None:
    rt = build_runtime(seed=True)

    upserted = rt.mcp_server.call_tool(
        tenant_id="helios-ops",
        actor_role="write_scoped",
        request=MCPToolCallRequest(
            tool_name="docs.upsert_chunk",
            arguments={
                "doc_id": "OPS-NET-04",
                "chunk_index": 0,
                "title": "Zero-Trust Egress Firewall Policy",
                "source_uri": "s3://helios-platform/egress.md",
                "content": "All production worker nodes route outbound API traffic through NAT egress proxies with strict FQDN allowlists.",
            },
        ),
    )
    assert upserted.status == "ok"
    assert upserted.result is not None
    assert upserted.result["citation"] == "[OPS-NET-04:0]"

    answer_call = rt.mcp_server.call_tool(
        tenant_id="helios-ops",
        actor_role="read_only",
        request=MCPToolCallRequest(
            tool_name="rag.answer_grounded",
            arguments={"query": "How do production worker nodes route outbound API traffic?"},
        ),
    )
    assert answer_call.status == "ok"
    assert answer_call.result is not None
    assert "[OPS-NET-04:0]" in answer_call.result["citations"]
