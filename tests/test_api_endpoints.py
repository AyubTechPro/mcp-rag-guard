"""End-to-end FastAPI endpoint tests for RAG, MCP, telemetry, and security headers."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_playground_and_swagger_docs_load_cleanly() -> None:
    client = TestClient(create_app(seed=True))

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    assert "MCP-RAG-Guard Playground" in root.text
    assert "/v1/rag/query" in root.text
    assert "acme-fin" in root.text
    assert "medcore-rx" in root.text

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "text/html" in docs.headers["content-type"]
    assert "Swagger UI" in docs.text or "swagger-ui" in docs.text

    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    assert "/v1/rag/query" in paths
    assert "/v1/mcp/tools/call" in paths
    assert "/v1/telemetry" in paths


def test_health_and_tool_discovery_endpoints() -> None:
    client = TestClient(create_app(seed=True))

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["rls_enforced"] is True
    assert body["tenants_loaded"] == 3
    assert "X-Request-ID" in health.headers

    ro_tools = client.get("/v1/mcp/tools", headers={"X-Actor-Role": "read_only"})
    assert ro_tools.status_code == 200
    ro_names = {t["name"] for t in ro_tools.json()}
    assert "rag.answer_grounded" in ro_names
    assert "docs.upsert_chunk" not in ro_names

    rw_tools = client.get("/v1/mcp/tools", headers={"X-Actor-Role": "write_scoped"})
    assert rw_tools.status_code == 200
    rw_names = {t["name"] for t in rw_tools.json()}
    assert "docs.upsert_chunk" in rw_names
    assert "tickets.create_escalation" in rw_names


def test_rag_query_and_tenant_mismatch_rejection() -> None:
    client = TestClient(create_app(seed=True))

    # Header vs body tenant spoofing attempt must fail with HTTP 403
    spoof = client.post(
        "/v1/rag/query",
        headers={"X-Tenant-ID": "acme-fin"},
        json={"tenant_id": "medcore-rx", "query": "What is the HIPAA audit retention window?"},
    )
    assert spoof.status_code == 403

    # Legitimate tenant query returns grounded answer with verified inline citations
    ok = client.post(
        "/v1/rag/query",
        headers={"X-Tenant-ID": "acme-fin"},
        json={"query": "What is the Same-Day ACH cutoff time and per-transaction cap?"},
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["status"] == "grounded"
    assert "[FIN-POL-01:1]" in data["citations"]
    assert "4:30 PM ET" in data["answer"]
    assert "$100,000" in data["answer"]


def test_mcp_call_dlq_replay_and_telemetry_summary() -> None:
    client = TestClient(create_app(seed=True))

    # 1. Trigger RBAC 403
    denied = client.post(
        "/v1/mcp/tools/call",
        headers={"X-Tenant-ID": "acme-fin", "X-Actor-Role": "read_only"},
        json={
            "tool_name": "tickets.create_escalation",
            "arguments": {
                "severity": "SEV-1",
                "summary": "Unauthorized escalation",
                "cited_doc_id": "FIN-INC-03",
            },
        },
    )
    assert denied.status_code == 403
    assert denied.json()["status"] == "denied_rbac"

    # 2. Trigger DLQ capture (HTTP 202) and replay
    queued = client.post(
        "/v1/mcp/tools/call",
        headers={"X-Tenant-ID": "acme-fin", "X-Actor-Role": "write_scoped"},
        json={
            "tool_name": "tickets.create_escalation",
            "arguments": {
                "severity": "SEV-1",
                "summary": "Upstream settlement service 503",
                "cited_doc_id": "FIN-API-04",
                "simulate_transient_failure": True,
            },
        },
    )
    assert queued.status_code == 202
    dlq_id = queued.json()["dlq_id"]
    assert dlq_id is not None

    replay = client.post(
        f"/v1/mcp/dlq/{dlq_id}/replay",
        headers={"X-Tenant-ID": "acme-fin"},
    )
    assert replay.status_code == 200
    assert replay.json()["recovered"] is True

    # 3. Run two RAG queries to warm and hit prompt cache
    for q in [
        "What is the Tier-0 payment ledger RPO and RTO?",
        "How long are SOC2 Type II audit logs retained?",
    ]:
        resp = client.post("/v1/rag/query", headers={"X-Tenant-ID": "acme-fin"}, json={"query": q})
        assert resp.status_code == 200

    # 4. Inspect telemetry endpoint
    telem = client.get("/v1/telemetry", headers={"X-Tenant-ID": "acme-fin"})
    assert telem.status_code == 200
    summary = telem.json()
    assert summary["tenant_id"] == "acme-fin"
    assert summary["total_requests"] >= 2
    assert summary["cache_hits"] >= 1
    assert summary["dlq_recovered"] == 1
    assert summary["cost_per_1k_queries_cached_usd"] < summary["cost_per_1k_queries_uncached_usd"]
