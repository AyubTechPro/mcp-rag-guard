"""Tests for PostgreSQL RLS schema migration and tenant isolation boundaries."""

from __future__ import annotations

from pathlib import Path

from app.main import build_runtime
from app.models import MCPToolCallRequest

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "001_schema_rls.sql"


def test_sql_schema_defines_required_tables_indexes_and_rls() -> None:
    sql = SCHEMA_PATH.read_text(encoding="utf-8")

    for required_fragment in [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "CREATE TABLE IF NOT EXISTS tenants",
        "CREATE TABLE IF NOT EXISTS documents",
        "embedding vector(1536) NOT NULL",
        "content_tsv tsvector GENERATED ALWAYS AS",
        "USING GIN (content_tsv)",
        "USING hnsw (embedding vector_cosine_ops)",
        "CREATE TABLE IF NOT EXISTS tool_audit_logs",
        "CREATE TABLE IF NOT EXISTS dead_letter_queue",
        "CREATE TABLE IF NOT EXISTS token_usage_ledger",
        "current_setting('app.current_tenant_id', true)",
    ]:
        assert required_fragment in sql, f"Missing schema fragment: {required_fragment}"

    for table in [
        "tenants",
        "documents",
        "tool_audit_logs",
        "dead_letter_queue",
        "token_usage_ledger",
    ]:
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;" in sql
        assert f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;" in sql
        assert f"CREATE POLICY {table}_isolation_policy ON {table}" in sql


def test_runtime_store_enforces_cross_tenant_isolation_across_all_records() -> None:
    rt = build_runtime(seed=True)

    # acme-fin search must never return MED-* or OPS-* documents
    acme_chunks = rt.rag_engine.retrieve(
        tenant_id="acme-fin",
        query="HIPAA Safe Harbor vaccine temperature Kubernetes PgBouncer",
        top_k=10,
    )
    assert all(chunk.doc_id.startswith("FIN-") for chunk in acme_chunks)

    # medcore-rx search must never return FIN-* or OPS-* documents
    med_chunks = rt.rag_engine.retrieve(
        tenant_id="medcore-rx",
        query="wire transfer CFO OFAC PCI-DSS AES-256",
        top_k=10,
    )
    assert all(chunk.doc_id.startswith("MED-") for chunk in med_chunks)

    # Enqueue a DLQ record in acme-fin; medcore-rx and helios-ops must not see it
    resp = rt.mcp_server.call_tool(
        tenant_id="acme-fin",
        actor_role="write_scoped",
        request=MCPToolCallRequest(
            tool_name="tickets.create_escalation",
            arguments={
                "severity": "SEV-1",
                "summary": "Transient payment webhook timeout",
                "cited_doc_id": "FIN-INC-03",
                "simulate_transient_failure": True,
            },
        ),
    )
    assert resp.status == "queued_dlq"
    assert resp.dlq_id is not None

    assert rt.store.get_dead_letter("acme-fin", resp.dlq_id) is not None
    assert rt.store.get_dead_letter("medcore-rx", resp.dlq_id) is None
    assert rt.store.get_dead_letter("helios-ops", resp.dlq_id) is None
    assert rt.store.list_audit_logs("medcore-rx") == []
