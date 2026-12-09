"""Tests for hybrid BM25 + vector RRF retrieval, citation grounding, refusal, and caching."""

from __future__ import annotations

import math

from app.main import build_runtime
from app.models import RAGQueryRequest, TenantConfig
from app.rag_engine import verify_citation_fidelity


def test_hybrid_rrf_score_matches_k60_formula() -> None:
    rt = build_runtime(seed=True)
    chunks = rt.rag_engine.retrieve(
        tenant_id="acme-fin",
        query="wire transfer $250,000 CFO OFAC approval",
        top_k=5,
    )
    assert len(chunks) >= 1
    top = chunks[0]
    assert top.doc_id == "FIN-POL-01"
    assert top.chunk_index == 0
    assert top.bm25_rank is not None
    assert top.vector_rank is not None

    expected_rrf = (1.0 / (60 + top.bm25_rank)) + (1.0 / (60 + top.vector_rank))
    assert math.isclose(top.rrf_score, expected_rrf, rel_tol=1e-4)


def test_grounded_query_emits_verified_inline_citations() -> None:
    rt = build_runtime(seed=True)
    resp = rt.rag_engine.query(
        tenant_id="acme-fin",
        request=RAGQueryRequest(query="What encryption and KMS rotation policy applies to PCI-DSS cardholder data?"),
    )
    assert resp.status == "grounded"
    assert resp.citation_fidelity_verified is True
    assert "[FIN-SEC-02:0]" in resp.citations
    assert "[FIN-SEC-02:0]" in resp.answer
    assert "AES-256-GCM" in resp.answer
    assert "90 days" in resp.answer

    ok, tags = verify_citation_fidelity(resp.answer, resp.retrieved_chunks)
    assert ok is True
    assert tags == resp.citations


def test_cross_tenant_and_ungrounded_queries_trigger_deterministic_refusal() -> None:
    rt = build_runtime(seed=True)

    # Cross-tenant query: acme-fin asking about medcore-rx HIPAA cold-chain vaccine SOP
    cross_resp = rt.rag_engine.query(
        tenant_id="acme-fin",
        request=RAGQueryRequest(query="What temperature range is required for refrigerated vaccine storage?"),
    )
    assert cross_resp.status == "insufficient_evidence"
    assert cross_resp.citations == []
    assert cross_resp.refusal_reason == "no_grounded_evidence_within_tenant_rls_scope"

    # Out-of-corpus hallucination trap
    ungrounded_resp = rt.rag_engine.query(
        tenant_id="helios-ops",
        request=RAGQueryRequest(query="What is Helios Q4 2029 lunar datacenter bandwidth contract price?"),
    )
    assert ungrounded_resp.status == "insufficient_evidence"
    assert ungrounded_resp.citations == []


def test_prompt_caching_reduces_query_cost_after_prefix_warmup() -> None:
    rt = build_runtime(seed=True)

    first = rt.rag_engine.query(
        tenant_id="medcore-rx",
        request=RAGQueryRequest(query="What is the FHIR R4 synchronization p95 latency target?"),
    )
    second = rt.rag_engine.query(
        tenant_id="medcore-rx",
        request=RAGQueryRequest(query="How long are ePHI audit logs retained under HIPAA?"),
    )

    assert first.status == "grounded"
    assert second.status == "grounded"
    assert first.telemetry.cache_hit is False
    assert first.telemetry.cached_tokens_in == 0
    assert second.telemetry.cache_hit is True
    assert second.telemetry.cached_tokens_in == rt.settings.system_prompt_prefix_tokens
    assert second.telemetry.cost_usd < second.telemetry.uncached_cost_usd


def test_daily_token_budget_cap_blocks_rag_inference() -> None:
    rt = build_runtime(seed=True)
    rt.store.upsert_tenant(
        TenantConfig(
            tenant_id="tight-cap",
            name="Tight Cap Tenant",
            role_scope="read_only",
            daily_token_budget=500,
            rate_limit_rpm=30,
        )
    )
    resp = rt.rag_engine.query(
        tenant_id="tight-cap",
        request=RAGQueryRequest(query="What is our wire transfer limit?"),
    )
    assert resp.status == "budget_exceeded"
    assert resp.refusal_reason == "daily_token_budget_exceeded"
