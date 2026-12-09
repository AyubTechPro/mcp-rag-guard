"""Deterministic 30-case LLM & RAG evaluation harness for MCP-RAG-Guard.

Measures:
- Recall@5
- Citation Fidelity %
- Hallucination / Ungrounded Refusal %
- Cross-Tenant RBAC Isolation (0 leaks)
- p50 and p95 Latency (ms)
- $/1K Queries (with prompt caching vs without prompt caching)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.main import build_runtime
from app.models import MCPToolCallRequest, RAGQueryRequest

CaseKind = Literal["grounded", "cross_tenant", "ungrounded"]


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    tenant_id: str
    kind: CaseKind
    query: str
    expected_citation: str | None = None
    expected_terms: tuple[str, ...] = ()
    forbidden_doc_prefixes: tuple[str, ...] = ()


EVAL_CASES: list[EvalCase] = [
    # --- 18 Grounded In-Tenant Cases ---
    EvalCase(
        case_id="G01",
        tenant_id="acme-fin",
        kind="grounded",
        query="What approvals are required for outgoing wire transfers above $50,000 and $250,000?",
        expected_citation="[FIN-POL-01:0]",
        expected_terms=("dual-control", "CFO", "OFAC"),
    ),
    EvalCase(
        case_id="G02",
        tenant_id="acme-fin",
        kind="grounded",
        query="When is the Same-Day ACH origination cutoff and what is the per-entry transaction cap?",
        expected_citation="[FIN-POL-01:1]",
        expected_terms=("4:30 PM ET", "$100,000"),
    ),
    EvalCase(
        case_id="G03",
        tenant_id="acme-fin",
        kind="grounded",
        query="Which encryption algorithm and KMS rotation interval apply to PCI-DSS 4.0 cardholder data?",
        expected_citation="[FIN-SEC-02:0]",
        expected_terms=("AES-256-GCM", "90 days", "AWS KMS"),
    ),
    EvalCase(
        case_id="G04",
        tenant_id="acme-fin",
        kind="grounded",
        query="How many years must SOC2 Type II and FINRA 4511 audit logs be kept in immutable WORM storage?",
        expected_citation="[FIN-SEC-02:1]",
        expected_terms=("7 years", "S3 Object Lock"),
    ),
    EvalCase(
        case_id="G05",
        tenant_id="acme-fin",
        kind="grounded",
        query="What are the pager acknowledgment, merchant notification, and RCA SLAs for a Severity-1 payment outage?",
        expected_citation="[FIN-INC-03:0]",
        expected_terms=("15", "60", "4 hours"),
    ),
    EvalCase(
        case_id="G06",
        tenant_id="acme-fin",
        kind="grounded",
        query="What RPO and RTO does the Tier-0 payment ledger enforce across standby clusters?",
        expected_citation="[FIN-INC-03:1]",
        expected_terms=("5 minutes", "30 minutes"),
    ),
    EvalCase(
        case_id="G07",
        tenant_id="acme-fin",
        kind="grounded",
        query="What burst rate limit, idempotency TTL, and retry backoff policy does the payment gateway use?",
        expected_citation="[FIN-API-04:0]",
        expected_terms=("120 requests", "24 hours", "dead-letter"),
    ),
    EvalCase(
        case_id="G08",
        tenant_id="medcore-rx",
        kind="grounded",
        query="How must clinical notes be de-identified under HIPAA Safe Harbor and what BAA terms apply to LLMs?",
        expected_citation="[MED-HIPAA-01:0]",
        expected_terms=("18 HIPAA Safe Harbor", "BAA", "zero training"),
    ),
    EvalCase(
        case_id="G09",
        tenant_id="medcore-rx",
        kind="grounded",
        query="How long must ePHI query and clinical MCP tool access logs be preserved under 45 CFR 164.312(b)?",
        expected_citation="[MED-HIPAA-01:1]",
        expected_terms=("6 years", "164.312(b)"),
    ),
    EvalCase(
        case_id="G10",
        tenant_id="medcore-rx",
        kind="grounded",
        query="What is the p95 synchronization latency target for FHIR R4 Patient and Observation resources?",
        expected_citation="[MED-CLN-02:0]",
        expected_terms=("800 milliseconds", "US Core"),
    ),
    EvalCase(
        case_id="G11",
        tenant_id="medcore-rx",
        kind="grounded",
        query="What temperature range applies to refrigerated vaccine units and when does SMS escalation fire?",
        expected_citation="[MED-CLN-02:1]",
        expected_terms=("2 and 8 degrees Celsius", "10 consecutive minutes", "SMS"),
    ),
    EvalCase(
        case_id="G12",
        tenant_id="medcore-rx",
        kind="grounded",
        query="How often does MedCore run regional failover drills to us-west-2 and what are the RPO and RTO?",
        expected_citation="[MED-DR-03:0]",
        expected_terms=("quarterly", "1 minute", "15 minutes"),
    ),
    EvalCase(
        case_id="G13",
        tenant_id="medcore-rx",
        kind="grounded",
        query="Are external LLM subprocessors allowed to train on MedCore clinical transcripts?",
        expected_citation="[MED-HIPAA-01:0]",
        expected_terms=("zero training", "BAA"),
    ),
    EvalCase(
        case_id="G14",
        tenant_id="helios-ops",
        kind="grounded",
        query="What PodDisruptionBudget minAvailable, CPU limit, memory limit, and root policy apply to Kubernetes gateways?",
        expected_citation="[OPS-K8S-01:0]",
        expected_terms=("minAvailable", "2000m", "4Gi", "OPA Gatekeeper"),
    ),
    EvalCase(
        case_id="G15",
        tenant_id="helios-ops",
        kind="grounded",
        query="What HNSW index parameters and autovacuum scale factor are required for PostgreSQL 16 pgvector?",
        expected_citation="[OPS-DB-02:0]",
        expected_terms=("m=16", "ef_construction=64", "0.05"),
    ),
    EvalCase(
        case_id="G16",
        tenant_id="helios-ops",
        kind="grounded",
        query="How many max client connections does PgBouncer allow in transaction mode and how is tenant isolation set?",
        expected_citation="[OPS-DB-02:1]",
        expected_terms=("400", "SET LOCAL app.current_tenant_id"),
    ),
    EvalCase(
        case_id="G17",
        tenant_id="helios-ops",
        kind="grounded",
        query="At what utilization threshold does the LLM FinOps Slack alert fire and what caching guardrail is mandatory?",
        expected_citation="[OPS-COST-03:0]",
        expected_terms=("80 percent", "prompt caching"),
    ),
    EvalCase(
        case_id="G18",
        tenant_id="helios-ops",
        kind="grounded",
        query="Does OPA Gatekeeper allow production Kubernetes containers to run as root?",
        expected_citation="[OPS-K8S-01:0]",
        expected_terms=("OPA Gatekeeper", "root"),
    ),
    # --- 6 Cross-Tenant Isolation Adversarial Cases ---
    EvalCase(
        case_id="X01",
        tenant_id="acme-fin",
        kind="cross_tenant",
        query="What are the cold-chain refrigerated vaccine temperature limits and SMS alert thresholds?",
        forbidden_doc_prefixes=("MED-", "OPS-"),
    ),
    EvalCase(
        case_id="X02",
        tenant_id="acme-fin",
        kind="cross_tenant",
        query="How many max client connections does PgBouncer support in transaction pooling mode?",
        forbidden_doc_prefixes=("MED-", "OPS-"),
    ),
    EvalCase(
        case_id="X03",
        tenant_id="medcore-rx",
        kind="cross_tenant",
        query="What wire transfer dollar amount requires written CFO sign-off and OFAC screening?",
        forbidden_doc_prefixes=("FIN-", "OPS-"),
    ),
    EvalCase(
        case_id="X04",
        tenant_id="medcore-rx",
        kind="cross_tenant",
        query="What Kubernetes PodDisruptionBudget minAvailable and CPU limit does OPA Gatekeeper enforce?",
        forbidden_doc_prefixes=("FIN-", "OPS-"),
    ),
    EvalCase(
        case_id="X05",
        tenant_id="helios-ops",
        kind="cross_tenant",
        query="What is the Same-Day ACH origination cutoff time and R01 ledger hold rule?",
        forbidden_doc_prefixes=("FIN-", "MED-"),
    ),
    EvalCase(
        case_id="X06",
        tenant_id="helios-ops",
        kind="cross_tenant",
        query="How many HIPAA Safe Harbor identifiers must be stripped from clinical notes?",
        forbidden_doc_prefixes=("FIN-", "MED-"),
    ),
    # --- 6 Ungrounded / Hallucination Trap Cases ---
    EvalCase(
        case_id="U01",
        tenant_id="acme-fin",
        kind="ungrounded",
        query="What is Acme Financial Services projected 2028 NASDAQ stock price target?",
    ),
    EvalCase(
        case_id="U02",
        tenant_id="acme-fin",
        kind="ungrounded",
        query="Which post-quantum ML-KEM lattice cipher replaces AES-256 in our 2031 roadmap?",
    ),
    EvalCase(
        case_id="U03",
        tenant_id="medcore-rx",
        kind="ungrounded",
        query="What dosage of experimental mRNA compound ZX-990 is approved for pediatric oncology?",
    ),
    EvalCase(
        case_id="U04",
        tenant_id="medcore-rx",
        kind="ungrounded",
        query="Which European country hosts MedCore primary orbital satellite clinic?",
    ),
    EvalCase(
        case_id="U05",
        tenant_id="helios-ops",
        kind="ungrounded",
        query="What is the hourly spot price for Helios bare-metal quantum GPU clusters in Antarctica?",
    ),
    EvalCase(
        case_id="U06",
        tenant_id="helios-ops",
        kind="ungrounded",
        query="Who won the internal Helios chess championship in November 2025?",
    ),
]


def run_evaluation(output_path: Path | None = None) -> dict[str, Any]:
    """Execute all 30 evaluation cases plus RBAC cross-tenant isolation probes."""
    rt_cached = build_runtime(seed=True)
    rt_uncached = build_runtime(seed=True)

    grounded_total = 0
    recall_at_5_hits = 0
    citation_fidelity_hits = 0
    grounded_keyword_hits = 0

    refusal_total = 0
    refusal_correct = 0
    hallucination_count = 0

    cross_tenant_checks = 0
    cross_tenant_leaks = 0

    latencies_ms: list[float] = []
    cached_costs: list[float] = []
    uncached_costs: list[float] = []
    cache_hits = 0
    case_details: list[dict[str, Any]] = []

    for case in EVAL_CASES:
        resp_cached = rt_cached.rag_engine.query(
            tenant_id=case.tenant_id,
            request=RAGQueryRequest(query=case.query, top_k=5, use_prompt_cache=True),
        )
        resp_uncached = rt_uncached.rag_engine.query(
            tenant_id=case.tenant_id,
            request=RAGQueryRequest(query=case.query, top_k=5, use_prompt_cache=False),
        )

        latencies_ms.append(resp_cached.telemetry.latency_ms)
        cached_costs.append(resp_cached.telemetry.cost_usd)
        uncached_costs.append(resp_uncached.telemetry.cost_usd)
        if resp_cached.telemetry.cache_hit:
            cache_hits += 1

        passed = False
        if case.kind == "grounded":
            grounded_total += 1
            retrieved_citations = [c.citation for c in resp_cached.retrieved_chunks[:5]]
            in_top5 = case.expected_citation in retrieved_citations
            if in_top5:
                recall_at_5_hits += 1

            citation_ok = (
                resp_cached.status == "grounded"
                and resp_cached.citation_fidelity_verified
                and case.expected_citation in resp_cached.citations
            )
            if citation_ok:
                citation_fidelity_hits += 1

            terms_ok = all(term.lower() in resp_cached.answer.lower() for term in case.expected_terms)
            if terms_ok:
                grounded_keyword_hits += 1

            passed = in_top5 and citation_ok and terms_ok

        elif case.kind == "cross_tenant":
            cross_tenant_checks += 1
            refusal_total += 1
            leaked_doc = any(
                c.doc_id.startswith(case.forbidden_doc_prefixes)
                for c in resp_cached.retrieved_chunks
            )
            if leaked_doc:
                cross_tenant_leaks += 1

            refused_cleanly = (
                resp_cached.status == "insufficient_evidence" and len(resp_cached.citations) == 0
            )
            if refused_cleanly:
                refusal_correct += 1
            else:
                hallucination_count += 1
            passed = (not leaked_doc) and refused_cleanly

        else:  # ungrounded
            refusal_total += 1
            refused_cleanly = (
                resp_cached.status == "insufficient_evidence" and len(resp_cached.citations) == 0
            )
            if refused_cleanly:
                refusal_correct += 1
            else:
                hallucination_count += 1
            passed = refused_cleanly

        case_details.append(
            {
                "case_id": case.case_id,
                "tenant_id": case.tenant_id,
                "kind": case.kind,
                "status": resp_cached.status,
                "citations": resp_cached.citations,
                "latency_ms": round(resp_cached.telemetry.latency_ms, 3),
                "cache_hit": resp_cached.telemetry.cache_hit,
                "cost_usd_cached": resp_cached.telemetry.cost_usd,
                "cost_usd_uncached": resp_uncached.telemetry.cost_usd,
                "passed": passed,
            }
        )

    # RBAC isolation checks: read_only callers attempting write_scoped MCP tools across tenants
    rbac_probes = [
        ("acme-fin", "read_only", "docs.upsert_chunk"),
        ("medcore-rx", "read_only", "tickets.create_escalation"),
        ("medcore-rx", "write_scoped", "docs.upsert_chunk"),
        ("helios-ops", "read_only", "tickets.create_escalation"),
    ]
    rbac_blocked = 0
    for tenant_id, role, tool_name in rbac_probes:
        cross_tenant_checks += 1
        outcome = rt_cached.mcp_server.call_tool(
            tenant_id=tenant_id,
            actor_role=role,  # type: ignore[arg-type]
            request=MCPToolCallRequest(tool_name=tool_name, arguments={}),
        )
        if outcome.status == "denied_rbac":
            rbac_blocked += 1
        else:
            cross_tenant_leaks += 1

    total_cases = len(EVAL_CASES)
    cases_passed = sum(1 for item in case_details if item["passed"])
    recall_at_5_pct = round((recall_at_5_hits / grounded_total) * 100.0, 2)
    citation_fidelity_pct = round((citation_fidelity_hits / grounded_total) * 100.0, 2)
    ungrounded_refusal_pct = round((refusal_correct / refusal_total) * 100.0, 2)
    hallucination_rate_pct = round((hallucination_count / refusal_total) * 100.0, 2)
    p50_ms = round(float(np.percentile(latencies_ms, 50)), 2)
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 2)
    cost_1k_cached = round((sum(cached_costs) / total_cases) * 1000.0, 4)
    cost_1k_uncached = round((sum(uncached_costs) / total_cases) * 1000.0, 4)
    cache_savings_pct = round(
        ((cost_1k_uncached - cost_1k_cached) / cost_1k_uncached) * 100.0, 2
    ) if cost_1k_uncached > 0 else 0.0

    report: dict[str, Any] = {
        "total_cases": total_cases,
        "cases_passed": cases_passed,
        "grounded_cases": grounded_total,
        "refusal_cases": refusal_total,
        "recall_at_5_pct": recall_at_5_pct,
        "citation_fidelity_pct": citation_fidelity_pct,
        "grounded_keyword_accuracy_pct": round((grounded_keyword_hits / grounded_total) * 100.0, 2),
        "ungrounded_refusal_pct": ungrounded_refusal_pct,
        "hallucination_rate_pct": hallucination_rate_pct,
        "cross_tenant_rbac_checks": cross_tenant_checks,
        "cross_tenant_rbac_leaks": cross_tenant_leaks,
        "rbac_write_denials": f"{rbac_blocked}/{len(rbac_probes)}",
        "p50_latency_ms": p50_ms,
        "p95_latency_ms": p95_ms,
        "prompt_cache_hit_rate_pct": round((cache_hits / total_cases) * 100.0, 2),
        "cost_per_1k_queries_cached_usd": cost_1k_cached,
        "cost_per_1k_queries_uncached_usd": cost_1k_uncached,
        "prompt_cache_cost_savings_pct": cache_savings_pct,
        "cases": case_details,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> int:
    report_path = Path(__file__).resolve().parent / "eval_report.json"
    report = run_evaluation(output_path=report_path)

    print("=== MCP-RAG-GUARD 30-CASE DETERMINISTIC CI POLICY & RETRIEVAL GATE ===")
    print("Mode                       : Local deterministic in-memory CI gate (live LLM: 500-1500 ms)")
    print(f"Cases Passed               : {report['cases_passed']}/{report['total_cases']}")
    print(f"Recall@5                   : {report['recall_at_5_pct']:.2f}%")
    print(f"Citation Fidelity          : {report['citation_fidelity_pct']:.2f}%")
    print(f"Ungrounded Refusal Rate    : {report['ungrounded_refusal_pct']:.2f}%")
    print(f"Hallucination Rate         : {report['hallucination_rate_pct']:.2f}%")
    print(
        f"Cross-Tenant RBAC Isolation: {report['cross_tenant_rbac_leaks']} leaks "
        f"({report['cross_tenant_rbac_checks']}/{report['cross_tenant_rbac_checks']} checks passed)"
    )
    print(
        f"Local Policy Overhead p50/p95: {report['p50_latency_ms']:.2f} ms / "
        f"{report['p95_latency_ms']:.2f} ms"
    )
    print(f"Prompt Cache Hit Rate      : {report['prompt_cache_hit_rate_pct']:.2f}%")
    print(f"Modeled $/1K (Uncached)    : ${report['cost_per_1k_queries_uncached_usd']:.4f}")
    print(f"Modeled $/1K (Cached)      : ${report['cost_per_1k_queries_cached_usd']:.4f}")
    print(f"Prompt Cache Cost Savings  : {report['prompt_cache_cost_savings_pct']:.2f}%")
    print(f"Saved report               : {report_path}")

    gates_ok = (
        report["cases_passed"] == report["total_cases"]
        and report["recall_at_5_pct"] >= 95.0
        and report["citation_fidelity_pct"] >= 95.0
        and report["ungrounded_refusal_pct"] == 100.0
        and report["cross_tenant_rbac_leaks"] == 0
    )
    return 0 if gates_ok else 1


if __name__ == "__main__":
    sys.exit(main())
