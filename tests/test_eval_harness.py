"""Regression test verifying the 30-case evaluation harness passes all production gates."""

from __future__ import annotations

from evals.run_eval import run_evaluation


def test_30_case_evaluation_harness_passes_all_gates() -> None:
    report = run_evaluation(output_path=None)
    assert report["total_cases"] == 30
    assert report["cases_passed"] == 30
    assert report["recall_at_5_pct"] == 100.0
    assert report["citation_fidelity_pct"] == 100.0
    assert report["ungrounded_refusal_pct"] == 100.0
    assert report["hallucination_rate_pct"] == 0.0
    assert report["cross_tenant_rbac_leaks"] == 0
    assert report["cost_per_1k_queries_cached_usd"] < report["cost_per_1k_queries_uncached_usd"]
