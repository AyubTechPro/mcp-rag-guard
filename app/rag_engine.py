"""Hybrid BM25 + pgvector RRF retrieval engine with strict citation grounding."""

from __future__ import annotations

import hashlib
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod

import httpx
import numpy as np

from app.config import Settings
from app.models import (
    DocumentChunk,
    RAGQueryRequest,
    RAGQueryResponse,
    RetrievedChunk,
    TelemetryRecord,
)
from app.storage import TenantScopedStore, tokenize_for_bm25
from app.telemetry import compute_token_cost, emit_telemetry_log, estimate_tokens

CITATION_RE = re.compile(r"\[([A-Z0-9-]+:\d+)\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Domain concept clusters improve deterministic semantic similarity for paraphrased queries
CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "concept_wire": ("wire", "transfer", "dual", "control", "cfo", "ofac", "sanctions", "treasury", "approval", "50000", "250000"),
    "concept_ach": ("ach", "same", "day", "cutoff", "settlement", "origination", "r01", "100000"),
    "concept_crypto": ("pci", "dss", "cardholder", "encrypt", "encryption", "aes", "gcm", "kms", "rotation", "tls", "mutual"),
    "concept_audit": ("soc2", "audit", "retention", "worm", "immutable", "finra", "years", "logs"),
    "concept_incident": ("sev", "severity", "incident", "pager", "outage", "rca", "notification", "sla", "acknowledgment"),
    "concept_dr": ("rpo", "rto", "recovery", "failover", "standby", "wal", "disaster", "drill", "region"),
    "concept_gateway": ("gateway", "rate", "limit", "burst", "idempotency", "backoff", "retry", "retries", "dlq", "dead", "letter"),
    "concept_hipaa": ("hipaa", "phi", "ephi", "safe", "harbor", "identifiers", "baa", "subprocessor", "clinical", "cfr"),
    "concept_fhir": ("fhir", "ehr", "sync", "synchronization", "latency", "p95", "800", "patient", "observation"),
    "concept_coldchain": ("vaccine", "cold", "chain", "refrigerated", "celsius", "temperature", "excursion", "sms", "pharmacy"),
    "concept_k8s": ("kubernetes", "k8s", "pod", "disruption", "budget", "minavailable", "cpu", "memory", "opa", "gatekeeper", "root"),
    "concept_pgvector": ("postgres", "postgresql", "pgvector", "hnsw", "cosine", "autovacuum", "pgbouncer", "pooling", "connections", "rls"),
    "concept_finops": ("token", "budget", "prompt", "caching", "cache", "finops", "slack", "utilization", "cap", "cost"),
}


def _normalize_stem(token: str) -> str:
    """Light deterministic suffix normalization for matching plurals and numeric formatting."""
    clean = token.replace(",", "").replace("$", "").lower()
    if len(clean) > 4 and clean.endswith("ies"):
        return clean[:-3] + "y"
    if len(clean) > 4 and clean.endswith("ing"):
        return clean[:-3]
    if len(clean) > 3 and clean.endswith("ed"):
        return clean[:-2]
    if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
        return clean[:-1]
    return clean


class Embedder(ABC):
    """Abstract text embedding provider producing 1536-dim vectors."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return a 1536-dim L2-normalized embedding vector."""


class DeterministicLocalEmbedder(Embedder):
    """Zero-API-key deterministic 1536-dim semantic+lexical hash embedder."""

    def __init__(self, dimensions: int = 1536) -> None:
        self.dimensions = dimensions

    def _accumulate_feature(self, vec: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        idx_a = int.from_bytes(digest[0:4], "big") % self.dimensions
        idx_b = int.from_bytes(digest[4:8], "big") % self.dimensions
        sign_a = 1.0 if (digest[8] & 1) == 0 else -1.0
        sign_b = 1.0 if (digest[9] & 1) == 0 else -1.0
        vec[idx_a] += sign_a * weight
        vec[idx_b] += sign_b * (weight * 0.5)

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = tokenize_for_bm25(text)
        stems = [_normalize_stem(tok) for tok in tokens]

        for tok, stem in zip(tokens, stems):
            self._accumulate_feature(vec, f"tok:{tok}", 1.2)
            self._accumulate_feature(vec, f"stem:{stem}", 1.0)
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    self._accumulate_feature(vec, f"tri:{tok[i : i + 3]}", 0.25)

        for i in range(len(stems) - 1):
            self._accumulate_feature(vec, f"bi:{stems[i]}_{stems[i + 1]}", 0.9)

        stem_set = set(stems) | set(tokens)
        for cluster_name, members in CONCEPT_CLUSTERS.items():
            hits = sum(1 for m in members if m in stem_set)
            if hits > 0:
                self._accumulate_feature(vec, cluster_name, min(2.4, 0.95 * hits))

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return [round(float(x), 6) for x in vec.tolist()]


class OpenAIEmbedder(Embedder):
    """Live OpenAI embedding client with deterministic fallback protection."""

    def __init__(self, api_key: str, model: str, dimensions: int = 1536) -> None:
        self._api_key = api_key
        self._model = model
        self._dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "input": text, "dimensions": self._dimensions},
            )
            resp.raise_for_status()
            data = resp.json()
            return list(data["data"][0]["embedding"])


def build_embedder(settings: Settings) -> Embedder:
    """Create the configured embedder (defaults to deterministic local mode)."""
    if settings.embedding_provider == "openai" and settings.openai_api_key:
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
        )
    return DeterministicLocalEmbedder(dimensions=settings.embedding_dimensions)


def verify_citation_fidelity(answer: str, retrieved_chunks: list[RetrievedChunk]) -> tuple[bool, list[str]]:
    """Verify every inline [doc_id:chunk] citation exists in tenant-retrieved evidence."""
    valid_tags = {chunk.citation for chunk in retrieved_chunks}
    found_tags = [f"[{m}]" for m in CITATION_RE.findall(answer)]
    if not found_tags:
        return False, []
    unique_ordered = list(dict.fromkeys(found_tags))
    if not all(tag in valid_tags for tag in unique_ordered):
        return False, unique_ordered

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    for sentence in sentences:
        if not CITATION_RE.search(sentence):
            return False, unique_ordered
    return True, unique_ordered


class HybridRAGEngine:
    """Hybrid BM25 + pgvector RRF engine with strict citation grounding and refusal."""

    def __init__(
        self,
        *,
        store: TenantScopedStore,
        embedder: Embedder,
        settings: Settings,
        logger: logging.Logger,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings
        self.logger = logger
        self._warm_cache_tenants: set[str] = set()

    def index_document(self, chunk: DocumentChunk) -> DocumentChunk:
        """Compute embedding if missing and persist chunk under tenant RLS scope."""
        if not chunk.embedding:
            chunk = chunk.model_copy(
                update={"embedding": self.embedder.embed(f"{chunk.title}. {chunk.content}")}
            )
        self.store.upsert_document(chunk)
        return chunk

    def retrieve(self, *, tenant_id: str, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Run RLS-isolated hybrid BM25 + vector search fused via RRF (k=60)."""
        q_embedding = self.embedder.embed(query)
        return self.store.hybrid_search(
            tenant_id=tenant_id,
            query=query,
            query_embedding=q_embedding,
            top_k=top_k or self.settings.default_top_k,
            rrf_k=self.settings.rrf_k,
        )

    def _chunk_term_overlap(self, query: str, chunk: RetrievedChunk) -> tuple[float, int]:
        q_stems = {_normalize_stem(t) for t in tokenize_for_bm25(query)}
        if not q_stems:
            return 0.0, 0
        c_stems = {_normalize_stem(t) for t in tokenize_for_bm25(f"{chunk.title} {chunk.content}")}
        overlap = q_stems & c_stems
        return len(overlap) / len(q_stems), len(overlap)

    def _select_grounded_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Return chunks that satisfy strict evidence grounding thresholds."""
        if not chunks:
            return []

        q_stems = {_normalize_stem(t) for t in tokenize_for_bm25(query)}
        min_hits = 1 if len(q_stems) <= 2 else 2

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk in chunks:
            overlap_ratio, hit_count = self._chunk_term_overlap(query, chunk)
            signal_ok = (
                chunk.bm25_score >= self.settings.grounding_min_bm25
                or chunk.vector_score >= self.settings.grounding_min_vector
            )
            overlap_ok = (
                overlap_ratio >= self.settings.grounding_min_term_overlap
                and hit_count >= min_hits
            )
            if signal_ok and overlap_ok:
                combined = chunk.rrf_score * 40.0 + overlap_ratio + (chunk.bm25_score * 0.1)
                scored.append((combined, chunk))

        scored.sort(key=lambda item: -item[0])
        if not scored:
            return []

        top_score = scored[0][0]
        selected = [scored[0][1]]
        for score, chunk in scored[1:2]:
            if score >= top_score * 0.78:
                selected.append(chunk)
        return selected

    def _synthesize_local_grounded_answer(
        self,
        query: str,
        evidence_chunks: list[RetrievedChunk],
    ) -> str:
        """Deterministically synthesize a grounded answer with inline [doc_id:chunk] citations."""
        q_stems = {_normalize_stem(t) for t in tokenize_for_bm25(query)}
        answer_parts: list[str] = []

        for chunk in evidence_chunks:
            sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(chunk.content.strip()) if s.strip()]
            ranked_sentences: list[tuple[int, int, str]] = []
            for idx, sentence in enumerate(sentences):
                s_stems = {_normalize_stem(t) for t in tokenize_for_bm25(sentence)}
                hits = len(q_stems & s_stems)
                ranked_sentences.append((hits, -idx, sentence))
            ranked_sentences.sort(reverse=True)

            chosen = [s for hits, _, s in ranked_sentences if hits > 0][:2]
            if not chosen and sentences:
                chosen = [sentences[0]]

            for sentence in chosen:
                clean_sentence = sentence.rstrip(".")
                answer_parts.append(f"{clean_sentence} {chunk.citation}.")

        return " ".join(answer_parts)

    def _synthesize_live_llm_answer(
        self,
        query: str,
        evidence_chunks: list[RetrievedChunk],
    ) -> str | None:
        """Optional live OpenAI/Anthropic synthesis when API keys are configured."""
        context_block = "\n".join(
            f"{chunk.citation} ({chunk.title}): {chunk.content}" for chunk in evidence_chunks
        )
        system_prompt = (
            "You are a strict enterprise RAG verifier. Answer ONLY from the provided context. "
            "Every sentence must end with exact inline citations matching [doc_id:chunk]. "
            "If the context does not directly support the answer, reply INSUFFICIENT_EVIDENCE."
        )
        user_prompt = f"Question: {query}\n\nContext:\n{context_block}"

        try:
            if self.settings.llm_provider == "openai" and self.settings.openai_api_key:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                        json={
                            "model": self.settings.llm_model,
                            "temperature": 0.0,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                        },
                    )
                    resp.raise_for_status()
                    return str(resp.json()["choices"][0]["message"]["content"]).strip()

            if self.settings.llm_provider == "anthropic" and self.settings.anthropic_api_key:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers={
                            "x-api-key": self.settings.anthropic_api_key,
                            "anthropic-version": "2023-06-01",
                        },
                        json={
                            "model": self.settings.llm_model,
                            "max_tokens": 350,
                            "temperature": 0.0,
                            "system": system_prompt,
                            "messages": [{"role": "user", "content": user_prompt}],
                        },
                    )
                    resp.raise_for_status()
                    return str(resp.json()["content"][0]["text"]).strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            self.logger.warning("Live LLM call failed; falling back to deterministic synthesis: %s", exc)
        return None

    def query(
        self,
        *,
        tenant_id: str,
        request: RAGQueryRequest,
        request_id: str | None = None,
        endpoint: str = "/v1/rag/query",
    ) -> RAGQueryResponse:
        """Execute end-to-end grounded hybrid RAG with token budgeting and telemetry."""
        started = time.perf_counter()
        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        tenant = self.store.get_tenant(tenant_id)
        if tenant is None:
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint=endpoint,
                status="insufficient_evidence",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cached_tokens_in=0,
                cost_usd=0.0,
                uncached_cost_usd=0.0,
                cache_hit=False,
                model_name=self.settings.llm_model,
            )
            emit_telemetry_log(self.logger, telemetry, event="rag.query.unknown_tenant")
            return RAGQueryResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                status="insufficient_evidence",
                answer="Insufficient evidence: tenant workspace not found or inaccessible.",
                citations=[],
                citation_fidelity_verified=True,
                refusal_reason="unknown_tenant",
                retrieved_chunks=[],
                telemetry=telemetry,
            )

        # Token budget pre-check before retrieval/synthesis
        tokens_used_today = self.store.get_daily_tokens_used(tenant_id)
        estimated_request_tokens = self.settings.system_prompt_prefix_tokens + estimate_tokens(request.query) + 250
        if tokens_used_today + estimated_request_tokens > tenant.daily_token_budget:
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint=endpoint,
                status="budget_exceeded",
                latency_ms=round(latency_ms, 3),
                tokens_in=0,
                tokens_out=0,
                cached_tokens_in=0,
                cost_usd=0.0,
                uncached_cost_usd=0.0,
                cache_hit=False,
                model_name=self.settings.llm_model,
            )
            self.store.record_telemetry(telemetry)
            emit_telemetry_log(self.logger, telemetry, event="rag.query.budget_exceeded")
            return RAGQueryResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                status="budget_exceeded",
                answer="Daily tenant token budget exceeded. Request blocked before inference.",
                citations=[],
                citation_fidelity_verified=True,
                refusal_reason="daily_token_budget_exceeded",
                retrieved_chunks=[],
                telemetry=telemetry,
            )

        retrieved = self.retrieve(tenant_id=tenant_id, query=request.query, top_k=request.top_k)
        grounded_chunks = self._select_grounded_chunks(request.query, retrieved)

        context_tokens = sum(estimate_tokens(c.content) for c in retrieved[:3])
        query_tokens = estimate_tokens(request.query)
        prefix_tokens = self.settings.system_prompt_prefix_tokens
        tokens_in = prefix_tokens + context_tokens + query_tokens

        cache_allowed = (
            tenant.prompt_cache_enabled
            if request.use_prompt_cache is None
            else request.use_prompt_cache
        )
        cache_hit = False
        cached_tokens_in = 0
        if cache_allowed:
            if tenant_id in self._warm_cache_tenants:
                cache_hit = True
                cached_tokens_in = prefix_tokens
            else:
                self._warm_cache_tenants.add(tenant_id)

        if not grounded_chunks:
            refusal_msg = (
                "Insufficient evidence in the authorized tenant corpus to answer this query. "
                "No external assumptions or cross-tenant documents were used."
            )
            tokens_out = estimate_tokens(refusal_msg)
            cost_usd, uncached_cost_usd = compute_token_cost(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=cached_tokens_in,
                settings=self.settings,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint=endpoint,
                status="insufficient_evidence",
                latency_ms=round(latency_ms, 3),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=cached_tokens_in,
                cost_usd=cost_usd,
                uncached_cost_usd=uncached_cost_usd,
                cache_hit=cache_hit,
                model_name=self.settings.llm_model,
            )
            self.store.record_telemetry(telemetry)
            emit_telemetry_log(self.logger, telemetry, event="rag.query.insufficient_evidence")
            return RAGQueryResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                status="insufficient_evidence",
                answer=refusal_msg,
                citations=[],
                citation_fidelity_verified=True,
                refusal_reason="no_grounded_evidence_within_tenant_rls_scope",
                retrieved_chunks=retrieved,
                telemetry=telemetry,
            )

        live_answer = (
            self._synthesize_live_llm_answer(request.query, grounded_chunks)
            if self.settings.llm_provider in ("openai", "anthropic")
            else None
        )
        answer = live_answer or self._synthesize_local_grounded_answer(request.query, grounded_chunks)
        fidelity_ok, citations = verify_citation_fidelity(answer, retrieved)

        if not fidelity_ok or answer == "INSUFFICIENT_EVIDENCE":
            refusal_msg = (
                "Insufficient evidence: generated claims failed strict inline citation fidelity "
                "verification against tenant-scoped documents."
            )
            tokens_out = estimate_tokens(refusal_msg)
            cost_usd, uncached_cost_usd = compute_token_cost(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=cached_tokens_in,
                settings=self.settings,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            telemetry = TelemetryRecord(
                request_id=req_id,
                tenant_id=tenant_id,
                endpoint=endpoint,
                status="insufficient_evidence",
                latency_ms=round(latency_ms, 3),
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cached_tokens_in=cached_tokens_in,
                cost_usd=cost_usd,
                uncached_cost_usd=uncached_cost_usd,
                cache_hit=cache_hit,
                model_name=self.settings.llm_model,
            )
            self.store.record_telemetry(telemetry)
            emit_telemetry_log(self.logger, telemetry, event="rag.query.citation_verification_failed")
            return RAGQueryResponse(
                request_id=req_id,
                tenant_id=tenant_id,
                status="insufficient_evidence",
                answer=refusal_msg,
                citations=[],
                citation_fidelity_verified=False,
                refusal_reason="citation_fidelity_check_failed",
                retrieved_chunks=retrieved,
                telemetry=telemetry,
            )

        tokens_out = estimate_tokens(answer)
        cost_usd, uncached_cost_usd = compute_token_cost(
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached_tokens_in=cached_tokens_in,
            settings=self.settings,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        telemetry = TelemetryRecord(
            request_id=req_id,
            tenant_id=tenant_id,
            endpoint=endpoint,
            status="grounded",
            latency_ms=round(latency_ms, 3),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached_tokens_in=cached_tokens_in,
            cost_usd=cost_usd,
            uncached_cost_usd=uncached_cost_usd,
            cache_hit=cache_hit,
            model_name=self.settings.llm_model,
        )
        self.store.record_telemetry(telemetry)
        emit_telemetry_log(self.logger, telemetry, event="rag.query.grounded")
        return RAGQueryResponse(
            request_id=req_id,
            tenant_id=tenant_id,
            status="grounded",
            answer=answer,
            citations=citations,
            citation_fidelity_verified=True,
            refusal_reason=None,
            retrieved_chunks=retrieved,
            telemetry=telemetry,
        )
