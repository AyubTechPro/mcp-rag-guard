"""Tenant-scoped storage backends with strict Row-Level Security semantics."""

from __future__ import annotations

import json
import math
import re
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from app.models import (
    DeadLetterRecord,
    DocumentChunk,
    RetrievedChunk,
    TelemetryRecord,
    TenantConfig,
    ToolAuditLog,
    utc_now,
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "does",
        "do",
        "can",
        "must",
        "should",
        "per",
        "any",
        "all",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light English stopword filtering."""
    raw_tokens = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        tokens.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) > 1 and part not in STOPWORDS:
                    tokens.append(part)
    return tokens


class TenantScopedStore(ABC):
    """Abstract multi-tenant persistence layer enforcing RLS isolation."""

    @abstractmethod
    def upsert_tenant(self, tenant: TenantConfig) -> None:
        """Create or update a tenant definition."""

    @abstractmethod
    def get_tenant(self, tenant_id: str) -> TenantConfig | None:
        """Fetch tenant configuration strictly for tenant_id."""

    @abstractmethod
    def list_tenant_ids(self) -> list[str]:
        """List registered tenant IDs (health/admin metadata only)."""

    @abstractmethod
    def upsert_document(self, chunk: DocumentChunk) -> None:
        """Insert or update a tenant-scoped document chunk."""

    @abstractmethod
    def hybrid_search(
        self,
        *,
        tenant_id: str,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Run RLS-isolated BM25 + vector cosine retrieval fused with RRF."""

    @abstractmethod
    def record_audit_log(self, log: ToolAuditLog) -> None:
        """Persist an immutable MCP tool audit log under tenant_id."""

    @abstractmethod
    def list_audit_logs(self, tenant_id: str, limit: int = 50) -> list[ToolAuditLog]:
        """Return recent audit logs strictly for tenant_id."""

    @abstractmethod
    def enqueue_dead_letter(
        self,
        *,
        request_id: str,
        tenant_id: str,
        tool_name: str,
        payload: dict[str, Any],
        error_message: str,
        max_retries: int,
        base_backoff_seconds: float,
    ) -> DeadLetterRecord:
        """Enqueue a failed MCP tool call into the tenant's dead-letter queue."""

    @abstractmethod
    def get_dead_letter(self, tenant_id: str, dlq_id: str) -> DeadLetterRecord | None:
        """Fetch a single dead-letter record strictly within tenant_id."""

    @abstractmethod
    def list_dead_letters(self, tenant_id: str) -> list[DeadLetterRecord]:
        """List dead-letter records strictly for tenant_id."""

    @abstractmethod
    def update_dead_letter(self, record: DeadLetterRecord) -> None:
        """Update status and retry metadata for a tenant's DLQ record."""

    @abstractmethod
    def record_telemetry(self, record: TelemetryRecord) -> None:
        """Append a token/cost telemetry entry to the tenant's ledger."""

    @abstractmethod
    def list_telemetry(self, tenant_id: str, limit: int = 200) -> list[TelemetryRecord]:
        """Return telemetry entries strictly for tenant_id."""

    @abstractmethod
    def get_daily_tokens_used(self, tenant_id: str) -> int:
        """Return total tokens consumed today by tenant_id."""


class InMemoryTenantStore(TenantScopedStore):
    """In-memory multi-tenant store that mirrors PostgreSQL RLS isolation."""

    def __init__(self) -> None:
        self._tenants: dict[str, TenantConfig] = {}
        self._documents: list[DocumentChunk] = []
        self._audit_logs: list[ToolAuditLog] = []
        self._dlq: dict[str, DeadLetterRecord] = {}
        self._telemetry: list[TelemetryRecord] = []

    def upsert_tenant(self, tenant: TenantConfig) -> None:
        self._tenants[tenant.tenant_id] = tenant

    def get_tenant(self, tenant_id: str) -> TenantConfig | None:
        return self._tenants.get(tenant_id)

    def list_tenant_ids(self) -> list[str]:
        return sorted(self._tenants.keys())

    def upsert_document(self, chunk: DocumentChunk) -> None:
        for idx, existing in enumerate(self._documents):
            if (
                existing.tenant_id == chunk.tenant_id
                and existing.doc_id == chunk.doc_id
                and existing.chunk_index == chunk.chunk_index
            ):
                self._documents[idx] = chunk
                return
        self._documents.append(chunk)

    def hybrid_search(
        self,
        *,
        tenant_id: str,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        # Strict RLS filter: zero visibility into rows belonging to any other tenant
        scoped_docs = [doc for doc in self._documents if doc.tenant_id == tenant_id]
        if not scoped_docs:
            return []

        query_terms = tokenize_for_bm25(query)
        doc_tokens = [tokenize_for_bm25(f"{d.title} {d.title} {d.content}") for d in scoped_docs]
        doc_count = len(scoped_docs)
        avg_dl = sum(len(toks) for toks in doc_tokens) / max(doc_count, 1)

        # Document frequency for Okapi BM25
        df: Counter[str] = Counter()
        for toks in doc_tokens:
            for term in set(toks):
                df[term] += 1

        k1 = 1.5
        b = 0.75
        bm25_scores: list[float] = []
        for toks in doc_tokens:
            tf = Counter(toks)
            dl = max(len(toks), 1)
            score = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                n_q = df.get(term, 0)
                idf = math.log(1.0 + (doc_count - n_q + 0.5) / (n_q + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
                score += idf * ((freq * (k1 + 1.0)) / denom)
            bm25_scores.append(score)

        # Cosine similarity over normalized 1536-dim embeddings
        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec)) or 1.0
        q_vec = q_vec / q_norm

        vector_scores: list[float] = []
        for doc in scoped_docs:
            d_vec = np.asarray(doc.embedding, dtype=np.float32)
            d_norm = float(np.linalg.norm(d_vec)) or 1.0
            sim = float(np.dot(q_vec, d_vec / d_norm))
            vector_scores.append(max(sim, 0.0))

        # Rank lists for RRF (1-indexed)
        bm25_ranked = sorted(
            [i for i, s in enumerate(bm25_scores) if s > 0.0],
            key=lambda i: (-bm25_scores[i], scoped_docs[i].doc_id, scoped_docs[i].chunk_index),
        )
        vector_ranked = sorted(
            range(doc_count),
            key=lambda i: (-vector_scores[i], scoped_docs[i].doc_id, scoped_docs[i].chunk_index),
        )

        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}
        vector_rank_map = {idx: rank + 1 for rank, idx in enumerate(vector_ranked)}

        results: list[RetrievedChunk] = []
        for idx, doc in enumerate(scoped_docs):
            b_rank = bm25_rank_map.get(idx)
            v_rank = vector_rank_map.get(idx)
            rrf = 0.0
            if b_rank is not None:
                rrf += 1.0 / (rrf_k + b_rank)
            if v_rank is not None:
                rrf += 1.0 / (rrf_k + v_rank)
            results.append(
                RetrievedChunk(
                    doc_id=doc.doc_id,
                    chunk_index=doc.chunk_index,
                    citation=doc.citation_tag,
                    title=doc.title,
                    source_uri=doc.source_uri,
                    content=doc.content,
                    bm25_score=round(bm25_scores[idx], 4),
                    vector_score=round(vector_scores[idx], 4),
                    bm25_rank=b_rank,
                    vector_rank=v_rank,
                    rrf_score=round(rrf, 6),
                )
            )

        results.sort(
            key=lambda r: (-r.rrf_score, -r.bm25_score, -r.vector_score, r.doc_id, r.chunk_index)
        )
        return results[:top_k]

    def record_audit_log(self, log: ToolAuditLog) -> None:
        self._audit_logs.append(log)

    def list_audit_logs(self, tenant_id: str, limit: int = 50) -> list[ToolAuditLog]:
        scoped = [row for row in self._audit_logs if row.tenant_id == tenant_id]
        return list(reversed(scoped[-limit:]))

    def enqueue_dead_letter(
        self,
        *,
        request_id: str,
        tenant_id: str,
        tool_name: str,
        payload: dict[str, Any],
        error_message: str,
        max_retries: int,
        base_backoff_seconds: float,
    ) -> DeadLetterRecord:
        now = utc_now()
        dlq_id = f"dlq-{uuid.uuid4().hex[:12]}"
        record = DeadLetterRecord(
            id=dlq_id,
            request_id=request_id,
            tenant_id=tenant_id,
            tool_name=tool_name,
            payload=payload,
            error_message=error_message,
            retry_count=0,
            max_retries=max_retries,
            next_retry_at=now + timedelta(seconds=base_backoff_seconds),
            status="pending",
            created_at=now,
            updated_at=now,
        )
        self._dlq[dlq_id] = record
        return record

    def get_dead_letter(self, tenant_id: str, dlq_id: str) -> DeadLetterRecord | None:
        rec = self._dlq.get(dlq_id)
        if rec is None or rec.tenant_id != tenant_id:
            return None
        return rec

    def list_dead_letters(self, tenant_id: str) -> list[DeadLetterRecord]:
        return [rec for rec in self._dlq.values() if rec.tenant_id == tenant_id]

    def update_dead_letter(self, record: DeadLetterRecord) -> None:
        existing = self._dlq.get(record.id)
        if existing is not None and existing.tenant_id != record.tenant_id:
            raise PermissionError("Cross-tenant DLQ mutation blocked by RLS boundary.")
        record.updated_at = utc_now()
        self._dlq[record.id] = record

    def record_telemetry(self, record: TelemetryRecord) -> None:
        self._telemetry.append(record)

    def list_telemetry(self, tenant_id: str, limit: int = 200) -> list[TelemetryRecord]:
        scoped = [row for row in self._telemetry if row.tenant_id == tenant_id]
        return list(reversed(scoped[-limit:]))

    def get_daily_tokens_used(self, tenant_id: str) -> int:
        today = datetime.now(UTC).date()
        return sum(
            row.tokens_in + row.tokens_out
            for row in self._telemetry
            if row.tenant_id == tenant_id and row.timestamp.date() == today
        )


class PostgresTenantStore(TenantScopedStore):
    """PostgreSQL + pgvector backend enforcing RLS via SET LOCAL app.current_tenant_id."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def _connect(self) -> Any:
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self._database_url)
        register_vector(conn)
        return conn

    def _set_tenant_context(self, cur: Any, tenant_id: str) -> None:
        cur.execute("SELECT set_config('app.current_tenant_id', %s, true)", (tenant_id,))

    def upsert_tenant(self, tenant: TenantConfig) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._set_tenant_context(cur, tenant.tenant_id)
                cur.execute(
                    """
                    INSERT INTO tenants (
                        tenant_id, name, role_scope, daily_token_budget,
                        rate_limit_rpm, prompt_cache_enabled
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        role_scope = EXCLUDED.role_scope,
                        daily_token_budget = EXCLUDED.daily_token_budget,
                        rate_limit_rpm = EXCLUDED.rate_limit_rpm,
                        prompt_cache_enabled = EXCLUDED.prompt_cache_enabled
                    """,
                    (
                        tenant.tenant_id,
                        tenant.name,
                        tenant.role_scope,
                        tenant.daily_token_budget,
                        tenant.rate_limit_rpm,
                        tenant.prompt_cache_enabled,
                    ),
                )
            conn.commit()

    def get_tenant(self, tenant_id: str) -> TenantConfig | None:
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                """
                    SELECT tenant_id, name, role_scope, daily_token_budget,
                           rate_limit_rpm, prompt_cache_enabled
                    FROM tenants
                    WHERE tenant_id = %s
                    """,
                (tenant_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return TenantConfig(
                tenant_id=row[0],
                name=row[1],
                role_scope=row[2],
                daily_token_budget=row[3],
                rate_limit_rpm=row[4],
                prompt_cache_enabled=row[5],
            )

    def list_tenant_ids(self) -> list[str]:
        return []

    def upsert_document(self, chunk: DocumentChunk) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._set_tenant_context(cur, chunk.tenant_id)
                cur.execute(
                    """
                    INSERT INTO documents (
                        tenant_id, doc_id, chunk_index, title,
                        source_uri, content, metadata, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (tenant_id, doc_id, chunk_index) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_uri = EXCLUDED.source_uri,
                        content = EXCLUDED.content,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        chunk.tenant_id,
                        chunk.doc_id,
                        chunk.chunk_index,
                        chunk.title,
                        chunk.source_uri,
                        chunk.content,
                        json.dumps(chunk.metadata),
                        chunk.embedding,
                    ),
                )
            conn.commit()

    def hybrid_search(
        self,
        *,
        tenant_id: str,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        sql = """
        WITH bm25_ranked AS (
            SELECT
                id,
                ts_rank_cd(content_tsv, plainto_tsquery('english', %s)) AS bm25_score,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(content_tsv, plainto_tsquery('english', %s)) DESC,
                             doc_id ASC, chunk_index ASC
                ) AS bm25_rank
            FROM documents
            WHERE content_tsv @@ plainto_tsquery('english', %s)
            LIMIT 25
        ),
        vector_ranked AS (
            SELECT
                id,
                GREATEST(1.0 - (embedding <=> %s::vector), 0.0) AS vector_score,
                ROW_NUMBER() OVER (
                    ORDER BY embedding <=> %s::vector ASC, doc_id ASC, chunk_index ASC
                ) AS vector_rank
            FROM documents
            LIMIT 25
        ),
        fused AS (
            SELECT
                COALESCE(b.id, v.id) AS id,
                COALESCE(b.bm25_score, 0.0) AS bm25_score,
                COALESCE(v.vector_score, 0.0) AS vector_score,
                b.bm25_rank,
                v.vector_rank,
                COALESCE(1.0 / (%s + b.bm25_rank), 0.0)
                    + COALESCE(1.0 / (%s + v.vector_rank), 0.0) AS rrf_score
            FROM bm25_ranked b
            FULL OUTER JOIN vector_ranked v ON b.id = v.id
        )
        SELECT
            d.doc_id, d.chunk_index, d.title, d.source_uri, d.content,
            f.bm25_score, f.vector_score, f.bm25_rank, f.vector_rank, f.rrf_score
        FROM fused f
        JOIN documents d ON d.id = f.id
        ORDER BY f.rrf_score DESC, f.bm25_score DESC, f.vector_score DESC
        LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                sql,
                (
                    query,
                    query,
                    query,
                    query_embedding,
                    query_embedding,
                    rrf_k,
                    rrf_k,
                    top_k,
                ),
            )
            rows = cur.fetchall()

        return [
            RetrievedChunk(
                doc_id=row[0],
                chunk_index=row[1],
                citation=f"[{row[0]}:{row[1]}]",
                title=row[2],
                source_uri=row[3],
                content=row[4],
                bm25_score=round(float(row[5]), 4),
                vector_score=round(float(row[6]), 4),
                bm25_rank=int(row[7]) if row[7] is not None else None,
                vector_rank=int(row[8]) if row[8] is not None else None,
                rrf_score=round(float(row[9]), 6),
            )
            for row in rows
        ]

    def record_audit_log(self, log: ToolAuditLog) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._set_tenant_context(cur, log.tenant_id)
                cur.execute(
                    """
                    INSERT INTO tool_audit_logs (
                        request_id, tenant_id, actor_role, tool_name, arguments_hash,
                        status, denial_reason, latency_ms, tokens_in, tokens_out, cost_usd
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        log.request_id,
                        log.tenant_id,
                        log.actor_role,
                        log.tool_name,
                        log.arguments_hash,
                        log.status,
                        log.denial_reason,
                        log.latency_ms,
                        log.tokens_in,
                        log.tokens_out,
                        log.cost_usd,
                    ),
                )
            conn.commit()

    def list_audit_logs(self, tenant_id: str, limit: int = 50) -> list[ToolAuditLog]:
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                """
                    SELECT id::text, request_id, tenant_id, actor_role, tool_name,
                           arguments_hash, status, denial_reason, latency_ms,
                           tokens_in, tokens_out, cost_usd::float, created_at
                    FROM tool_audit_logs
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                (limit,),
            )
            rows = cur.fetchall()
        return [
            ToolAuditLog(
                id=r[0],
                request_id=r[1],
                tenant_id=r[2],
                actor_role=r[3],
                tool_name=r[4],
                arguments_hash=r[5],
                status=r[6],
                denial_reason=r[7],
                latency_ms=r[8],
                tokens_in=r[9],
                tokens_out=r[10],
                cost_usd=r[11],
                created_at=r[12],
            )
            for r in rows
        ]

    def enqueue_dead_letter(
        self,
        *,
        request_id: str,
        tenant_id: str,
        tool_name: str,
        payload: dict[str, Any],
        error_message: str,
        max_retries: int,
        base_backoff_seconds: float,
    ) -> DeadLetterRecord:
        now = utc_now()
        next_retry = now + timedelta(seconds=base_backoff_seconds)
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._set_tenant_context(cur, tenant_id)
                cur.execute(
                    """
                    INSERT INTO dead_letter_queue (
                        request_id, tenant_id, tool_name, payload, error_message,
                        retry_count, max_retries, next_retry_at, status
                    )
                    VALUES (%s, %s, %s, %s::jsonb, %s, 0, %s, %s, 'pending')
                    RETURNING id::text, created_at, updated_at
                    """,
                    (
                        request_id,
                        tenant_id,
                        tool_name,
                        json.dumps(payload),
                        error_message,
                        max_retries,
                        next_retry,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        return DeadLetterRecord(
            id=row[0],
            request_id=request_id,
            tenant_id=tenant_id,
            tool_name=tool_name,
            payload=payload,
            error_message=error_message,
            retry_count=0,
            max_retries=max_retries,
            next_retry_at=next_retry,
            status="pending",
            created_at=row[1],
            updated_at=row[2],
        )

    def get_dead_letter(self, tenant_id: str, dlq_id: str) -> DeadLetterRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                """
                    SELECT id::text, request_id, tenant_id, tool_name, payload,
                           error_message, retry_count, max_retries, next_retry_at,
                           status, created_at, updated_at
                    FROM dead_letter_queue
                    WHERE id = %s::uuid
                    """,
                (dlq_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return DeadLetterRecord(
            id=row[0],
            request_id=row[1],
            tenant_id=row[2],
            tool_name=row[3],
            payload=row[4],
            error_message=row[5],
            retry_count=row[6],
            max_retries=row[7],
            next_retry_at=row[8],
            status=row[9],
            created_at=row[10],
            updated_at=row[11],
        )

    def list_dead_letters(self, tenant_id: str) -> list[DeadLetterRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                """
                    SELECT id::text, request_id, tenant_id, tool_name, payload,
                           error_message, retry_count, max_retries, next_retry_at,
                           status, created_at, updated_at
                    FROM dead_letter_queue
                    ORDER BY created_at DESC
                    """
            )
            rows = cur.fetchall()
        return [
            DeadLetterRecord(
                id=r[0],
                request_id=r[1],
                tenant_id=r[2],
                tool_name=r[3],
                payload=r[4],
                error_message=r[5],
                retry_count=r[6],
                max_retries=r[7],
                next_retry_at=r[8],
                status=r[9],
                created_at=r[10],
                updated_at=r[11],
            )
            for r in rows
        ]

    def update_dead_letter(self, record: DeadLetterRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._set_tenant_context(cur, record.tenant_id)
                cur.execute(
                    """
                    UPDATE dead_letter_queue
                    SET retry_count = %s,
                        next_retry_at = %s,
                        status = %s,
                        error_message = %s,
                        updated_at = NOW()
                    WHERE id = %s::uuid
                    """,
                    (
                        record.retry_count,
                        record.next_retry_at,
                        record.status,
                        record.error_message,
                        record.id,
                    ),
                )
            conn.commit()

    def record_telemetry(self, record: TelemetryRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._set_tenant_context(cur, record.tenant_id)
                cur.execute(
                    """
                    INSERT INTO token_usage_ledger (
                        request_id, tenant_id, endpoint, model_name,
                        tokens_in, tokens_out, cached_tokens_in, cache_hit, cost_usd
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record.request_id,
                        record.tenant_id,
                        record.endpoint,
                        record.model_name,
                        record.tokens_in,
                        record.tokens_out,
                        record.cached_tokens_in,
                        record.cache_hit,
                        record.cost_usd,
                    ),
                )
            conn.commit()

    def list_telemetry(self, tenant_id: str, limit: int = 200) -> list[TelemetryRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                """
                    SELECT created_at, request_id, tenant_id, endpoint, model_name,
                           tokens_in, tokens_out, cached_tokens_in, cache_hit, cost_usd::float
                    FROM token_usage_ledger
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                (limit,),
            )
            rows = cur.fetchall()
        return [
            TelemetryRecord(
                timestamp=r[0],
                request_id=r[1],
                tenant_id=r[2],
                endpoint=r[3],
                status="ok",
                latency_ms=0.0,
                model_name=r[4],
                tokens_in=r[5],
                tokens_out=r[6],
                cached_tokens_in=r[7],
                cache_hit=r[8],
                cost_usd=r[9],
                uncached_cost_usd=r[9],
            )
            for r in rows
        ]

    def get_daily_tokens_used(self, tenant_id: str) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            self._set_tenant_context(cur, tenant_id)
            cur.execute(
                """
                    SELECT COALESCE(SUM(tokens_in + tokens_out), 0)
                    FROM token_usage_ledger
                    WHERE created_at >= date_trunc('day', NOW() AT TIME ZONE 'UTC')
                    """
            )
            row = cur.fetchone()
        return int(row[0]) if row else 0
