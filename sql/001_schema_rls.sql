-- Production PostgreSQL + pgvector schema with strict Row-Level Security (RLS)
-- Compatible with pgvector/pgvector:pg16

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Application least-privilege role (cannot bypass RLS)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mcp_app_role') THEN
        CREATE ROLE mcp_app_role NOINHERIT LOGIN PASSWORD 'mcp_app_password';
    END IF;
END
$$;

-- 1. Tenants table: per-tenant RBAC scope, token budgets, and rate limits
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role_scope TEXT NOT NULL CHECK (role_scope IN ('read_only', 'write_scoped')),
    daily_token_budget INTEGER NOT NULL CHECK (daily_token_budget > 0),
    rate_limit_rpm INTEGER NOT NULL CHECK (rate_limit_rpm > 0),
    prompt_cache_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Documents table: vector(1536) + generated tsvector for hybrid BM25/FTS + vector retrieval
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    title TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(1536) NOT NULL,
    content_tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'B')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_doc
    ON documents (tenant_id, doc_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_documents_content_tsv_gin
    ON documents USING GIN (content_tsv);

CREATE INDEX IF NOT EXISTS idx_documents_embedding_hnsw
    ON documents USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 3. Tool audit logs: immutable audit trail for every MCP tool invocation
CREATE TABLE IF NOT EXISTS tool_audit_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    actor_role TEXT NOT NULL CHECK (actor_role IN ('read_only', 'write_scoped')),
    tool_name TEXT NOT NULL,
    arguments_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    denial_reason TEXT,
    latency_ms DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0),
    tokens_in INTEGER NOT NULL DEFAULT 0 CHECK (tokens_in >= 0),
    tokens_out INTEGER NOT NULL DEFAULT 0 CHECK (tokens_out >= 0),
    cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tool_audit_logs_tenant_created
    ON tool_audit_logs (tenant_id, created_at DESC);

-- 4. Dead-letter queue: failed tool calls with bounded retry backoff
CREATE TABLE IF NOT EXISTS dead_letter_queue (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    tool_name TEXT NOT NULL,
    payload JSONB NOT NULL,
    error_message TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    max_retries INTEGER NOT NULL DEFAULT 3 CHECK (max_retries > 0),
    next_retry_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status TEXT NOT NULL CHECK (status IN ('pending', 'retrying', 'recovered', 'exhausted')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dlq_tenant_status_retry
    ON dead_letter_queue (tenant_id, status, next_retry_at);

-- 5. Token usage ledger: per-request token accounting and cache savings
CREATE TABLE IF NOT EXISTS token_usage_ledger (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    endpoint TEXT NOT NULL,
    model_name TEXT NOT NULL,
    tokens_in INTEGER NOT NULL CHECK (tokens_in >= 0),
    tokens_out INTEGER NOT NULL CHECK (tokens_out >= 0),
    cached_tokens_in INTEGER NOT NULL DEFAULT 0 CHECK (cached_tokens_in >= 0),
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    cost_usd NUMERIC(12, 8) NOT NULL CHECK (cost_usd >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_token_ledger_tenant_created
    ON token_usage_ledger (tenant_id, created_at DESC);

-- Helper function returning current session tenant_id safely (NULL if unset)
CREATE OR REPLACE FUNCTION current_app_tenant_id()
RETURNS TEXT
LANGUAGE SQL
STABLE
AS $$
    SELECT NULLIF(current_setting('app.current_tenant_id', true), '');
$$;

-- Enable and force Row-Level Security on all multi-tenant tables
ALTER TABLE tenants ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenants FORCE ROW LEVEL SECURITY;

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;

ALTER TABLE tool_audit_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE tool_audit_logs FORCE ROW LEVEL SECURITY;

ALTER TABLE dead_letter_queue ENABLE ROW LEVEL SECURITY;
ALTER TABLE dead_letter_queue FORCE ROW LEVEL SECURITY;

ALTER TABLE token_usage_ledger ENABLE ROW LEVEL SECURITY;
ALTER TABLE token_usage_ledger FORCE ROW LEVEL SECURITY;

-- Drop existing policies for idempotent migrations
DROP POLICY IF EXISTS tenants_isolation_policy ON tenants;
DROP POLICY IF EXISTS documents_isolation_policy ON documents;
DROP POLICY IF EXISTS tool_audit_logs_isolation_policy ON tool_audit_logs;
DROP POLICY IF EXISTS dead_letter_queue_isolation_policy ON dead_letter_queue;
DROP POLICY IF EXISTS token_usage_ledger_isolation_policy ON token_usage_ledger;

-- Strict tenant isolation policies: zero rows visible when app.current_tenant_id is unset
CREATE POLICY tenants_isolation_policy ON tenants
    USING (tenant_id = current_app_tenant_id())
    WITH CHECK (tenant_id = current_app_tenant_id());

CREATE POLICY documents_isolation_policy ON documents
    USING (tenant_id = current_app_tenant_id())
    WITH CHECK (tenant_id = current_app_tenant_id());

CREATE POLICY tool_audit_logs_isolation_policy ON tool_audit_logs
    USING (tenant_id = current_app_tenant_id())
    WITH CHECK (tenant_id = current_app_tenant_id());

CREATE POLICY dead_letter_queue_isolation_policy ON dead_letter_queue
    USING (tenant_id = current_app_tenant_id())
    WITH CHECK (tenant_id = current_app_tenant_id());

CREATE POLICY token_usage_ledger_isolation_policy ON token_usage_ledger
    USING (tenant_id = current_app_tenant_id())
    WITH CHECK (tenant_id = current_app_tenant_id());

-- Grant narrow runtime permissions to mcp_app_role
GRANT USAGE ON SCHEMA public TO mcp_app_role;
GRANT SELECT, INSERT, UPDATE, DELETE ON tenants, documents, tool_audit_logs, dead_letter_queue, token_usage_ledger TO mcp_app_role;
GRANT EXECUTE ON FUNCTION current_app_tenant_id() TO mcp_app_role;
