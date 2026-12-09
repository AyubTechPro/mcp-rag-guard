# MCP-RAG-Guard

Production multi-tenant RAG and permission-scoped Model Context Protocol (MCP) server built with Python 3.12, FastAPI, Pydantic v2, PostgreSQL 16 + pgvector, and Docker.

## Execution Modes (Honest Scope)

MCP-RAG-Guard supports two explicit execution modes so CI remains fast and deterministic while production runs against real PostgreSQL/pgvector and live LLM APIs:

1. **Deterministic CI Policy & Retrieval Gate (Default in `pytest` and GitHub Actions)**
   - Runs against the in-memory RLS-scoped store and deterministic local 1536-dim embedder/synthesizer with zero external API keys required.
   - Verifies tenant RLS boundaries, RBAC scope enforcement (`read_only` vs `write_scoped`), Pydantic v2 schema validation, sliding-window rate limits, daily token caps, DLQ capture/replay, RRF (`k=60`) ranking, inline `[doc_id:chunk]` citation alignment, and deterministic refusal.
   - Local policy and retrieval overhead is typically ~0.5 to 0.7 ms p95; token cost projections (`$/1K queries`) are modeled from standard published API rates (`$2.50 / 1M` uncached input, `$0.25 / 1M` cached input, `$10.00 / 1M` output).

2. **Live Provider Mode (Docker Compose / Production `.env`)**
   - Connects to PostgreSQL 16 + pgvector (`STORAGE_BACKEND=postgres`) with forced Row-Level Security (`sql/001_schema_rls.sql`) and live OpenAI, Anthropic, or Gemini-compatible API keys configured via `.env`.
   - Typical end-to-end latency in Live Provider Mode is 500 to 1,500 ms depending on upstream embedding and LLM generation providers.

## Architecture Summary

1. **PostgreSQL 16 + pgvector with Forced Row-Level Security (`sql/001_schema_rls.sql`)**
   - Multi-tenant tables: `tenants`, `documents` (`vector(1536)` HNSW cosine index + generated `tsvector` GIN index), `tool_audit_logs`, `dead_letter_queue`, and `token_usage_ledger`.
   - `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` applied to all 5 tables, scoped to `current_setting('app.current_tenant_id', true)` under a least-privilege non-superuser role (`mcp_app_role`).
   - Transactions set `SET LOCAL app.current_tenant_id` before every query or mutation.

2. **Hybrid BM25 + Vector Retrieval and Citation Grounding (`app/rag_engine.py`)**
   - Combines lexical BM25 / PostgreSQL `ts_rank_cd` with 1536-dim cosine similarity using Reciprocal Rank Fusion (`k = 60`).
   - Enforces inline `[doc_id:chunk]` citation verification on every factual sentence.
   - Returns deterministic refusal (`status="insufficient_evidence"`) whenever a query lacks grounded evidence within the caller's tenant scope or probes another tenant's corpus.

3. **Permission-Scoped MCP Tool Registry (`app/mcp_server.py`)**
   - Enforces effective RBAC scope (`min(tenant.role_scope, actor_role)`) separating `read_only` from `write_scoped` tools.
   - Validates every tool payload against strict Pydantic v2 JSON schemas (`extra="forbid"`).
   - Protects downstream tools with per-tenant sliding-window rate limits (HTTP 429 + `Retry-After`), hard daily token caps (HTTP 402), immutable audit logs, and a Dead-Letter Queue (HTTP 202) with exponential backoff replay.

4. **Interactive Local Playground, Swagger UI, and Structured JSON Telemetry (`app/main.py`, `app/playground.py`, `app/telemetry.py`)**
   - `GET /`: Minimal local web playground to switch tenants (`acme-fin`, `medcore-rx`, `helios-ops`), execute live `POST /v1/rag/query` and `POST /v1/mcp/tools/call` requests, and inspect raw JSON, citations, RRF scores, and RLS/RBAC blocks.
   - `GET /docs`: Standard FastAPI OpenAPI / Swagger UI.
   - Emits single-line JSON logs containing `request_id`, `tenant_id`, `endpoint`, `status`, `latency_ms`, `tokens_in`, `tokens_out`, `cached_tokens_in`, `cost_usd`, and `cache_hit`.

## Quickstart (Local Deterministic Mode)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Lint, unit/integration tests, and 30-case deterministic CI gate
ruff check app tests evals
pytest -v
python -m evals.run_eval

# Start FastAPI server (Playground at http://127.0.0.1:8000/ and Swagger at /docs)
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Quickstart (Live Provider Mode via Docker Compose)

```bash
cp .env.example .env
# Edit .env to set EMBEDDING_PROVIDER, LLM_PROVIDER, and API keys
docker compose up --build
```

PostgreSQL automatically applies `sql/001_schema_rls.sql` on initialization and starts the FastAPI service once `pg_isready` reports healthy.

## API Examples

### Grounded Hybrid RAG Query

```bash
curl -s -X POST http://127.0.0.1:8000/v1/rag/query \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme-fin" \
  -d '{"query": "What approvals are required for wire transfers above $250,000?", "top_k": 5}'
```

### Permission-Scoped MCP Tool Call

```bash
curl -s -X POST http://127.0.0.1:8000/v1/mcp/tools/call \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: acme-fin" \
  -H "X-Actor-Role: write_scoped" \
  -d '{
    "tool_name": "tickets.create_escalation",
    "arguments": {
      "severity": "SEV-1",
      "summary": "Settlement gateway HTTP 503 burst",
      "cited_doc_id": "FIN-API-04"
    }
  }'
```

### Tenant Telemetry and Cost Economics

```bash
curl -s "http://127.0.0.1:8000/v1/telemetry" -H "X-Tenant-ID: acme-fin"
```

## Repository Layout

```text
mcp-rag-guard/
├── app/
│   ├── config.py          # Pydantic settings (.env support)
│   ├── main.py            # FastAPI endpoints, playground route, request-ID middleware
│   ├── mcp_server.py      # RBAC MCP registry, rate limiter, token capper, DLQ
│   ├── models.py          # Strict Pydantic v2 schemas
│   ├── playground.py      # Minimal local web playground served at GET /
│   ├── rag_engine.py      # Hybrid BM25 + vector RRF (k=60) and citation verifier
│   ├── seed_data.py       # 3-tenant enterprise policy corpus
│   ├── storage.py         # PostgreSQL/pgvector RLS store + in-memory RLS store
│   └── telemetry.py       # Structured JSON logger and prompt-cache cost accounting
├── evals/
│   └── run_eval.py        # 30-case deterministic CI policy & retrieval gate
├── portfolio_assets/
│   └── 01_architecture_rbac_mcp.png  # System architecture & Postgres RLS blueprint
├── sql/
│   └── 001_schema_rls.sql # Postgres 16 + pgvector schema with FORCE ROW LEVEL SECURITY
├── tests/                 # Pytest unit, RLS, RBAC, DLQ, and FastAPI integration suite
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```
