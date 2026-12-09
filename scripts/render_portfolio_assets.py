"""Render the clean 1600x1200 architecture and Postgres RLS blueprint PNG."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "portfolio_assets"
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

BLUEPRINT_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><style>
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  width: 1600px;
  height: 1200px;
  overflow: hidden;
  background: #090D16;
  color: #E2E8F0;
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif;
  -webkit-font-smoothing: antialiased;
}
.canvas {
  width: 1600px;
  height: 1200px;
  padding: 36px 42px 30px 42px;
  background:
    radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.06), transparent 36%),
    linear-gradient(180deg, #0A0F1A 0%, #070B12 100%);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  padding-bottom: 18px;
  border-bottom: 1px solid #1E293B;
}
.eyebrow {
  font-family: "SF Mono", "JetBrains Mono", Menlo, monospace;
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 1.2px;
  text-transform: uppercase;
  color: #38BDF8;
  margin-bottom: 6px;
}
h1 {
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.5px;
  color: #F8FAFC;
  white-space: nowrap;
}
.subtitle {
  font-size: 14.5px;
  color: #94A3B8;
  margin-top: 5px;
}
.badges {
  display: flex;
  gap: 8px;
  align-items: center;
  flex-shrink: 0;
}
.badge {
  font-family: "SF Mono", "JetBrains Mono", Menlo, monospace;
  font-size: 11.5px;
  font-weight: 600;
  padding: 6px 11px;
  border-radius: 6px;
  border: 1px solid #26354D;
  background: #111827;
  color: #CBD5E1;
  white-space: nowrap;
}
.badge.green { border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.12); color: #34D399; }
.badge.cyan { border-color: rgba(56,189,248,0.45); background: rgba(56,189,248,0.12); color: #38BDF8; }
.badge.amber { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); color: #FBBF24; }
.grid-main {
  display: grid;
  grid-template-columns: 1080px 1fr;
  gap: 20px;
  flex: 1;
  margin: 18px 0;
}
.diagram-wrap {
  background: #0D1422;
  border: 1px solid #1E2D45;
  border-radius: 12px;
  padding: 18px 16px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.side-col {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.card {
  background: #0F1624;
  border: 1px solid #1F2C42;
  border-radius: 12px;
  padding: 20px 22px;
}
.card-title {
  font-family: "SF Mono", "JetBrains Mono", Menlo, monospace;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  color: #94A3B8;
  margin-bottom: 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.mono {
  font-family: "SF Mono", "JetBrains Mono", Menlo, monospace;
}
.policy-code {
  font-family: "SF Mono", "JetBrains Mono", Menlo, monospace;
  font-size: 11.4px;
  line-height: 1.56;
  background: #080C14;
  border: 1px solid #1D2A3F;
  border-radius: 8px;
  padding: 14px 15px;
  color: #CBD5E1;
  white-space: pre;
}
.kw { color: #38BDF8; font-weight: 600; }
.fn { color: #34D399; }
.str { color: #FBBF24; }
.cm { color: #64748B; }
.scope-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
.scope-table th {
  text-align: left;
  font-family: "SF Mono", monospace;
  font-size: 11px;
  color: #64748B;
  text-transform: uppercase;
  padding: 7px 8px;
  border-bottom: 1px solid #1E293B;
}
.scope-table td {
  padding: 9px 8px;
  border-bottom: 1px solid #162033;
  color: #E2E8F0;
}
.pill {
  font-family: "SF Mono", monospace;
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 4px;
  font-weight: 600;
}
.pill-ro { background: rgba(56,189,248,0.14); color: #38BDF8; border: 1px solid rgba(56,189,248,0.35); }
.pill-rw { background: rgba(245,158,11,0.14); color: #FBBF24; border: 1px solid rgba(245,158,11,0.35); }
.footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-top: 14px;
  border-top: 1px solid #1E293B;
  font-family: "SF Mono", "JetBrains Mono", Menlo, monospace;
  font-size: 12px;
  color: #64748B;
}
</style></head><body>
<div class="canvas">
  <div class="header">
    <div>
      <div class="eyebrow">SYSTEM ARCHITECTURE &amp; TENANT ISOLATION BLUEPRINT</div>
      <h1>MCP-RAG-Guard: Permission-Scoped MCP &amp; pgvector RLS</h1>
      <div class="subtitle">Multi-tenant FastAPI control plane enforcing RBAC tool scopes, Pydantic v2 schemas, token caps, DLQ retries, and forced Postgres RLS</div>
    </div>
    <div class="badges">
      <span class="badge cyan">Python 3.12 / FastAPI</span>
      <span class="badge green">PostgreSQL 16 + pgvector</span>
      <span class="badge amber">FORCE ROW LEVEL SECURITY</span>
    </div>
  </div>

  <div class="grid-main">
    <div class="diagram-wrap">
      <svg viewBox="0 0 1048 900" width="1048" height="900" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="arr-cyan" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38BDF8"/>
          </marker>
          <marker id="arr-green" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#34D399"/>
          </marker>
          <marker id="arr-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#FBBF24"/>
          </marker>
        </defs>

        <!-- Layer 1: Tenant Callers -->
        <rect x="16" y="16" width="1016" height="122" rx="10" fill="#101827" stroke="#24344D" stroke-width="1.5"/>
        <text x="34" y="44" fill="#94A3B8" font-family="SF Mono, Menlo, monospace" font-size="12" font-weight="700" letter-spacing="1">1. MULTI-TENANT CALLERS &amp; IDENTITY HEADERS (X-Tenant-ID, X-Actor-Role, X-Request-ID)</text>

        <rect x="34" y="62" width="305" height="58" rx="8" fill="#132136" stroke="#38BDF8" stroke-width="1.2"/>
        <text x="48" y="86" fill="#F8FAFC" font-size="14" font-weight="700">acme-fin (Treasury / Payments)</text>
        <text x="48" y="106" fill="#38BDF8" font-family="SF Mono, monospace" font-size="10.5">scope: write_scoped | 250K tok/day | 60 rpm</text>

        <rect x="372" y="62" width="305" height="58" rx="8" fill="#132136" stroke="#34D399" stroke-width="1.2"/>
        <text x="386" y="86" fill="#F8FAFC" font-size="14" font-weight="700">medcore-rx (Clinical / HIPAA)</text>
        <text x="386" y="106" fill="#34D399" font-family="SF Mono, monospace" font-size="10.5">scope: read_only | 100K tok/day | 45 rpm</text>

        <rect x="710" y="62" width="305" height="58" rx="8" fill="#132136" stroke="#818CF8" stroke-width="1.2"/>
        <text x="724" y="86" fill="#F8FAFC" font-size="14" font-weight="700">helios-ops (Cloud Infra)</text>
        <text x="724" y="106" fill="#A5B4FC" font-family="SF Mono, monospace" font-size="10.5">scope: write_scoped | 180K tok/day | 30 rpm</text>

        <!-- Down arrows from Callers to Gateway -->
        <line x1="186" y1="138" x2="186" y2="176" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)"/>
        <line x1="524" y1="138" x2="524" y2="176" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)"/>
        <line x1="862" y1="138" x2="862" y2="176" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)"/>

        <!-- Layer 2: FastAPI Guardrail & MCP Control Plane -->
        <rect x="16" y="180" width="1016" height="258" rx="10" fill="#0F1929" stroke="#2B4263" stroke-width="1.5"/>
        <text x="34" y="208" fill="#38BDF8" font-family="SF Mono, Menlo, monospace" font-size="12" font-weight="700" letter-spacing="1">2. FASTAPI CONTROL PLANE &amp; PERMISSION-SCOPED MCP GUARDRAILS (app/main.py, app/mcp_server.py)</text>

        <!-- 4 sequential security gates -->
        <rect x="34" y="228" width="222" height="118" rx="8" fill="#142238" stroke="#38BDF8" stroke-width="1.2"/>
        <text x="48" y="254" fill="#38BDF8" font-family="SF Mono, monospace" font-size="11.5" font-weight="700">GATE A: RBAC SCOPE</text>
        <text x="48" y="278" fill="#F8FAFC" font-size="13.5" font-weight="600">Effective Permission</text>
        <text x="48" y="300" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11.5">min(tenant, actor_role)</text>
        <text x="48" y="326" fill="#FB7185" font-family="SF Mono, monospace" font-size="11">Deny -&gt; HTTP 403 + Audit</text>

        <line x1="256" y1="287" x2="284" y2="287" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)"/>

        <rect x="288" y="228" width="222" height="118" rx="8" fill="#142238" stroke="#818CF8" stroke-width="1.2"/>
        <text x="302" y="254" fill="#A5B4FC" font-family="SF Mono, monospace" font-size="11.5" font-weight="700">GATE B: RATE LIMIT</text>
        <text x="302" y="278" fill="#F8FAFC" font-size="13.5" font-weight="600">60s Sliding Window</text>
        <text x="302" y="300" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11.5">per-tenant RPM bucket</text>
        <text x="302" y="326" fill="#FBBF24" font-family="SF Mono, monospace" font-size="11">Burst -&gt; HTTP 429 Retry</text>

        <line x1="510" y1="287" x2="538" y2="287" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)"/>

        <rect x="542" y="228" width="222" height="118" rx="8" fill="#142238" stroke="#34D399" stroke-width="1.2"/>
        <text x="556" y="254" fill="#34D399" font-family="SF Mono, monospace" font-size="11.5" font-weight="700">GATE C: SCHEMA</text>
        <text x="556" y="278" fill="#F8FAFC" font-size="13.5" font-weight="600">Pydantic v2 Validation</text>
        <text x="556" y="300" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11.5">extra="forbid" + regex</text>
        <text x="556" y="326" fill="#FB7185" font-family="SF Mono, monospace" font-size="11">Invalid -&gt; HTTP 422</text>

        <line x1="764" y1="287" x2="792" y2="287" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr-cyan)"/>

        <rect x="796" y="228" width="218" height="118" rx="8" fill="#142238" stroke="#FBBF24" stroke-width="1.2"/>
        <text x="810" y="254" fill="#FBBF24" font-family="SF Mono, monospace" font-size="11.5" font-weight="700">GATE D: TOKEN CAP</text>
        <text x="810" y="278" fill="#F8FAFC" font-size="13.5" font-weight="600">Daily Budget Guard</text>
        <text x="810" y="300" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11.5">Prompt cache + ledger</text>
        <text x="810" y="326" fill="#FB7185" font-family="SF Mono, monospace" font-size="11">Over cap -&gt; HTTP 402</text>

        <!-- Sub-bar inside Control Plane: Endpoints -->
        <rect x="34" y="366" width="980" height="52" rx="8" fill="#0B1320" stroke="#1E2D45" stroke-width="1"/>
        <text x="52" y="397" fill="#CBD5E1" font-family="SF Mono, monospace" font-size="12.2">
          GET / (Playground) | GET /docs | POST /v1/rag/query | POST /v1/mcp/tools/call | POST /v1/mcp/dlq/{id}/replay | GET /v1/telemetry
        </text>

        <!-- Branch arrows down to RAG Engine and DLQ / Telemetry -->
        <line x1="280" y1="438" x2="280" y2="480" stroke="#34D399" stroke-width="2" marker-end="url(#arr-green)"/>
        <line x1="768" y1="438" x2="768" y2="480" stroke="#FBBF24" stroke-width="2" marker-end="url(#arr-amber)"/>

        <!-- Layer 3 Left: Hybrid RAG Engine -->
        <rect x="16" y="484" width="530" height="166" rx="10" fill="#0F1D23" stroke="#1F4D46" stroke-width="1.5"/>
        <text x="34" y="512" fill="#34D399" font-family="SF Mono, monospace" font-size="12" font-weight="700" letter-spacing="1">3A. HYBRID RAG &amp; CITATION VERIFIER (app/rag_engine.py)</text>

        <rect x="34" y="530" width="152" height="100" rx="7" fill="#0A141A" stroke="#245B52"/>
        <text x="46" y="556" fill="#E2E8F0" font-size="13" font-weight="700">BM25 + Vector</text>
        <text x="46" y="578" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">tsvector GIN +</text>
        <text x="46" y="595" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">HNSW 1536-dim</text>
        <text x="46" y="616" fill="#34D399" font-family="SF Mono, monospace" font-size="11">RRF k=60</text>

        <line x1="186" y1="580" x2="206" y2="580" stroke="#34D399" stroke-width="1.8" marker-end="url(#arr-green)"/>

        <rect x="210" y="530" width="154" height="100" rx="7" fill="#0A141A" stroke="#245B52"/>
        <text x="222" y="556" fill="#E2E8F0" font-size="13" font-weight="700">Grounding Gate</text>
        <text x="222" y="578" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">Overlap + score</text>
        <text x="222" y="595" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">Inline [doc:chk]</text>
        <text x="222" y="616" fill="#FB7185" font-family="SF Mono, monospace" font-size="11">Fail -&gt; Refuse</text>

        <line x1="364" y1="580" x2="384" y2="580" stroke="#34D399" stroke-width="1.8" marker-end="url(#arr-green)"/>

        <rect x="388" y="530" width="140" height="100" rx="7" fill="#0A141A" stroke="#245B52"/>
        <text x="400" y="556" fill="#E2E8F0" font-size="13" font-weight="700">LLM Adapter</text>
        <text x="400" y="578" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">Local CI gate or</text>
        <text x="400" y="595" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">OpenAI / Claude</text>
        <text x="400" y="616" fill="#38BDF8" font-family="SF Mono, monospace" font-size="11">Prefix cache</text>

        <!-- Layer 3 Right: DLQ + Structured Telemetry -->
        <rect x="564" y="484" width="468" height="166" rx="10" fill="#1B1622" stroke="#4B3B2A" stroke-width="1.5"/>
        <text x="582" y="512" fill="#FBBF24" font-family="SF Mono, monospace" font-size="11.5" font-weight="700" letter-spacing="0.8">3B. RELIABILITY, DLQ &amp; TELEMETRY (app/telemetry.py)</text>

        <rect x="582" y="530" width="210" height="100" rx="7" fill="#12101A" stroke="#664C29"/>
        <text x="594" y="556" fill="#F8FAFC" font-size="13" font-weight="700">Dead-Letter Queue</text>
        <text x="594" y="578" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">HTTP 503 -&gt; 202 DLQ</text>
        <text x="594" y="595" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">Exp. backoff (max 3)</text>
        <text x="594" y="616" fill="#FBBF24" font-family="SF Mono, monospace" font-size="11">Tenant-scoped replay</text>

        <rect x="806" y="530" width="208" height="100" rx="7" fill="#12101A" stroke="#314166"/>
        <text x="818" y="556" fill="#F8FAFC" font-size="13" font-weight="700">JSON Telemetry</text>
        <text x="818" y="578" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">request_id, latency_ms</text>
        <text x="818" y="595" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">tokens_in/out, cost_usd</text>
        <text x="818" y="616" fill="#38BDF8" font-family="SF Mono, monospace" font-size="11">cache_hit, audit trail</text>

        <!-- Down arrows to Postgres RLS -->
        <line x1="280" y1="650" x2="280" y2="694" stroke="#34D399" stroke-width="2" marker-end="url(#arr-green)"/>
        <line x1="768" y1="650" x2="768" y2="694" stroke="#FBBF24" stroke-width="2" marker-end="url(#arr-amber)"/>

        <!-- Layer 4: PostgreSQL 16 + pgvector RLS -->
        <rect x="16" y="698" width="1016" height="186" rx="10" fill="#0B1322" stroke="#38BDF8" stroke-width="1.8"/>
        <text x="34" y="726" fill="#38BDF8" font-family="SF Mono, monospace" font-size="12.2" font-weight="700" letter-spacing="0.9">4. POSTGRESQL 16 + PGVECTOR STORAGE LAYER (SET LOCAL app.current_tenant_id = $1 | FORCE ROW LEVEL SECURITY)</text>

        <rect x="34" y="746" width="184" height="118" rx="7" fill="#101B30" stroke="#263B5E"/>
        <text x="46" y="772" fill="#F8FAFC" font-family="SF Mono, monospace" font-size="13" font-weight="700">tenants</text>
        <text x="46" y="794" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">role_scope</text>
        <text x="46" y="812" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">daily_token_budget</text>
        <text x="46" y="830" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">rate_limit_rpm</text>
        <text x="46" y="852" fill="#34D399" font-family="SF Mono, monospace" font-size="10.5">RLS POLICY ACTIVE</text>

        <rect x="232" y="746" width="214" height="118" rx="7" fill="#101B30" stroke="#34D399"/>
        <text x="244" y="772" fill="#F8FAFC" font-family="SF Mono, monospace" font-size="13" font-weight="700">documents</text>
        <text x="244" y="794" fill="#38BDF8" font-family="SF Mono, monospace" font-size="11">embedding vector(1536)</text>
        <text x="244" y="812" fill="#38BDF8" font-family="SF Mono, monospace" font-size="11">content_tsv (GIN index)</text>
        <text x="244" y="830" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">HNSW m=16 ef=64</text>
        <text x="244" y="852" fill="#34D399" font-family="SF Mono, monospace" font-size="10.5">RLS POLICY ACTIVE</text>

        <rect x="460" y="746" width="184" height="118" rx="7" fill="#101B30" stroke="#263B5E"/>
        <text x="472" y="772" fill="#F8FAFC" font-family="SF Mono, monospace" font-size="13" font-weight="700">tool_audit_logs</text>
        <text x="472" y="794" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">actor_role, tool_name</text>
        <text x="472" y="812" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">arguments_hash</text>
        <text x="472" y="830" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">status, denial_reason</text>
        <text x="472" y="852" fill="#34D399" font-family="SF Mono, monospace" font-size="10.5">RLS POLICY ACTIVE</text>

        <rect x="658" y="746" width="176" height="118" rx="7" fill="#101B30" stroke="#664C29"/>
        <text x="670" y="772" fill="#F8FAFC" font-family="SF Mono, monospace" font-size="13" font-weight="700">dead_letter_queue</text>
        <text x="670" y="794" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">payload JSONB</text>
        <text x="670" y="812" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">retry_count / max</text>
        <text x="670" y="830" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">next_retry_at</text>
        <text x="670" y="852" fill="#34D399" font-family="SF Mono, monospace" font-size="10.5">RLS POLICY ACTIVE</text>

        <rect x="848" y="746" width="166" height="118" rx="7" fill="#101B30" stroke="#263B5E"/>
        <text x="860" y="772" fill="#F8FAFC" font-family="SF Mono, monospace" font-size="13" font-weight="700">token_usage_ledger</text>
        <text x="860" y="794" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">tokens_in / out</text>
        <text x="860" y="812" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">cached_tokens_in</text>
        <text x="860" y="830" fill="#94A3B8" font-family="SF Mono, monospace" font-size="11">cost_usd NUMERIC</text>
        <text x="860" y="852" fill="#34D399" font-family="SF Mono, monospace" font-size="10.5">RLS POLICY ACTIVE</text>
      </svg>
    </div>

    <div class="side-col">
      <div class="card">
        <div class="card-title"><span>MCP Tool Permission Matrix</span><span class="badge cyan">6 Tools</span></div>
        <table class="scope-table">
          <thead><tr><th>Tool Name</th><th>Scope</th><th>Est. Tok</th></tr></thead>
          <tbody>
            <tr><td class="mono">rag.search_docs</td><td><span class="pill pill-ro">read_only</span></td><td class="mono">320</td></tr>
            <tr><td class="mono">rag.answer_grounded</td><td><span class="pill pill-ro">read_only</span></td><td class="mono">1,650</td></tr>
            <tr><td class="mono">tenant.get_usage</td><td><span class="pill pill-ro">read_only</span></td><td class="mono">120</td></tr>
            <tr><td class="mono">docs.upsert_chunk</td><td><span class="pill pill-rw">write_scoped</span></td><td class="mono">480</td></tr>
            <tr><td class="mono">tickets.create_escalation</td><td><span class="pill pill-rw">write_scoped</span></td><td class="mono">260</td></tr>
            <tr><td class="mono">dlq.replay_job</td><td><span class="pill pill-rw">write_scoped</span></td><td class="mono">200</td></tr>
          </tbody>
        </table>
      </div>

      <div class="card" style="flex:1; display:flex; flex-direction:column;">
        <div class="card-title"><span>sql/001_schema_rls.sql</span><span class="badge green">Enforced</span></div>
        <div class="policy-code" style="flex:1;"><span class="cm">-- Zero rows visible if session tenant unset</span>
<span class="kw">CREATE OR REPLACE FUNCTION</span> <span class="fn">current_app_tenant_id</span>()
<span class="kw">RETURNS</span> TEXT <span class="kw">LANGUAGE</span> SQL STABLE <span class="kw">AS</span> $$
  <span class="kw">SELECT</span> NULLIF(
    current_setting(<span class="str">'app.current_tenant_id'</span>, true),
    <span class="str">''</span>
  );
$$;

<span class="kw">ALTER TABLE</span> documents <span class="kw">ENABLE ROW LEVEL SECURITY</span>;
<span class="kw">ALTER TABLE</span> documents <span class="kw">FORCE ROW LEVEL SECURITY</span>;

<span class="kw">CREATE POLICY</span> documents_isolation_policy
  <span class="kw">ON</span> documents
  <span class="kw">USING</span> (tenant_id = <span class="fn">current_app_tenant_id</span>())
  <span class="kw">WITH CHECK</span> (tenant_id = <span class="fn">current_app_tenant_id</span>());

<span class="cm">-- Least-privilege non-superuser DB role</span>
<span class="kw">GRANT</span> SELECT, INSERT, UPDATE, DELETE
  <span class="kw">ON</span> tenants, documents, tool_audit_logs,
     dead_letter_queue, token_usage_ledger
  <span class="kw">TO</span> mcp_app_role;</div>
      </div>
    </div>
  </div>

  <div class="footer">
    <span>FILES: sql/001_schema_rls.sql | app/main.py | app/mcp_server.py | app/rag_engine.py | app/storage.py</span>
    <span>RUNTIME MODES: LOCAL DETERMINISTIC CI GATE OR LIVE POSTGRES/PGVECTOR + LLM API</span>
  </div>
</div>
</body></html>"""


def main() -> int:
    assert "\u2014" not in BLUEPRINT_HTML, "Em-dash found in blueprint HTML"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_png = OUT_DIR / "01_architecture_rbac_mcp.png"
    tmp_html = OUT_DIR / "01_architecture_rbac_mcp.html"
    tmp_html.write_text(BLUEPRINT_HTML, encoding="utf-8")

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--window-size=1600,1200",
        f"--screenshot={out_png}",
        f"file://{tmp_html}",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    tmp_html.unlink(missing_ok=True)

    with Image.open(out_png) as img:
        if img.size != (1600, 1200):
            img.resize((1600, 1200), Image.Resampling.LANCZOS).save(out_png)
        print(f"Rendered {out_png} -> {img.size[0]}x{img.size[1]} ({out_png.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
