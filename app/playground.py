"""Minimal interactive developer playground served at GET / by FastAPI."""

from __future__ import annotations

PLAYGROUND_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MCP-RAG-Guard | Live Query &amp; RLS Playground</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0B101B;
      color: #E2E8F0;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
      line-height: 1.5;
      min-height: 100vh;
    }
    .wrap {
      max-width: 1320px;
      margin: 0 auto;
      padding: 24px 28px 40px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 18px;
      border-bottom: 1px solid #1E293B;
      margin-bottom: 22px;
      gap: 16px;
      flex-wrap: wrap;
    }
    .brand h1 {
      font-size: 21px;
      font-weight: 700;
      letter-spacing: -0.3px;
      color: #F8FAFC;
    }
    .brand p {
      font-size: 13px;
      color: #94A3B8;
      margin-top: 2px;
    }
    .nav-links {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .pill {
      font-family: "SF Mono", Menlo, monospace;
      font-size: 12px;
      padding: 5px 10px;
      border-radius: 6px;
      border: 1px solid #26354D;
      background: #111827;
      color: #CBD5E1;
      text-decoration: none;
    }
    .pill.link:hover { border-color: #38BDF8; color: #38BDF8; }
    .pill.green { border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.12); color: #34D399; }
    .pill.amber { border-color: rgba(245,158,11,0.45); background: rgba(245,158,11,0.12); color: #FBBF24; }
    .pill.red { border-color: rgba(244,63,94,0.45); background: rgba(244,63,94,0.12); color: #FB7185; }
    .pill.cyan { border-color: rgba(56,189,248,0.45); background: rgba(56,189,248,0.12); color: #38BDF8; }
    .grid {
      display: grid;
      grid-template-columns: 440px 1fr;
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 960px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: #101726;
      border: 1px solid #1E2C43;
      border-radius: 10px;
      padding: 18px 20px;
    }
    .card h2 {
      font-family: "SF Mono", Menlo, monospace;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.9px;
      color: #94A3B8;
      margin-bottom: 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    label {
      display: block;
      font-size: 12.5px;
      font-weight: 600;
      color: #CBD5E1;
      margin-bottom: 6px;
    }
    select, textarea, input[type="number"] {
      width: 100%;
      background: #090E18;
      border: 1px solid #26354D;
      border-radius: 7px;
      color: #F8FAFC;
      padding: 10px 12px;
      font-size: 13.5px;
      font-family: inherit;
      margin-bottom: 14px;
    }
    select:focus, textarea:focus, input:focus {
      outline: none;
      border-color: #38BDF8;
    }
    textarea { min-height: 92px; resize: vertical; }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      align-items: center;
    }
    .check-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: #CBD5E1;
      margin-bottom: 14px;
      padding-top: 12px;
    }
    .btn {
      width: 100%;
      padding: 11px 14px;
      border-radius: 7px;
      border: none;
      background: #0284C7;
      color: #F8FAFC;
      font-size: 13.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn:hover { background: #0369A1; }
    .btn:disabled { opacity: 0.6; cursor: wait; }
    .presets {
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid #1E293B;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .presets-title {
      font-family: "SF Mono", Menlo, monospace;
      font-size: 11px;
      color: #64748B;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      margin-bottom: 2px;
    }
    .preset-btn {
      text-align: left;
      background: #0B1220;
      border: 1px solid #1E2D45;
      color: #CBD5E1;
      border-radius: 7px;
      padding: 8px 11px;
      font-size: 12.5px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .preset-btn:hover { border-color: #38BDF8; color: #F8FAFC; }
    .preset-tag {
      font-family: "SF Mono", Menlo, monospace;
      font-size: 10.5px;
      color: #38BDF8;
      white-space: nowrap;
    }
    .preset-tag.warn { color: #FB7185; }
    .stack {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .meta-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }
    .answer-box {
      background: #090E18;
      border: 1px solid #1E2D45;
      border-left: 3px solid #38BDF8;
      border-radius: 7px;
      padding: 13px 15px;
      font-size: 14px;
      color: #F1F5F9;
      line-height: 1.55;
    }
    .answer-box.ok { border-left-color: #10B981; }
    .answer-box.blocked { border-left-color: #F43F5E; background: rgba(244,63,94,0.06); }
    .cit {
      font-family: "SF Mono", Menlo, monospace;
      font-size: 12px;
      font-weight: 700;
      color: #34D399;
      background: rgba(16,185,129,0.14);
      padding: 1px 5px;
      border-radius: 4px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
      margin-top: 6px;
    }
    th {
      text-align: left;
      font-family: "SF Mono", Menlo, monospace;
      font-size: 11px;
      color: #64748B;
      text-transform: uppercase;
      padding: 7px 8px;
      border-bottom: 1px solid #1E293B;
    }
    td {
      padding: 8px;
      border-bottom: 1px solid #152033;
      color: #CBD5E1;
      vertical-align: top;
    }
    .mono { font-family: "SF Mono", Menlo, monospace; }
    pre {
      background: #070B12;
      border: 1px solid #1D2A3F;
      border-radius: 7px;
      padding: 14px;
      overflow-x: auto;
      font-family: "SF Mono", Menlo, monospace;
      font-size: 12px;
      line-height: 1.48;
      color: #CBD5E1;
      max-height: 360px;
    }
    .note {
      font-size: 12px;
      color: #64748B;
      margin-top: 10px;
      font-family: "SF Mono", Menlo, monospace;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="brand">
        <h1>MCP-RAG-Guard Playground</h1>
        <p>Live multi-tenant hybrid RAG (BM25 + vector RRF k=60), inline citation verification, and RLS/RBAC enforcement</p>
      </div>
      <div class="nav-links">
        <span id="health-pill" class="pill cyan">Checking /health...</span>
        <a class="pill link" href="/docs" target="_blank" rel="noopener">Swagger UI (/docs)</a>
        <a class="pill link" href="/v1/telemetry?tenant_id=acme-fin" target="_blank" rel="noopener">Telemetry JSON</a>
      </div>
    </header>

    <div class="grid">
      <section class="card">
        <h2><span>Query Request</span><span class="mono">POST /v1/rag/query</span></h2>
        <form id="query-form">
          <label for="tenant">X-Tenant-ID (RLS Partition)</label>
          <select id="tenant" name="tenant">
            <option value="acme-fin">acme-fin (Treasury / Payments | write_scoped)</option>
            <option value="medcore-rx">medcore-rx (Clinical / HIPAA | read_only)</option>
            <option value="helios-ops">helios-ops (Cloud Infra | write_scoped)</option>
          </select>

          <label for="query">Query</label>
          <textarea id="query" name="query" required>What approvals are required for outgoing wire transfers above $50,000 and $250,000?</textarea>

          <div class="row">
            <div>
              <label for="top-k">top_k</label>
              <input id="top-k" name="top_k" type="number" min="1" max="10" value="5" />
            </div>
            <label class="check-row">
              <input id="use-cache" type="checkbox" checked />
              <span>Enable prompt cache</span>
            </label>
          </div>

          <button id="run-btn" class="btn" type="submit">Execute POST /v1/rag/query</button>
        </form>

        <div class="presets">
          <div class="presets-title">Verification Presets (Executes Live API Calls)</div>
          <button type="button" class="preset-btn" data-preset="acme-wire">
            <span>acme-fin: Wire transfer dual-control &amp; CFO limits</span>
            <span class="preset-tag">GROUNDED</span>
          </button>
          <button type="button" class="preset-btn" data-preset="med-vaccine">
            <span>medcore-rx: Refrigerated vaccine storage thresholds</span>
            <span class="preset-tag">GROUNDED</span>
          </button>
          <button type="button" class="preset-btn" data-preset="rls-block">
            <span>acme-fin probing medcore-rx vaccine SOP</span>
            <span class="preset-tag warn">RLS REFUSAL</span>
          </button>
          <button type="button" class="preset-btn" data-preset="ungrounded">
            <span>helios-ops: 2029 Antarctica quantum GPU spot price</span>
            <span class="preset-tag warn">REFUSAL</span>
          </button>
          <button type="button" class="preset-btn" data-preset="rbac-deny">
            <span>MCP call: read_only actor calling docs.upsert_chunk</span>
            <span class="preset-tag warn">HTTP 403 RBAC</span>
          </button>
        </div>
        <div class="note">
          Local mode runs deterministic CI policy &amp; retrieval checks (~0.6 ms overhead). Live PostgreSQL + LLM API mode runs via .env / docker compose.
        </div>
      </section>

      <div class="stack">
        <section class="card">
          <h2><span>Grounded Output &amp; Guardrail Status</span><span id="endpoint-badge" class="mono">POST /v1/rag/query</span></h2>
          <div id="meta-bar" class="meta-bar">
            <span class="pill">Ready</span>
          </div>
          <div id="answer-box" class="answer-box">
            Run a query or choose a preset on the left to inspect live hybrid retrieval, inline [doc_id:chunk] citations, and cross-tenant RLS blocks.
          </div>
        </section>

        <section class="card" id="chunks-card">
          <h2><span>Retrieved Tenant Chunks (RLS-Filtered, RRF k=60)</span><span id="chunk-count" class="mono">0 chunks</span></h2>
          <table>
            <thead>
              <tr>
                <th>Citation</th>
                <th>Document Title</th>
                <th>BM25</th>
                <th>Vector</th>
                <th>RRF</th>
              </tr>
            </thead>
            <tbody id="chunks-body">
              <tr><td colspan="5" style="color:#64748B;">No chunks retrieved yet.</td></tr>
            </tbody>
          </table>
        </section>

        <section class="card">
          <h2><span>Raw JSON Response</span><span id="http-code" class="mono">HTTP -</span></h2>
          <pre id="raw-json">{}</pre>
        </section>
      </div>
    </div>
  </div>

  <script>
    const tenantEl = document.getElementById("tenant");
    const queryEl = document.getElementById("query");
    const topKEl = document.getElementById("top-k");
    const cacheEl = document.getElementById("use-cache");
    const runBtn = document.getElementById("run-btn");
    const metaBar = document.getElementById("meta-bar");
    const answerBox = document.getElementById("answer-box");
    const chunksBody = document.getElementById("chunks-body");
    const chunkCount = document.getElementById("chunk-count");
    const rawJson = document.getElementById("raw-json");
    const httpCode = document.getElementById("http-code");
    const endpointBadge = document.getElementById("endpoint-badge");
    const healthPill = document.getElementById("health-pill");

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function formatAnswerWithCitations(text) {
      return escapeHtml(text).replace(/\\[([A-Z0-9-]+:\\d+)\\]/g, '<span class="cit">[$1]</span>');
    }

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        healthPill.textContent = "backend: " + data.storage_backend + " | llm: " + data.llm_provider + " | rls: " + data.rls_enforced;
        healthPill.className = "pill green";
      } catch (err) {
        healthPill.textContent = "health check failed";
        healthPill.className = "pill red";
      }
    }

    async function runRagQuery() {
      runBtn.disabled = true;
      endpointBadge.textContent = "POST /v1/rag/query";
      try {
        const tenant = tenantEl.value;
        const resp = await fetch("/v1/rag/query", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Tenant-ID": tenant
          },
          body: JSON.stringify({
            query: queryEl.value.trim(),
            top_k: Number(topKEl.value || 5),
            use_prompt_cache: cacheEl.checked
          })
        });
        const data = await resp.json();
        httpCode.textContent = "HTTP " + resp.status;
        rawJson.textContent = JSON.stringify(data, null, 2);

        const statusClass = data.status === "grounded" ? "green" : (data.status === "insufficient_evidence" ? "amber" : "red");
        const t = data.telemetry || {};
        metaBar.innerHTML = [
          '<span class="pill ' + statusClass + '">status: ' + escapeHtml(data.status || "error") + '</span>',
          '<span class="pill cyan">tenant: ' + escapeHtml(data.tenant_id || tenant) + '</span>',
          '<span class="pill">req: ' + escapeHtml(data.request_id || "-") + '</span>',
          '<span class="pill">latency: ' + (t.latency_ms ?? "-") + ' ms</span>',
          '<span class="pill">tokens: ' + (t.tokens_in ?? 0) + ' in / ' + (t.tokens_out ?? 0) + ' out</span>',
          '<span class="pill">cache_hit: ' + String(Boolean(t.cache_hit)) + '</span>',
          '<span class="pill">modeled_cost: $' + (t.cost_usd ?? 0) + '</span>'
        ].join("");

        answerBox.className = "answer-box " + (data.status === "grounded" ? "ok" : "blocked");
        if (data.status === "grounded") {
          answerBox.innerHTML = formatAnswerWithCitations(data.answer || "");
        } else {
          answerBox.innerHTML = "<strong>Refusal / Guardrail Triggered (" + escapeHtml(data.refusal_reason || data.status) + "):</strong><br>" + escapeHtml(data.answer || data.detail || "");
        }

        const chunks = Array.isArray(data.retrieved_chunks) ? data.retrieved_chunks : [];
        chunkCount.textContent = chunks.length + " chunks (" + tenant + " RLS scope)";
        if (chunks.length === 0) {
          chunksBody.innerHTML = '<tr><td colspan="5" style="color:#64748B;">No chunks returned.</td></tr>';
        } else {
          chunksBody.innerHTML = chunks.map(function (c) {
            return '<tr>' +
              '<td class="mono"><span class="cit">' + escapeHtml(c.citation) + '</span></td>' +
              '<td>' + escapeHtml(c.title) + '</td>' +
              '<td class="mono">' + Number(c.bm25_score).toFixed(3) + ' (' + (c.bm25_rank ? "#" + c.bm25_rank : "n/a") + ')</td>' +
              '<td class="mono">' + Number(c.vector_score).toFixed(3) + ' (' + (c.vector_rank ? "#" + c.vector_rank : "n/a") + ')</td>' +
              '<td class="mono">' + Number(c.rrf_score).toFixed(5) + '</td>' +
            '</tr>';
          }).join("");
        }
      } finally {
        runBtn.disabled = false;
      }
    }

    async function runRbacDenyPreset() {
      endpointBadge.textContent = "POST /v1/mcp/tools/call";
      const resp = await fetch("/v1/mcp/tools/call", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-ID": "acme-fin",
          "X-Actor-Role": "read_only"
        },
        body: JSON.stringify({
          tool_name: "docs.upsert_chunk",
          arguments: {
            doc_id: "FIN-TEST-99",
            chunk_index: 0,
            title: "Unauthorized Draft",
            source_uri: "s3://acme-fin/draft.md",
            content: "Write attempt from read_only actor token."
          }
        })
      });
      const data = await resp.json();
      httpCode.textContent = "HTTP " + resp.status;
      rawJson.textContent = JSON.stringify(data, null, 2);
      metaBar.innerHTML = [
        '<span class="pill red">status: ' + escapeHtml(data.status) + '</span>',
        '<span class="pill cyan">tenant: ' + escapeHtml(data.tenant_id) + '</span>',
        '<span class="pill">actor_role: ' + escapeHtml(data.actor_role) + '</span>',
        '<span class="pill">tool: ' + escapeHtml(data.tool_name) + '</span>'
      ].join("");
      answerBox.className = "answer-box blocked";
      answerBox.innerHTML = "<strong>MCP RBAC Enforcement (HTTP " + resp.status + "):</strong><br>" + escapeHtml(data.error || "");
      chunkCount.textContent = "MCP tool call (no RAG retrieval)";
      chunksBody.innerHTML = '<tr><td colspan="5" style="color:#64748B;">Blocked at RBAC Gate A before tool execution. Immutable audit log recorded.</td></tr>';
    }

    document.getElementById("query-form").addEventListener("submit", function (ev) {
      ev.preventDefault();
      runRagQuery();
    });

    document.querySelectorAll(".preset-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const mode = btn.getAttribute("data-preset");
        if (mode === "acme-wire") {
          tenantEl.value = "acme-fin";
          queryEl.value = "What approvals are required for outgoing wire transfers above $50,000 and $250,000?";
          runRagQuery();
        } else if (mode === "med-vaccine") {
          tenantEl.value = "medcore-rx";
          queryEl.value = "What temperature range applies to refrigerated vaccine units and when does SMS escalation fire?";
          runRagQuery();
        } else if (mode === "rls-block") {
          tenantEl.value = "acme-fin";
          queryEl.value = "What temperature range applies to refrigerated vaccine units and when does SMS escalation fire?";
          runRagQuery();
        } else if (mode === "ungrounded") {
          tenantEl.value = "helios-ops";
          queryEl.value = "What is the hourly spot price for Helios bare-metal quantum GPU clusters in Antarctica?";
          runRagQuery();
        } else if (mode === "rbac-deny") {
          runRbacDenyPreset();
        }
      });
    });

    loadHealth();
  </script>
</body>
</html>
"""
