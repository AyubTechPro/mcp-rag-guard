"""Realistic multi-tenant enterprise corpus for local testing, demos, and evals."""

from __future__ import annotations

from app.models import DocumentChunk, TenantConfig


def get_seed_tenants() -> list[TenantConfig]:
    """Return initial multi-tenant configurations with distinct RBAC scopes and budgets."""
    return [
        TenantConfig(
            tenant_id="acme-fin",
            name="Acme Financial Services",
            role_scope="write_scoped",
            daily_token_budget=250_000,
            rate_limit_rpm=60,
            prompt_cache_enabled=True,
        ),
        TenantConfig(
            tenant_id="medcore-rx",
            name="MedCore Clinical Systems",
            role_scope="read_only",
            daily_token_budget=100_000,
            rate_limit_rpm=45,
            prompt_cache_enabled=True,
        ),
        TenantConfig(
            tenant_id="helios-ops",
            name="Helios Cloud Infrastructure",
            role_scope="write_scoped",
            daily_token_budget=180_000,
            rate_limit_rpm=30,
            prompt_cache_enabled=True,
        ),
    ]


def get_seed_documents() -> list[DocumentChunk]:
    """Return tenant-isolated enterprise documents (without embeddings yet)."""
    return [
        # --- Tenant 1: acme-fin ---
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-POL-01",
            chunk_index=0,
            title="Wire Transfer Authorization Policy",
            source_uri="s3://acme-fin-policies/wire-transfer-v4.md",
            content=(
                "Outgoing domestic and international wire transfers above $50,000 USD require "
                "dual-control approval from a Treasury Manager and a Risk Officer. Transfers "
                "exceeding $250,000 USD require written CFO sign-off plus automated OFAC sanctions "
                "screening completed within 15 minutes prior to settlement release."
            ),
            metadata={"department": "treasury", "classification": "confidential"},
        ),
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-POL-01",
            chunk_index=1,
            title="Same-Day ACH Settlement Cutoffs",
            source_uri="s3://acme-fin-policies/wire-transfer-v4.md",
            content=(
                "Same-Day ACH origination batches must be submitted before 4:30 PM ET on business "
                "days. Individual Same-Day ACH transactions are capped at $100,000 USD per entry, "
                "and rejected ACH returns with code R01 trigger automated ledger holds."
            ),
            metadata={"department": "treasury", "classification": "confidential"},
        ),
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-SEC-02",
            chunk_index=0,
            title="PCI-DSS 4.0 Cardholder Encryption Standard",
            source_uri="s3://acme-fin-security/pci-dss-4.md",
            content=(
                "All cardholder data at rest must be encrypted with AES-256-GCM using AWS KMS "
                "customer-managed keys rotated automatically every 90 days. All external and "
                "east-west payment service traffic must enforce TLS 1.3 with mutual authentication."
            ),
            metadata={"department": "security", "compliance": "PCI-DSS-4.0"},
        ),
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-SEC-02",
            chunk_index=1,
            title="SOC2 Type II Immutable Audit Retention",
            source_uri="s3://acme-fin-security/pci-dss-4.md",
            content=(
                "Production audit logs for payment authorization, MCP tool calls, and RBAC policy "
                "decisions are retained for 7 years in immutable WORM storage backed by S3 Object "
                "Lock in Compliance Mode to satisfy SOC2 Type II and FINRA 4511 audits."
            ),
            metadata={"department": "security", "compliance": "SOC2-Type-II"},
        ),
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-INC-03",
            chunk_index=0,
            title="Severity-1 Payment Incident Response SLA",
            source_uri="s3://acme-fin-ops/incident-sla.md",
            content=(
                "Severity-1 payment outage alerts require on-call pager acknowledgment within 15 "
                "minutes, external merchant status page notification within 60 minutes, and a "
                "written root cause analysis draft delivered within 4 hours of resolution."
            ),
            metadata={"department": "sre", "tier": "tier-0"},
        ),
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-INC-03",
            chunk_index=1,
            title="Tier-0 Payment Ledger Recovery Objectives",
            source_uri="s3://acme-fin-ops/incident-sla.md",
            content=(
                "The Tier-0 payment ledger enforces a Recovery Point Objective (RPO) of 5 minutes "
                "via synchronous WAL streaming and a Recovery Time Objective (RTO) of 30 minutes "
                "across multi-region standby clusters."
            ),
            metadata={"department": "sre", "tier": "tier-0"},
        ),
        DocumentChunk(
            tenant_id="acme-fin",
            doc_id="FIN-API-04",
            chunk_index=0,
            title="Payment Gateway Rate Limits and Idempotency",
            source_uri="s3://acme-fin-eng/gateway-spec.md",
            content=(
                "The merchant payment gateway allows 120 requests per minute burst per API key and "
                "requires an Idempotency-Key header retained for 24 hours. Transient downstream "
                "timeouts use exponential backoff starting at 2 seconds for up to 3 retries before "
                "routing payloads to the dead-letter queue."
            ),
            metadata={"department": "engineering", "service": "payment-gateway"},
        ),
        # --- Tenant 2: medcore-rx ---
        DocumentChunk(
            tenant_id="medcore-rx",
            doc_id="MED-HIPAA-01",
            chunk_index=0,
            title="HIPAA Safe Harbor PHI De-Identification",
            source_uri="s3://medcore-compliance/hipaa-llm-policy.md",
            content=(
                "Clinical notes sent to AI retrieval pipelines must strip all 18 HIPAA Safe Harbor "
                "identifiers before indexing. Every external LLM subprocessor requires a signed "
                "Business Associate Agreement (BAA) with zero-data-retention and zero training on "
                "clinical transcripts."
            ),
            metadata={"department": "compliance", "regulation": "HIPAA"},
        ),
        DocumentChunk(
            tenant_id="medcore-rx",
            doc_id="MED-HIPAA-01",
            chunk_index=1,
            title="HIPAA Audit Control Retention Window",
            source_uri="s3://medcore-compliance/hipaa-llm-policy.md",
            content=(
                "Access logs covering electronic Protected Health Information (ePHI) queries and "
                "clinical MCP tool calls must be preserved for 6 years in accordance with 45 CFR "
                "164.312(b) audit controls."
            ),
            metadata={"department": "compliance", "regulation": "HIPAA"},
        ),
        DocumentChunk(
            tenant_id="medcore-rx",
            doc_id="MED-CLN-02",
            chunk_index=0,
            title="EHR FHIR R4 Synchronization Latency Target",
            source_uri="s3://medcore-clinical/fhir-sync-sla.md",
            content=(
                "Bi-directional EHR synchronization for FHIR R4 Patient and Observation resources "
                "must maintain a p95 latency under 800 milliseconds with schema validation against "
                "US Core profiles."
            ),
            metadata={"department": "clinical-eng", "standard": "FHIR-R4"},
        ),
        DocumentChunk(
            tenant_id="medcore-rx",
            doc_id="MED-CLN-02",
            chunk_index=1,
            title="Cold-Chain Vaccine Storage Alert Thresholds",
            source_uri="s3://medcore-clinical/cold-chain-sop.md",
            content=(
                "Refrigerated vaccine units must remain strictly between 2 and 8 degrees Celsius. "
                "Any temperature excursion lasting more than 10 consecutive minutes triggers an "
                "automated SMS escalation to the pharmacy operations supervisor."
            ),
            metadata={"department": "pharmacy-ops", "sop": "cold-chain"},
        ),
        DocumentChunk(
            tenant_id="medcore-rx",
            doc_id="MED-DR-03",
            chunk_index=0,
            title="Clinical Regional Failover Cadence",
            source_uri="s3://medcore-sre/dr-runbook.md",
            content=(
                "MedCore executes quarterly regional disaster recovery drills failing over active "
                "clinical APIs to us-west-2 with a verified RPO of 1 minute and RTO of 15 minutes."
            ),
            metadata={"department": "sre", "region": "us-west-2"},
        ),
        # --- Tenant 3: helios-ops ---
        DocumentChunk(
            tenant_id="helios-ops",
            doc_id="OPS-K8S-01",
            chunk_index=0,
            title="Kubernetes Production Pod Disruption and Limits",
            source_uri="s3://helios-platform/k8s-standards.md",
            content=(
                "Stateless API gateways in production Kubernetes clusters must define a "
                "PodDisruptionBudget with minAvailable set to 2, CPU limit of 2000m, and memory "
                "limit of 4Gi. OPA Gatekeeper blocks any container configured to run as root."
            ),
            metadata={"department": "platform", "stack": "kubernetes"},
        ),
        DocumentChunk(
            tenant_id="helios-ops",
            doc_id="OPS-DB-02",
            chunk_index=0,
            title="PostgreSQL 16 pgvector HNSW Indexing Standard",
            source_uri="s3://helios-platform/pgvector-tuning.md",
            content=(
                "Production pgvector 16 clusters build HNSW cosine indexes with m=16 and "
                "ef_construction=64, paired with autovacuum_vacuum_scale_factor set to 0.05 to "
                "prevent vector recall degradation under high churn."
            ),
            metadata={"department": "data-infra", "engine": "postgres-16"},
        ),
        DocumentChunk(
            tenant_id="helios-ops",
            doc_id="OPS-DB-02",
            chunk_index=1,
            title="PgBouncer Transaction Pooling Capacity",
            source_uri="s3://helios-platform/pgvector-tuning.md",
            content=(
                "PgBouncer runs in transaction pooling mode capped at 400 max client connections "
                "and 40 backend server connections per shard. Session-level tenant isolation uses "
                "SET LOCAL app.current_tenant_id inside explicit transactions."
            ),
            metadata={"department": "data-infra", "engine": "pgbouncer"},
        ),
        DocumentChunk(
            tenant_id="helios-ops",
            doc_id="OPS-COST-03",
            chunk_index=0,
            title="LLM Token Budget and Prompt Caching Guardrails",
            source_uri="s3://helios-platform/finops-llm.md",
            content=(
                "Every production tenant must enable prompt caching on the static system and tool "
                "prefix, enforce a hard daily token cap at the MCP gateway, and emit an automated "
                "Slack FinOps warning once daily utilization reaches 80 percent."
            ),
            metadata={"department": "finops", "scope": "llm-gateway"},
        ),
    ]
