"""Structured JSON logging and token cost accounting."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from app.config import Settings
from app.models import TelemetryRecord


class JsonFormatter(logging.Formatter):
    """Emit compact single-line JSON log records."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str, separators=(",", ":"))


def configure_json_logger(name: str = "mcp_rag_guard", level: str = "INFO") -> logging.Logger:
    """Configure and return a structured JSON logger."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def estimate_tokens(text: str) -> int:
    """Deterministic subword token estimator (~4 chars per token)."""
    stripped = text.strip()
    if not stripped:
        return 0
    word_est = int(len(stripped.split()) * 1.32)
    char_est = max(1, len(stripped) // 4)
    return max(word_est, char_est)


def compute_token_cost(
    *,
    tokens_in: int,
    tokens_out: int,
    cached_tokens_in: int,
    settings: Settings,
) -> tuple[float, float]:
    """Return (actual_cost_usd, uncached_cost_usd) with 8 decimal precision."""
    bounded_cached = min(max(cached_tokens_in, 0), max(tokens_in, 0))
    uncached_in = max(tokens_in - bounded_cached, 0)

    actual_cost = (
        (uncached_in / 1_000_000.0) * settings.input_cost_per_1m_usd
        + (bounded_cached / 1_000_000.0) * settings.cached_input_cost_per_1m_usd
        + (max(tokens_out, 0) / 1_000_000.0) * settings.output_cost_per_1m_usd
    )
    uncached_cost = (
        (max(tokens_in, 0) / 1_000_000.0) * settings.input_cost_per_1m_usd
        + (max(tokens_out, 0) / 1_000_000.0) * settings.output_cost_per_1m_usd
    )
    return round(actual_cost, 8), round(uncached_cost, 8)


def emit_telemetry_log(logger: logging.Logger, record: TelemetryRecord, event: str) -> None:
    """Write a structured JSON telemetry event to stdout."""
    fields = {
        "event": event,
        "request_id": record.request_id,
        "tenant_id": record.tenant_id,
        "endpoint": record.endpoint,
        "status": record.status,
        "latency_ms": round(record.latency_ms, 3),
        "tokens_in": record.tokens_in,
        "tokens_out": record.tokens_out,
        "cached_tokens_in": record.cached_tokens_in,
        "cost_usd": record.cost_usd,
        "cache_hit": record.cache_hit,
    }
    if record.tool_name is not None:
        fields["tool_name"] = record.tool_name
    if record.dlq_id is not None:
        fields["dlq_id"] = record.dlq_id
    if record.retry_count is not None:
        fields["retry_count"] = record.retry_count
    if record.rate_limit_remaining is not None:
        fields["rate_limit_remaining"] = record.rate_limit_remaining
    logger.info(event, extra={"structured": fields})
