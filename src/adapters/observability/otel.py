"""OpenTelemetry setup (specs/04 §4).

Routing is driven by `backends.observability`:

* `postgres` — `BatchSpanProcessor(PostgresSpanExporter())` writing to `otel_spans`.
* `langfuse` — `BatchSpanProcessor(OTLPSpanExporter(...))` pointing at Langfuse.
* `both` — both processors registered on the same tracer provider.

Business logic only ever calls `get_tracer()`. `configure_tracing()` is idempotent so repeated
`create_app()` calls in tests do not register duplicate processors; tests can pass explicit
`processors` with `force=True` to capture spans in memory.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanProcessor

from src.adapters.observability.langfuse_exporter import build_langfuse_processor
from src.adapters.observability.postgres_exporter import PostgresSpanExporter

_LOGGER = logging.getLogger(__name__)
_provider: TracerProvider | None = None


def build_span_processors(observability: str) -> list[SpanProcessor]:
    """Build the configured span processors for `postgres` / `langfuse` / `both`."""
    if observability not in {"postgres", "langfuse", "both"}:
        raise ValueError(
            f"Unknown observability backend {observability!r}; "
            "expected 'postgres', 'langfuse' or 'both'."
        )
    processors: list[SpanProcessor] = []
    if observability in {"postgres", "both"}:
        processors.append(BatchSpanProcessor(PostgresSpanExporter()))
    if observability in {"langfuse", "both"}:
        processors.append(build_langfuse_processor())
    return processors


def configure_tracing(
    service_name: str = "governed-rag",
    observability: str | None = None,
    *,
    processors: Sequence[SpanProcessor] | None = None,
    force: bool = False,
) -> TracerProvider:
    """Configure and return the process tracer provider.

    If `observability` is omitted, `OBSERVABILITY_BACKEND` is consulted and defaults to
    `postgres`. Tests may inject `processors` (for example a `SimpleSpanProcessor` with an
    in-memory exporter) and pass `force=True` to replace a previously configured provider.
    """
    global _provider
    if _provider is not None and not force:
        return _provider

    backend = observability or os.environ.get("OBSERVABILITY_BACKEND") or "postgres"
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    selected = list(processors) if processors is not None else build_span_processors(backend)
    for processor in selected:
        provider.add_span_processor(processor)
    _provider = provider
    try:
        trace.set_tracer_provider(provider)
    except Exception:  # pragma: no cover - OTEL only allows setting the global once
        _LOGGER.debug("Global tracer provider already set; using local provider override.")
    return provider


def get_tracer(name: str = "governed-rag") -> Any:
    if _provider is not None:
        return _provider.get_tracer(name)
    return trace.get_tracer(name)
