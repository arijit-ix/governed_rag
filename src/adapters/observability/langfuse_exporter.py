"""Langfuse OTLP span processor (specs/04 §4).

Langfuse v3+ exposes an OpenTelemetry-compatible HTTP trace endpoint. We export using the
standard OTLP HTTP exporter with Basic auth derived from the project public/secret keys, so
business logic stays vendor-neutral (`get_tracer()` only).
"""

from __future__ import annotations

import base64
import os
from typing import Any

from opentelemetry.sdk.trace.export import BatchSpanProcessor

DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"
OTLP_TRACES_PATH = "/api/public/otel/v1/traces"


def langfuse_otlp_config(
    *,
    public_key: str | None = None,
    secret_key: str | None = None,
    host: str | None = None,
) -> dict[str, Any]:
    """Resolve the OTLP endpoint and auth headers for Langfuse (cloud or self-hosted)."""
    resolved_public = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY", "")
    resolved_secret = secret_key or os.environ.get("LANGFUSE_SECRET_KEY", "")
    if not resolved_public or not resolved_secret:
        raise RuntimeError(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required when "
            "backends.observability includes 'langfuse'."
        )
    base = (
        host
        or os.environ.get("LANGFUSE_HOST")
        or os.environ.get("LANGFUSE_BASE_URL")
        or DEFAULT_LANGFUSE_HOST
    ).rstrip("/")
    token = base64.b64encode(f"{resolved_public}:{resolved_secret}".encode()).decode("ascii")
    return {
        "endpoint": f"{base}{OTLP_TRACES_PATH}",
        "headers": {"Authorization": f"Basic {token}"},
    }


def build_langfuse_processor(
    *,
    public_key: str | None = None,
    secret_key: str | None = None,
    host: str | None = None,
    exporter: Any | None = None,
) -> BatchSpanProcessor:
    """Return a `BatchSpanProcessor` exporting spans over OTLP to Langfuse.

    `exporter` can be injected in tests to avoid constructing the HTTP exporter.
    """
    if exporter is None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        config = langfuse_otlp_config(
            public_key=public_key, secret_key=secret_key, host=host
        )
        exporter = OTLPSpanExporter(
            endpoint=config["endpoint"],
            headers=config["headers"],
        )
    return BatchSpanProcessor(exporter)
