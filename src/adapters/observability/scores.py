"""Unified `ScoreSink` protocol (specs/04 §4).

Online deterministic scores are emitted on every live query:
`citation_valid_first_pass` (0/1), `citation_retries`, `retrieval_loops`, `needs_retrieval` (0/1).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

import httpx

from src.tenancy import normalize_tenant_id

_LOGGER = logging.getLogger(__name__)
DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"


@runtime_checkable
class ScoreSink(Protocol):
    async def record_score(
        self, trace_id: str, name: str, value: float, metadata: dict[str, Any] | None = None
    ) -> None: ...


class InMemoryScoreSink:
    """`ScoreSink` for unit tests and local development."""

    def __init__(self) -> None:
        self.scores: list[dict[str, Any]] = []

    async def record_score(
        self, trace_id: str, name: str, value: float, metadata: dict[str, Any] | None = None
    ) -> None:
        self.scores.append(
            {"trace_id": trace_id, "name": name, "value": float(value), "metadata": metadata or {}}
        )


class PostgresScoreSink:
    """`ScoreSink` persisting online scores to `trace_scores` (specs/04 §3-4)."""

    def __init__(self, *, session_factory: Any | None = None, writer: Any | None = None) -> None:
        self._session_factory = session_factory
        self._writer = writer

    async def record_score(
        self, trace_id: str, name: str, value: float, metadata: dict[str, Any] | None = None
    ) -> None:
        metadata = metadata or {}
        row = {
            "score_id": uuid4(),
            "tenant_id": normalize_tenant_id(metadata.get("tenant_id")),
            "trace_id": trace_id,
            "name": name,
            "value": float(value),
            "metadata": metadata,
        }
        try:
            if self._writer is not None:
                result = self._writer(row)
                if hasattr(result, "__await__"):
                    await result
                return
            from sqlalchemy import text

            factory = self._session_factory
            if factory is None:
                from src.db import get_session_factory

                factory = get_session_factory()
            async with factory() as session:
                async with session.begin():
                    await session.execute(
                        text(
                            """
                            INSERT INTO trace_scores (score_id, tenant_id, trace_id, name, value, metadata)
                            VALUES (:score_id, :tenant_id, :trace_id, :name, :value, CAST(:metadata AS JSONB))
                            """
                        ),
                        {
                            "score_id": row["score_id"],
                            "tenant_id": row["tenant_id"],
                            "trace_id": row["trace_id"],
                            "name": row["name"],
                            "value": row["value"],
                            "metadata": json.dumps(row["metadata"]),
                        },
                    )
        except Exception:  # noqa: BLE001 - telemetry must never break live queries
            _LOGGER.warning(
                "Failed to persist score %r for trace %s to Postgres", name, trace_id, exc_info=True
            )


class LangfuseScoreSink:
    """`ScoreSink` posting scores to Langfuse's public ingestion API."""

    def __init__(
        self,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._public_key = public_key or os.environ.get("LANGFUSE_PUBLIC_KEY", "")
        self._secret_key = secret_key or os.environ.get("LANGFUSE_SECRET_KEY", "")
        if not self._public_key or not self._secret_key:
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
        self._endpoint = f"{base}/api/public/scores"
        self._client = client
        self._transport = transport

    async def record_score(
        self, trace_id: str, name: str, value: float, metadata: dict[str, Any] | None = None
    ) -> None:
        payload = {
            "traceId": trace_id,
            "name": name,
            "value": float(value),
            "metadata": metadata or {},
        }
        try:
            if self._client is not None:
                response = await self._client.post(
                    self._endpoint,
                    json=payload,
                    auth=(self._public_key, self._secret_key),
                )
            else:
                async with httpx.AsyncClient(
                    timeout=5.0, transport=self._transport
                ) as client:
                    response = await client.post(
                        self._endpoint,
                        json=payload,
                        auth=(self._public_key, self._secret_key),
                    )
            response.raise_for_status()
        except Exception:  # noqa: BLE001 - telemetry must not break live queries
            _LOGGER.warning("Failed to send score %r to Langfuse", name, exc_info=True)


class MultiScoreSink:
    """Fan out every score to multiple `ScoreSink` implementations."""

    def __init__(self, sinks: list[ScoreSink]) -> None:
        self._sinks = list(sinks)

    async def record_score(
        self, trace_id: str, name: str, value: float, metadata: dict[str, Any] | None = None
    ) -> None:
        for sink in self._sinks:
            await sink.record_score(trace_id, name, value, metadata)


def build_score_sink(observability: str) -> ScoreSink:
    """Build the online score sink(s) matching `backends.observability`."""
    if observability == "postgres":
        return PostgresScoreSink()
    if observability == "langfuse":
        return LangfuseScoreSink()
    if observability == "both":
        return MultiScoreSink([PostgresScoreSink(), LangfuseScoreSink()])
    raise ValueError(
        f"Unknown observability backend {observability!r}; "
        "expected 'postgres', 'langfuse' or 'both'."
    )
