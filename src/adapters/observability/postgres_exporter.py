"""`PostgresSpanExporter` — Phase 2 (specs/04 §3-4).

Writes finished spans into the `otel_spans` table so regulated deployments keep 100% of
traces in-region. OpenTelemetry's `BatchSpanProcessor` calls `export()` synchronously from
its own worker thread, so this exporter bridges to `asyncpg` with a private event loop.
Tests can inject a synchronous or asynchronous `writer(rows)` callback.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from src.tenancy import normalize_tenant_id

_LOGGER = logging.getLogger(__name__)
_ASYNC_SCHEME_RE = re.compile(r"^postgresql\+(?:asyncpg|psycopg|psycopg2)://")
_INSERT_SQL = """
INSERT INTO otel_spans (
    trace_id, span_id, parent_span_id, name, start_time, end_time, status_code, attributes, tenant_id
)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
ON CONFLICT (span_id) DO UPDATE SET
    trace_id = EXCLUDED.trace_id,
    parent_span_id = EXCLUDED.parent_span_id,
    name = EXCLUDED.name,
    start_time = EXCLUDED.start_time,
    end_time = EXCLUDED.end_time,
    status_code = EXCLUDED.status_code,
    attributes = EXCLUDED.attributes,
    tenant_id = EXCLUDED.tenant_id
"""


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:  # pragma: no cover - defensive
            pass
    return str(value)


def _ns_to_datetime(timestamp_ns: int | None) -> datetime | None:
    if not timestamp_ns:
        return None
    return datetime.fromtimestamp(int(timestamp_ns) / 1_000_000_000, tz=UTC)


def _status_code_name(span: ReadableSpan) -> str:
    status = getattr(span, "status", None)
    code = getattr(status, "status_code", None)
    name = getattr(code, "name", None)
    if not name:
        name = str(code) if code is not None else "OK"
    return "OK" if name == "UNSET" else str(name)


def _normalize_dsn(dsn: str) -> str:
    return _ASYNC_SCHEME_RE.sub("postgresql://", dsn)


def _run_awaitable(awaitable: Any) -> Any:
    """Run a coroutine to completion even when called from an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    outcome: dict[str, Any] = {}

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(awaitable)
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller thread
            outcome["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


async def _write_rows_postgres(dsn: str, rows: list[dict[str, Any]], timeout: float = 5.0) -> None:
    import asyncpg

    connection = await asyncpg.connect(_normalize_dsn(dsn), timeout=timeout)
    try:
        payload = [
            (
                row["trace_id"],
                row["span_id"],
                row.get("parent_span_id"),
                row["name"],
                row.get("start_time"),
                row.get("end_time"),
                row.get("status_code", "OK"),
                json.dumps(row.get("attributes") or {}),
                row.get("tenant_id", "default"),
            )
            for row in rows
        ]
        await connection.executemany(_INSERT_SQL, payload)
    finally:
        await connection.close()


class PostgresSpanExporter(SpanExporter):
    """Export finished spans to Postgres `otel_spans` (specs/04 §3-4)."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        writer: Callable[[list[dict[str, Any]]], Any] | None = None,
    ) -> None:
        self._dsn = dsn
        self._writer = writer
        self._closed = False

    def _resolved_dsn(self) -> str | None:
        if self._dsn:
            return self._dsn
        return os.environ.get("DATABASE_URL")

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._closed or not spans:
            return SpanExportResult.SUCCESS
        rows = [_span_to_row(span) for span in spans]
        try:
            if self._writer is not None:
                result = self._writer(rows)
                if inspect.isawaitable(result):
                    _run_awaitable(result)
            else:
                dsn = self._resolved_dsn()
                if not dsn:
                    _LOGGER.debug("DATABASE_URL is not set; skipping Postgres span export.")
                    return SpanExportResult.SUCCESS
                _run_awaitable(_write_rows_postgres(dsn, rows))
        except Exception:  # noqa: BLE001 - telemetry must never break application flows
            _LOGGER.warning("Failed to export %d span(s) to Postgres", len(rows), exc_info=True)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    async def export_async(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Async convenience wrapper for callers already inside an event loop."""
        if self._closed or not spans:
            return SpanExportResult.SUCCESS
        rows = [_span_to_row(span) for span in spans]
        try:
            if self._writer is not None:
                result = self._writer(rows)
                if inspect.isawaitable(result):
                    await result
            else:
                dsn = self._resolved_dsn()
                if not dsn:
                    return SpanExportResult.SUCCESS
                await _write_rows_postgres(dsn, rows)
        except Exception:  # noqa: BLE001 - telemetry must never break application flows
            _LOGGER.warning("Failed to export %d span(s) to Postgres", len(rows), exc_info=True)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._closed = True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def _span_to_row(span: ReadableSpan) -> dict[str, Any]:
    """Map a finished span to the `otel_spans` row shape."""
    context = span.get_span_context()
    attributes = dict(span.attributes or {})
    return {
        "trace_id": format(context.trace_id, "032x"),
        "tenant_id": normalize_tenant_id(attributes.get("tenant_id")),
        "span_id": format(context.span_id, "016x"),
        "parent_span_id": (
            format(span.parent.span_id, "016x") if span.parent is not None else None
        ),
        "name": span.name,
        "start_time": _ns_to_datetime(getattr(span, "start_time", None)),
        "end_time": _ns_to_datetime(getattr(span, "end_time", None)),
        "status_code": _status_code_name(span),
        "attributes": _json_safe(attributes),
    }
