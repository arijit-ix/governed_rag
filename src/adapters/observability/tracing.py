"""Small helpers for emitting spans and setting spec attributes safely."""

from __future__ import annotations

import secrets
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, Status, StatusCode, TraceFlags

from src.adapters.observability.otel import get_tracer


def _coerce(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        try:
            return [item if isinstance(item, (bool, int, float, str)) else str(item) for item in value]
        except Exception:  # pragma: no cover - defensive
            return str(value)
    return str(value)


def set_span_attributes(span: Any, attributes: dict[str, Any]) -> None:
    if span is None:
        return
    for key, value in attributes.items():
        if value is None:
            continue
        try:
            span.set_attribute(key, _coerce(value))
        except Exception:  # pragma: no cover - telemetry must never break flows
            pass


@contextmanager
def start_span(name: str, **attributes: Any) -> Iterator[Any]:
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        set_span_attributes(span, attributes)
        yield span


def _external_parent_context(trace_id: str | None) -> Any:
    if not trace_id:
        return None
    try:
        trace_int = int(trace_id, 16)
    except (TypeError, ValueError):
        return None
    if trace_int <= 0:
        return None
    span_id = secrets.randbits(64) or 1
    span_context = SpanContext(
        trace_id=trace_int,
        span_id=span_id,
        is_remote=False,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(NonRecordingSpan(span_context))


@contextmanager
def request_span(name: str, trace_id: str | None = None, **attributes: Any) -> Iterator[Any]:
    """Start the root span for a query so OTel trace ids match the API `trace_id`."""
    tracer = get_tracer()
    parent_context = _external_parent_context(trace_id)
    with tracer.start_as_current_span(name, context=parent_context) as span:
        set_span_attributes(span, {"trace_id": trace_id, **attributes})
        yield span


def mark_span_error(span: Any, exc: BaseException) -> None:
    if span is None:
        return
    try:
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, str(exc)))
    except Exception:  # pragma: no cover - defensive
        pass


def span_trace_id(span: Any) -> str | None:
    try:
        context = span.get_span_context()
        trace_id = int(context.trace_id)
    except Exception:  # pragma: no cover - defensive
        return None
    if not trace_id:
        return None
    return format(trace_id, "032x")
