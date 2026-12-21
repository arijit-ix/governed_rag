from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from src.adapters.observability import otel as otel_module
from src.adapters.observability.langfuse_exporter import (
    build_langfuse_processor,
    langfuse_otlp_config,
)
from src.adapters.observability.otel import build_span_processors, configure_tracing
from src.adapters.observability.postgres_exporter import (
    PostgresSpanExporter,
    _json_safe,
    _normalize_dsn,
    _span_to_row,
)
from src.adapters.observability.scores import (
    InMemoryScoreSink,
    LangfuseScoreSink,
    MultiScoreSink,
    PostgresScoreSink,
    ScoreSink,
    build_score_sink,
)
from src.adapters.observability.tracing import (
    mark_span_error,
    request_span,
    span_trace_id,
    start_span,
)
from src.api.main import create_app
from tests.fakes import make_config


def _provider_and_exporter() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _finished_span(name: str = "query.test") -> Any:
    provider, exporter = _provider_and_exporter()
    with provider.get_tracer("test").start_as_current_span(name) as span:
        span.set_attribute("chunks", 3)
    return exporter.get_finished_spans()[0]


def test_span_to_row_maps_ids_status_and_attributes() -> None:
    provider, exporter = _provider_and_exporter()
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("root"):
        with tracer.start_as_current_span("query.retrieve") as child:
            child.set_attribute("chunks", 3)
            child.set_status(trace.Status(StatusCode.ERROR, "boom"))
    spans = {span.name: span for span in exporter.get_finished_spans()}
    root = spans["root"]
    child_span = spans["query.retrieve"]
    row = _span_to_row(child_span)
    context = child_span.get_span_context()
    assert row["trace_id"] == format(context.trace_id, "032x")
    assert row["span_id"] == format(context.span_id, "016x")
    assert row["parent_span_id"] == format(root.get_span_context().span_id, "016x")
    assert row["name"] == "query.retrieve"
    assert row["status_code"] == "ERROR"
    assert row["attributes"] == {"chunks": 3}
    assert isinstance(row["start_time"], datetime)
    assert isinstance(row["end_time"], datetime)


def test_span_to_row_defaults_unset_status_to_ok() -> None:
    row = _span_to_row(_finished_span())
    assert row["status_code"] == "OK"
    assert row["parent_span_id"] is None
    assert row["attributes"] == {"chunks": 3}


def test_json_safe_normalizes_nested_values() -> None:
    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    payload = _json_safe(
        {
            1: now,
            "nested": {"items": (1, True, None)},
            "set": {"b", "a"},
        }
    )
    assert payload["1"] == now.isoformat()
    assert payload["nested"]["items"] == [1, True, None]
    assert sorted(payload["set"]) == ["a", "b"]


def test_normalize_dsn_strips_sqlalchemy_async_driver() -> None:
    assert _normalize_dsn("postgresql+asyncpg://u:p@h/db") == "postgresql://u:p@h/db"
    assert _normalize_dsn("postgresql://u:p@h/db") == "postgresql://u:p@h/db"


def test_postgres_exporter_missing_dsn_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    exporter = PostgresSpanExporter()
    assert exporter.export([_finished_span()]) == SpanExportResult.SUCCESS
    exporter.shutdown()
    assert exporter.export([_finished_span()]) == SpanExportResult.SUCCESS


def test_postgres_exporter_writes_rows_with_injected_writer() -> None:
    rows: list[dict[str, Any]] = []
    exporter = PostgresSpanExporter(writer=lambda batch: rows.extend(batch))
    assert exporter.export([_finished_span()]) == SpanExportResult.SUCCESS
    assert rows[0]["name"] == "query.test"
    assert rows[0]["attributes"] == {"chunks": 3}


async def test_postgres_exporter_bridges_async_writer_inside_event_loop() -> None:
    rows: list[dict[str, Any]] = []

    async def writer(batch: list[dict[str, Any]]) -> None:
        rows.extend(batch)

    exporter = PostgresSpanExporter(writer=writer)
    assert exporter.export([_finished_span()]) == SpanExportResult.SUCCESS
    assert len(rows) == 1
    assert await exporter.export_async([_finished_span()]) == SpanExportResult.SUCCESS
    assert len(rows) == 2


def test_postgres_exporter_swallows_writer_failures() -> None:
    def boom(batch: list[dict[str, Any]]) -> None:
        raise RuntimeError("database down")

    exporter = PostgresSpanExporter(writer=boom)
    assert exporter.export([_finished_span()]) == SpanExportResult.FAILURE


def test_configure_tracing_is_idempotent_and_accepts_injected_processors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(otel_module, "_provider", None)
    monkeypatch.setattr(trace, "set_tracer_provider", lambda provider: None)
    exporter = InMemorySpanExporter()
    provider = configure_tracing(
        service_name="test-service",
        processors=[SimpleSpanProcessor(exporter)],
        force=True,
    )
    with provider.get_tracer("test").start_as_current_span("probe"):
        pass
    assert [span.name for span in exporter.get_finished_spans()] == ["probe"]

    assert configure_tracing(observability="postgres") is provider
    replacement = configure_tracing(
        processors=[SimpleSpanProcessor(InMemorySpanExporter())],
        force=True,
    )
    assert replacement is not provider


def test_build_span_processors_validates_backend_and_langfuse_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        build_span_processors("bogus")

    processors = build_span_processors("postgres")
    assert len(processors) == 1
    for processor in processors:
        processor.shutdown()

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        build_span_processors("langfuse")


def test_langfuse_otlp_config_requires_credentials_and_builds_basic_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        langfuse_otlp_config()

    config = langfuse_otlp_config(
        public_key="pk", secret_key="sk", host="https://langfuse.example/"
    )
    token = base64.b64encode(b"pk:sk").decode()
    assert config == {
        "endpoint": "https://langfuse.example/api/public/otel/v1/traces",
        "headers": {"Authorization": f"Basic {token}"},
    }


def test_build_langfuse_processor_accepts_injected_exporter() -> None:
    exporter = InMemorySpanExporter()
    processor = build_langfuse_processor(exporter=exporter)
    processor.shutdown()


async def test_request_span_propagates_api_trace_id_and_marks_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(otel_module, "_provider", None)
    monkeypatch.setattr(trace, "set_tracer_provider", lambda provider: None)
    exporter = InMemorySpanExporter()
    configure_tracing(processors=[SimpleSpanProcessor(exporter)], force=True)
    trace_id = "a" * 32

    with request_span("query.request", trace_id, stream=False) as root:
        with start_span("query.child", chunks=2):
            pass
        mark_span_error(root, ValueError("bad request"))

    spans = {span.name: span for span in exporter.get_finished_spans()}
    root_span = spans["query.request"]
    child_span = spans["query.child"]
    assert format(root_span.get_span_context().trace_id, "032x") == trace_id
    assert format(child_span.get_span_context().trace_id, "032x") == trace_id
    assert child_span.parent is not None
    assert child_span.parent.span_id == root_span.get_span_context().span_id
    assert root_span.attributes["trace_id"] == trace_id
    assert root_span.attributes["stream"] is False
    assert root_span.status.status_code == StatusCode.ERROR
    assert span_trace_id(root_span) == trace_id


async def test_in_memory_score_sink_satisfies_protocol() -> None:
    sink = InMemoryScoreSink()
    assert isinstance(sink, ScoreSink)
    await sink.record_score("trace-1", "citation_retries", 2, {"citations_valid": True})
    assert sink.scores == [
        {
            "trace_id": "trace-1",
            "name": "citation_retries",
            "value": 2.0,
            "metadata": {"citations_valid": True},
        }
    ]


async def test_postgres_score_sink_writes_and_swallows_failures() -> None:
    rows: list[dict[str, Any]] = []

    async def writer(row: dict[str, Any]) -> None:
        rows.append(row)

    sink = PostgresScoreSink(writer=writer)
    await sink.record_score("trace-1", "retrieval_loops", 1.0, {"chunks": 4})
    assert isinstance(rows[0]["score_id"], UUID)
    assert rows[0]["trace_id"] == "trace-1"
    assert rows[0]["value"] == 1.0
    assert rows[0]["metadata"] == {"chunks": 4}

    def boom(row: dict[str, Any]) -> None:
        raise RuntimeError("database down")

    await PostgresScoreSink(writer=boom).record_score("trace-2", "needs_retrieval", 1.0)


async def test_langfuse_score_sink_posts_payload_and_swallows_errors() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"id": "score-1"})

    sink = LangfuseScoreSink(
        public_key="pk",
        secret_key="sk",
        host="https://langfuse.example",
        transport=httpx.MockTransport(handler),
    )
    await sink.record_score("trace-1", "citation_valid_first_pass", 1.0, {"attempt": 1})
    request = requests[0]
    assert str(request.url) == "https://langfuse.example/api/public/scores"
    assert request.headers["authorization"] == "Basic " + base64.b64encode(b"pk:sk").decode()
    assert json.loads(request.content) == {
        "traceId": "trace-1",
        "name": "citation_valid_first_pass",
        "value": 1.0,
        "metadata": {"attempt": 1},
    }

    failing = LangfuseScoreSink(
        public_key="pk",
        secret_key="sk",
        host="https://langfuse.example",
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    await failing.record_score("trace-2", "retrieval_loops", 2.0)


async def test_multi_score_sink_fans_out_to_every_sink() -> None:
    first = InMemoryScoreSink()
    second = InMemoryScoreSink()
    await MultiScoreSink([first, second]).record_score("trace", "needs_retrieval", 1.0)
    assert len(first.scores) == 1
    assert len(second.scores) == 1


def test_build_score_sink_routes_and_requires_langfuse_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(build_score_sink("postgres"), PostgresScoreSink)
    with pytest.raises(ValueError):
        build_score_sink("bogus")

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        build_score_sink("langfuse")

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    assert isinstance(build_score_sink("langfuse"), LangfuseScoreSink)
    assert isinstance(build_score_sink("both"), MultiScoreSink)


def test_create_app_wires_observability_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = make_config()
    sink = InMemoryScoreSink()
    calls: list[dict[str, Any]] = []

    monkeypatch.setattr("src.api.main.build_score_sink", lambda backend: sink)
    monkeypatch.setattr("src.api.main.configure_tracing", lambda **kwargs: calls.append(kwargs))

    app = create_app(config, configure_observability=True)
    assert app.state.score_sink is sink
    with TestClient(app):
        pass
    assert calls == [{"service_name": "governed-rag", "observability": config.backends.observability}]

    default_app = create_app(config)
    assert default_app.state.score_sink is None
