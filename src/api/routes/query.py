"""Query endpoints: non-streaming JSON + SSE streaming (specs/03 §3-4)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from src.adapters.observability.tracing import request_span
from src.api.auth import assert_tenant_matches, require_api_key
from src.api.schemas import CitationPayload, QueryRequest, QueryResponse
from src.query.graph import initial_state
from src.query.nodes.validate import extract_citation_payloads
from src.query.state import QueryState
from src.temporal import normalize_as_of

router = APIRouter(prefix="/v1", tags=["query"], dependencies=[Depends(require_api_key)])


async def _seed_state(request: Request, payload: QueryRequest, tenant_id: str) -> QueryState:
    assert_tenant_matches(payload.tenant_id, tenant_id)
    try:
        as_of = normalize_as_of(payload.as_of)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    registry = request.app.state.registry
    active = await registry.get_active(payload.domain_name, tenant_id=tenant_id)
    if active is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No active index version for domain {payload.domain_name!r} "
                f"(tenant {tenant_id!r}). Ingest and promote a version first."
            ),
        )
    return initial_state(
        trace_id=uuid.uuid4().hex,
        tenant_id=tenant_id,
        as_of=as_of,
        domain_name=payload.domain_name,
        active_version_id=str(active.version_id),
        active_collection_id=active.collection_id,
        user_message=payload.message,
        conversation_history=[turn.model_dump() for turn in payload.conversation_history],
        filters=dict(payload.filters),
    )


def _citations_from_state(state: dict[str, Any]) -> list[CitationPayload]:
    if not state.get("citations_valid"):
        return []
    chunks = state.get("retrieved_chunks") or []
    # The formatted `final_answer` has raw `[Cn | "anchor"]` markers replaced by links, so
    # structured payloads are extracted from the validated draft (or kept draft on strip).
    raw = state.get("draft_answer") or ""
    if not raw:
        return []
    return [CitationPayload(**item) for item in extract_citation_payloads(raw, chunks)]


def _latency_ms(state: QueryState) -> int:
    return max(0, int(time.time() * 1000) - int(state.get("start_time_ms") or 0))


@router.post("/query", response_model=QueryResponse)
async def run_query(
    request: Request, payload: QueryRequest, tenant_id: str = Depends(require_api_key)
) -> QueryResponse:
    state = await _seed_state(request, payload, tenant_id)
    ctx = request.app.state.query_ctx
    graph = request.app.state.graph
    try:
        with request_span(
            "query.request",
            state["trace_id"],
            tenant_id=tenant_id,
            index_version_id=state.get("active_version_id"),
            collection_id=state.get("active_collection_id"),
            config_version=ctx.config.domain.config_version,
            stream=False,
        ):
            result = await graph.ainvoke(state)
    except KeyError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Active collection is unavailable: {exc}",
        ) from exc
    return QueryResponse(
        trace_id=result.get("trace_id", state["trace_id"]),
        tenant_id=tenant_id,
        as_of=state.get("as_of", ""),
        answer=result.get("final_answer") or "No supported answer.",
        citations=_citations_from_state(result),
        citations_valid=bool(result.get("citations_valid")),
        refusal_reason=result.get("refusal_reason"),
        latency_ms=_latency_ms(state),
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stage_events(
    node_name: str,
    update: dict[str, Any],
    merged: dict[str, Any],
    *,
    had_history: bool,
) -> list[str]:
    if node_name == "contextualize":
        if had_history:
            return [_sse("stage", {"stage": "contextualizing"})]
        return []
    if node_name == "s1_gate":
        return [
            _sse(
                "stage",
                {
                    "stage": "routing_and_guardrails",
                    "route": merged.get("domain_route"),
                },
            )
        ]
    if node_name == "retrieve":
        chunks = update.get("retrieved_chunks")
        if chunks is None:
            chunks = merged.get("retrieved_chunks") or []
        return [
            _sse(
                "stage",
                {
                    "stage": "retrieving",
                    "loop": int(merged.get("search_loops") or 0) + 1,
                    "chunks_found": len(chunks),
                },
            )
        ]
    if node_name == "generate":
        return [
            _sse(
                "stage",
                {
                    "stage": "generating_and_verifying",
                    "attempt": int(merged.get("citation_retries") or 0) + 1,
                },
            )
        ]
    return []


async def _event_stream(
    request: Request,
    state: QueryState,
) -> AsyncIterator[str]:
    graph = request.app.state.graph
    merged: dict[str, Any] = dict(state)
    had_history = bool(state.get("conversation_history"))
    ctx = request.app.state.query_ctx
    try:
        with request_span(
            "query.request",
            state["trace_id"],
            tenant_id=state.get("tenant_id"),
            index_version_id=state.get("active_version_id"),
            collection_id=state.get("active_collection_id"),
            config_version=ctx.config.domain.config_version,
            stream=True,
        ):
            async for chunk in graph.astream(state, stream_mode="updates"):
                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    merged.update(update)
                    for event in _stage_events(
                        node_name, update, merged, had_history=had_history
                    ):
                        yield event
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as an SSE error event
        yield _sse("error", {"detail": f"{type(exc).__name__}: {exc}"})
        return

    citations = [citation.model_dump() for citation in _citations_from_state(merged)]
    yield _sse(
        "answer",
        {
            "answer": merged.get("final_answer") or "No supported answer.",
            "citations": citations,
            "citations_valid": bool(merged.get("citations_valid")),
            "refusal_reason": merged.get("refusal_reason"),
        },
    )
    yield _sse(
        "done",
        {
            "trace_id": merged.get("trace_id", state["trace_id"]),
            "tenant_id": merged.get("tenant_id", state.get("tenant_id")),
            "as_of": merged.get("as_of", state.get("as_of", "")),
            "latency_ms": _latency_ms(state),
            "citations_valid": bool(merged.get("citations_valid")),
        },
    )


@router.post("/query/stream")
async def stream_query(
    request: Request, payload: QueryRequest, tenant_id: str = Depends(require_api_key)
) -> StreamingResponse:
    state = await _seed_state(request, payload, tenant_id)
    return StreamingResponse(
        _event_stream(request, state),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
