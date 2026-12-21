"""Compiled LangGraph StateGraph (specs/03 §2).

Flow:

    START -> contextualize -> s1_gate
        s1_gate --(injection / out-of-domain / low confidence)--> refusal -> END
        s1_gate --(needs_retrieval == False)----------------------> generate
        s1_gate --(needs_retrieval == True)-----------------------> retrieve
    retrieve --(no chunks)--> refusal -> END
    retrieve -> grade
        grade --(sufficient)--> generate
        grade --(needs_expansion)--> expand -> generate
        grade --(insufficient, budget left)--> reformulate -> retrieve
        grade --(insufficient, loop cap)--> refusal -> END
        grade --(insufficient, latency exceeded + chunks)--> generate
    generate -> validate
        validate --(repair retry)--> generate
        validate --(done / refusal)--> END
"""

from __future__ import annotations

import time
from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.adapters.observability.tracing import (
    set_span_attributes,
    span_trace_id,
    start_span,
)
from src.query.context import QueryContext
from src.query.nodes.contextualizer import contextualize
from src.query.nodes.generate import generate_answer
from src.query.nodes.retrieve import retrieve
from src.query.nodes.s1_gate import s1_front_door_gate
from src.query.nodes.s1_grader import (
    elapsed_ms,
    expand_neighbors,
    grade_retrieval,
    reformulate_query,
)
from src.query.nodes.validate import validate_draft
from src.query.state import QueryState
from src.tenancy import DEFAULT_TENANT_ID, normalize_tenant_id
from src.temporal import normalize_as_of

INJECTION_REFUSAL = "I can't help with that request."
OUT_OF_DOMAIN_REFUSAL = (
    "I can only answer questions within the supported domain for this assistant."
)
NO_SUPPORTED_ANSWER = "No supported answer."


def initial_state(
    *,
    trace_id: str,
    domain_name: str,
    active_version_id: str,
    active_collection_id: str,
    user_message: str,
    tenant_id: str = DEFAULT_TENANT_ID,
    conversation_history: list[dict[str, str]] | None = None,
    filters: dict[str, Any] | None = None,
    start_time_ms: int | None = None,
    as_of: str = "",
) -> QueryState:
    """Seed every `QueryState` channel so nodes can safely read/write partial updates."""
    return QueryState(
        trace_id=trace_id,
        tenant_id=normalize_tenant_id(tenant_id),
        as_of=normalize_as_of(as_of),
        domain_name=domain_name,
        active_version_id=active_version_id,
        active_collection_id=active_collection_id,
        user_message=user_message,
        conversation_history=list(conversation_history or []),
        filters=dict(filters or {}),
        start_time_ms=start_time_ms if start_time_ms is not None else int(time.time() * 1000),
        standalone_query="",
        is_injection=False,
        injection_prob=0.0,
        domain_route="in_domain",
        route_confidence=1.0,
        needs_retrieval=True,
        search_queries=[],
        retrieved_chunks=[],
        seen_chunk_ids=[],
        sufficiency_status="insufficient",
        expand_chunk_ids=[],
        search_loops=0,
        draft_answer="",
        citation_errors=[],
        citation_retries=0,
        final_answer="",
        citations_valid=False,
        refusal_reason=None,
    )


async def refuse(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    """Terminal node for deterministic refusals (zero generation cost)."""
    attrs = {
        "trace_id": state.get("trace_id"),
        "tenant_id": normalize_tenant_id(state.get("tenant_id")),
        "index_version_id": state.get("active_version_id"),
        "collection_id": state.get("active_collection_id"),
        "config_version": ctx.config.domain.config_version,
    }
    with start_span("query.refusal", **attrs) as span:
        if state.get("is_injection"):
            update = {
                "final_answer": INJECTION_REFUSAL,
                "citations_valid": False,
                "refusal_reason": "prompt_injection",
            }
        elif state.get("domain_route") != "in_domain":
            update = {
                "final_answer": OUT_OF_DOMAIN_REFUSAL,
                "citations_valid": False,
                "refusal_reason": "out_of_domain",
            }
        elif float(state.get("route_confidence", 1.0)) < ctx.config.routing.min_confidence:
            update = {
                "final_answer": OUT_OF_DOMAIN_REFUSAL,
                "citations_valid": False,
                "refusal_reason": "low_route_confidence",
            }
        else:
            update = {
                "final_answer": NO_SUPPORTED_ANSWER,
                "citations_valid": False,
                "refusal_reason": "no_supported_answer",
            }
        set_span_attributes(
            span,
            {
                "refusal_reason": update["refusal_reason"],
                "jev.domain_route": state.get("domain_route"),
                "jev.is_injection_prob": state.get("injection_prob"),
                "jev.route_confidence": state.get("route_confidence"),
                "search_loops": int(state.get("search_loops") or 0),
            },
        )
        return update


def _route_after_gate(state: QueryState, ctx: QueryContext) -> str:
    if state.get("is_injection"):
        return "refusal"
    if state.get("domain_route") != "in_domain":
        return "refusal"
    if float(state.get("route_confidence", 0.0)) < ctx.config.routing.min_confidence:
        return "refusal"
    if not state.get("needs_retrieval", True):
        return "generate"
    return "retrieve"


def _route_after_retrieve(state: QueryState) -> str:
    if not state.get("retrieved_chunks"):
        return "refusal"
    return "grade"


def _route_after_grade(state: QueryState, ctx: QueryContext) -> str:
    status = state.get("sufficiency_status")
    if status == "sufficient":
        return "generate"
    if status == "needs_expansion":
        return "expand"

    # Unified fallback (specs/03 §2, Node 5B).
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        return "refusal"
    loops = int(state.get("search_loops") or 0)
    if loops >= ctx.config.retrieval.max_search_loops:
        return "refusal"
    if elapsed_ms(state) >= ctx.config.retrieval.latency_budget_ms:
        # Latency budget exceeded with non-empty context: best-effort generation; the
        # deterministic citation validator decides whether the answer is supportable.
        return "generate"
    return "reformulate"


def _route_after_validate(state: QueryState) -> str:
    # `validate_draft` clears `final_answer` only when a repair retry is required.
    if state.get("final_answer"):
        return "done"
    return "generate"


def build_graph(ctx: QueryContext) -> Any:
    """Compile the query pipeline StateGraph bound to `ctx`."""
    builder: StateGraph = StateGraph(QueryState)

    builder.add_node("contextualize", partial(contextualize, ctx=ctx))
    builder.add_node("s1_gate", partial(s1_front_door_gate, ctx=ctx))
    builder.add_node("retrieve", partial(retrieve, ctx=ctx))
    builder.add_node("grade", partial(grade_retrieval, ctx=ctx))
    builder.add_node("expand", partial(expand_neighbors, ctx=ctx))
    builder.add_node("reformulate", partial(reformulate_query, ctx=ctx))
    builder.add_node("generate", partial(generate_answer, ctx=ctx))
    builder.add_node("validate", partial(validate_draft, ctx=ctx))
    builder.add_node("refusal", partial(refuse, ctx=ctx))
    builder.add_node("finalize", partial(finalize_run, ctx=ctx))

    builder.add_edge(START, "contextualize")
    builder.add_edge("contextualize", "s1_gate")
    builder.add_conditional_edges(
        "s1_gate",
        partial(_route_after_gate, ctx=ctx),
        {"refusal": "refusal", "generate": "generate", "retrieve": "retrieve"},
    )
    builder.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {"refusal": "refusal", "grade": "grade"},
    )
    builder.add_conditional_edges(
        "grade",
        partial(_route_after_grade, ctx=ctx),
        {
            "generate": "generate",
            "expand": "expand",
            "reformulate": "reformulate",
            "refusal": "refusal",
        },
    )
    builder.add_edge("expand", "generate")
    builder.add_edge("reformulate", "retrieve")
    builder.add_edge("generate", "validate")
    builder.add_conditional_edges(
        "validate",
        _route_after_validate,
        {"done": "finalize", "generate": "generate"},
    )
    builder.add_edge("refusal", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


async def record_online_scores(ctx: QueryContext, state: QueryState) -> None:
    """Emit the four deterministic online scores required by specs/04 §4."""
    if ctx.score_sink is None:
        return
    trace_id = state.get("trace_id", "")
    tenant_id = normalize_tenant_id(state.get("tenant_id"))
    as_of = normalize_as_of(state.get("as_of"))
    citations_valid = bool(state.get("citations_valid"))
    retries = int(state.get("citation_retries") or 0)
    await ctx.score_sink.record_score(
        trace_id,
        "citation_valid_first_pass",
        1.0 if citations_valid and retries == 0 else 0.0,
        {
            "tenant_id": tenant_id,
            "as_of": as_of,
            "citations_valid": citations_valid,
            "citation_retries": retries,
            "refusal_reason": state.get("refusal_reason"),
        },
    )
    await ctx.score_sink.record_score(
        trace_id,
        "citation_retries",
        float(retries),
        {"tenant_id": tenant_id, "as_of": as_of, "citations_valid": citations_valid},
    )
    await ctx.score_sink.record_score(
        trace_id,
        "retrieval_loops",
        float(int(state.get("search_loops") or 0)),
        {"tenant_id": tenant_id, "as_of": as_of, "chunks": len(state.get("retrieved_chunks") or [])},
    )
    await ctx.score_sink.record_score(
        trace_id,
        "needs_retrieval",
        1.0 if state.get("needs_retrieval", True) else 0.0,
        {"tenant_id": tenant_id, "as_of": as_of, "route": state.get("domain_route")},
    )


async def finalize_run(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    """Terminal node: emit deterministic online scores exactly once per query execution."""
    attrs = {
        "trace_id": state.get("trace_id"),
        "tenant_id": normalize_tenant_id(state.get("tenant_id")),
        "index_version_id": state.get("active_version_id"),
        "collection_id": state.get("active_collection_id"),
        "config_version": ctx.config.domain.config_version,
        "search_loops": int(state.get("search_loops") or 0),
        "citation_retries": int(state.get("citation_retries") or 0),
        "citations_valid": bool(state.get("citations_valid")),
        "refusal_reason": state.get("refusal_reason"),
    }
    with start_span("query.finalize", **attrs):
        await record_online_scores(ctx, state)
    return {}


__all__ = [
    "INJECTION_REFUSAL",
    "NO_SUPPORTED_ANSWER",
    "OUT_OF_DOMAIN_REFUSAL",
    "build_graph",
    "finalize_run",
    "initial_state",
    "record_online_scores",
    "refuse",
    "span_trace_id",
]
