"""Nodes 4-5: rerank fast paths, System 1 sufficiency grader, neighbor expansion and query
reformulation (specs/03 §2).

High confidence (>= rerank_high_threshold) goes straight to generation; low (< rerank_low_threshold)
goes to the reformulator; the ambiguous band asks Jev for
`sufficient | needs_expansion | insufficient`, then expands neighbors or reformulates within the
search-loop / latency budgets. Unified fallback: budget exceeded with chunks -> generate from
the best available context; loop cap + insufficient, or zero chunks -> No Supported Answer.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from src.adapters.decision.base import ChoiceQuestion
from src.adapters.observability.tracing import set_span_attributes, start_span
from src.query.context import QueryContext
from src.query.nodes.telemetry import state_attributes, token_attributes
from src.query.state import QueryState, RetrievedChunk
from src.temporal import is_effective_at, normalize_as_of
from src.tenancy import normalize_tenant_id

SUFFICIENCY_LABELS = ["sufficient", "needs_expansion", "insufficient"]
SUFFICIENCY_QUESTION = (
    "Given the question and the retrieved passages, choose exactly one label:\n"
    "- sufficient: the passages contain enough evidence to answer the question.\n"
    "- needs_expansion: relevant passages are present, but key context appears cut off or "
    "references adjacent paragraphs.\n"
    "- insufficient: the passages do not answer the question; a new search query is needed."
)
NEIGHBOR_TOP_CHUNKS = 3


def elapsed_ms(state: QueryState) -> int:
    start_time = int(state.get("start_time_ms") or 0)
    if not start_time:
        return 0
    return max(0, int(time.time() * 1000) - start_time)


def _choice_label(result: Any) -> str:
    if result is None:
        return "insufficient"
    probabilities = dict(getattr(result, "probabilities", {}) or {})
    label = getattr(result, "label", None)
    if label in SUFFICIENCY_LABELS:
        return str(label)
    if probabilities:
        candidate = max(
            (key for key in probabilities if key in SUFFICIENCY_LABELS),
            key=lambda key: probabilities[key],
            default=None,
        )
        if candidate is not None:
            return candidate
    return "insufficient"


def _grader_state(state: QueryState, chunks: list[RetrievedChunk]) -> str:
    standalone = state.get("standalone_query") or state["user_message"]
    excerpts = []
    for index, chunk in enumerate(chunks[:8], start=1):
        excerpts.append(
            f"[C{index}] {chunk.get('title', '')}\n{chunk.get('content', '')[:1400]}"
        )
    return f"Question: {standalone}\n\nRetrieved passages:\n" + "\n\n".join(excerpts)


async def grade_retrieval(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    retrieval = ctx.config.retrieval
    chunks = list(state.get("retrieved_chunks") or [])
    with start_span(
        "query.grade",
        **state_attributes(state, ctx),
        chunks=len(chunks),
        **{
            "rerank.top1_score": max(
                (float(chunk.get("rerank_score", 0.0)) for chunk in chunks), default=0.0
            )
        },
    ) as span:
        if not chunks:
            span.set_attribute("grader.invoked", False)
            set_span_attributes(span, {"jev.sufficiency_choice": "insufficient"})
            return {"sufficiency_status": "insufficient"}

        top_score = max(float(chunk.get("rerank_score", 0.0)) for chunk in chunks)
        if top_score >= retrieval.rerank_high_threshold:
            span.set_attribute("grader.invoked", False)
            set_span_attributes(span, {"jev.sufficiency_choice": "sufficient"})
            return {"sufficiency_status": "sufficient"}
        if top_score < retrieval.rerank_low_threshold:
            span.set_attribute("grader.invoked", False)
            set_span_attributes(span, {"jev.sufficiency_choice": "insufficient"})
            return {"sufficiency_status": "insufficient"}

        prompt_state = _grader_state(state, chunks)
        started = time.perf_counter()
        decision = await ctx.decision.evaluate(
            prompt_state,
            {
                "sufficiency": ChoiceQuestion(
                    question=SUFFICIENCY_QUESTION,
                    labels=list(SUFFICIENCY_LABELS),
                )
            },
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000))
        choice = _choice_label(decision.results.get("sufficiency"))
        set_span_attributes(
            span,
            {
                "grader.invoked": True,
                "model_name": ctx.config.backends.decision_model,
                "latency_ms": latency_ms,
                "jev.sufficiency_choice": choice,
            },
        )
        return {"sufficiency_status": choice}


async def expand_neighbors(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    chunks = list(state.get("retrieved_chunks") or [])
    with start_span(
        "query.expand", **state_attributes(state, ctx), chunks=len(chunks)
    ) as span:
        if not chunks:
            set_span_attributes(span, {"neighbors_added": 0, "chunks_after": 0})
            return {"retrieved_chunks": [], "sufficiency_status": "sufficient"}

        collection_id = state["active_collection_id"]
        existing_ids = {chunk["chunk_id"] for chunk in chunks}
        doc_order: dict[str, int] = {}
        existing_by_doc: dict[str, list[RetrievedChunk]] = {}
        for rank, chunk in enumerate(chunks):
            doc_id = chunk["doc_id"]
            doc_order.setdefault(doc_id, rank)
            existing_by_doc.setdefault(doc_id, []).append(chunk)

        requested_by_doc: dict[str, set[int]] = {}
        for chunk in chunks[:NEIGHBOR_TOP_CHUNKS]:
            doc_id = chunk["doc_id"]
            index = int(chunk["chunk_index"])
            wanted = requested_by_doc.setdefault(doc_id, set())
            if index - 1 >= 0:
                wanted.add(index - 1)
            wanted.add(index + 1)

        added_ids: list[str] = []
        existing_index: dict[str, RetrievedChunk] = {
            chunk["chunk_id"]: chunk for chunk in chunks
        }
        merged_by_doc: dict[str, dict[str, RetrievedChunk]] = {
            doc_id: {chunk["chunk_id"]: chunk for chunk in doc_chunks}
            for doc_id, doc_chunks in existing_by_doc.items()
        }
        for doc_id, indices in requested_by_doc.items():
            tenant_id = normalize_tenant_id(state.get("tenant_id"))
            try:
                neighbors = await ctx.search.get_neighbor_chunks(
                    collection_id, doc_id, sorted(indices), tenant_id=tenant_id
                )
            except TypeError:
                # Backends predating tenant support take no tenant kwarg; the post-filter
                # below still enforces isolation for their results.
                neighbors = await ctx.search.get_neighbor_chunks(
                    collection_id, doc_id, sorted(indices)
                )
            neighbors = [
                neighbor
                for neighbor in neighbors
                if normalize_tenant_id(neighbor.get("tenant_id")) == tenant_id
            ]
            as_of = normalize_as_of(state.get("as_of"))
            if as_of:
                neighbors = [
                    neighbor
                    for neighbor in neighbors
                    if is_effective_at(
                        neighbor.get("effective_from", ""),
                        neighbor.get("effective_until", ""),
                        as_of,
                    )
                ]
            for neighbor in neighbors:
                chunk_id = neighbor["chunk_id"]
                if chunk_id in existing_ids:
                    merged_by_doc[doc_id][chunk_id] = existing_index.get(chunk_id, neighbor)
                    continue
                merged_by_doc[doc_id][chunk_id] = neighbor
                added_ids.append(chunk_id)

        merged: list[RetrievedChunk] = []
        for doc_id in sorted(merged_by_doc, key=lambda key: doc_order.get(key, 10**9)):
            doc_chunks = sorted(
                merged_by_doc[doc_id].values(), key=lambda chunk: int(chunk["chunk_index"])
            )
            merged.extend(doc_chunks)

        set_span_attributes(
            span,
            {"neighbors_added": len(added_ids), "chunks_after": len(merged)},
        )
        return {
            "retrieved_chunks": merged,
            "expand_chunk_ids": added_ids,
            "sufficiency_status": "sufficient",
        }


def _parse_reformulated_queries(raw: str, fallback: str) -> list[str]:
    queries: list[str] = []
    start = raw.find("[")
    end = raw.rfind("]")
    if start != -1 and end > start:
        try:
            decoded = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, list):
            queries = [str(item).strip().strip('"') for item in decoded if str(item).strip()]
    if not queries:
        for line in raw.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"')
            if cleaned:
                queries.append(cleaned)
    deduped: list[str] = []
    for query in queries:
        if query and query not in deduped:
            deduped.append(query)
    deduped = deduped[:3]
    return deduped or [fallback]


async def reformulate_query(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    standalone = state.get("standalone_query") or state["user_message"]
    previous_queries = list(state.get("search_queries") or [standalone])
    loops = int(state.get("search_loops") or 0)
    with start_span(
        "query.reformulate",
        **state_attributes(state, ctx),
        search_loops=loops,
    ) as span:
        prompt = ctx.render_prompt(
            ctx.config.prompts.reformulator,
            previous_queries=previous_queries,
            sufficiency_reason=state.get("sufficiency_status") or "insufficient",
            standalone_query=standalone,
        )
        started = time.perf_counter()
        raw = await ctx.llm.chat(
            [{"role": "user", "content": prompt}],
            model=ctx.config.models.reformulator,
            temperature=0.0,
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000))
        queries = _parse_reformulated_queries(raw, standalone)
        set_span_attributes(
            span,
            {
                "model_name": ctx.config.models.reformulator,
                "latency_ms": latency_ms,
                "search_loops": loops + 1,
                "queries": len(queries),
                **token_attributes(prompt, raw),
            },
        )
        return {
            "search_queries": queries,
            "search_loops": loops + 1,
        }
