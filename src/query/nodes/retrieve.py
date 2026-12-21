"""Node 3: Hybrid search + LiteLLM rerank (specs/03 §2)."""

from __future__ import annotations

import time
from typing import Any

from src.adapters.observability.tracing import set_span_attributes, start_span
from src.query.context import QueryContext
from src.query.nodes.telemetry import state_attributes
from src.query.state import QueryState, RetrievedChunk
from src.temporal import is_effective_at, normalize_as_of
from src.tenancy import normalize_tenant_id


def _with_score(chunk: RetrievedChunk, score: float) -> RetrievedChunk:
    updated: RetrievedChunk = dict(chunk)  # type: ignore[assignment]
    updated["rerank_score"] = float(score)
    return updated


async def retrieve(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    standalone = state.get("standalone_query") or state["user_message"]
    queries = list(state.get("search_queries") or [standalone]) or [standalone]
    seen = set(state.get("seen_chunk_ids") or [])
    existing = state.get("retrieved_chunks") or []
    candidates: dict[str, RetrievedChunk] = {
        chunk["chunk_id"]: dict(chunk) for chunk in existing  # type: ignore[misc]
    }
    new_seen = set(seen)
    top_k_initial = ctx.config.retrieval.top_k_initial

    with start_span(
        "query.retrieve",
        **state_attributes(state, ctx),
        top_k_initial=top_k_initial,
        top_k_rerank=ctx.config.retrieval.top_k_rerank,
        search_loops=int(state.get("search_loops") or 0),
    ) as span:
        started = time.perf_counter()
        search_hits = 0
        embed_latency_ms = 0
        for query in queries:
            embed_start = time.perf_counter()
            vectors = await ctx.llm.embed([query], input_type="query")
            embed_latency_ms += int(round((time.perf_counter() - embed_start) * 1000))
            query_vector = vectors[0] if vectors else []
            # Tenant isolation: the authenticated tenant from state overwrites any
            # caller-supplied tenant filter, and backends hardcode the same clause.
            tenant_id = normalize_tenant_id(state.get("tenant_id"))
            as_of = normalize_as_of(state.get("as_of"))
            search_filters = dict(state.get("filters") or {})
            search_filters.pop("tenant_id", None)
            # Temporal eligibility is enforced here (portable across backends); never
            # forward date clauses a backend filter language may not support.
            for temporal_key in ("effective_from", "effective_until", "as_of"):
                search_filters.pop(temporal_key, None)
            search_filters["tenant_id"] = {"$eq": tenant_id}
            hits = await ctx.search.search(
                state["active_collection_id"],
                query,
                query_vector,
                search_filters,
                top_k=top_k_initial,
            )
            # Defense in depth: drop foreign-tenant hits a backend might return anyway
            # (legacy payloads without tenant_id count as the default tenant).
            hits = [
                hit
                for hit in hits
                if normalize_tenant_id(hit.get("tenant_id")) == tenant_id
            ]
            if as_of:
                hits = [
                    hit
                    for hit in hits
                    if is_effective_at(
                        hit.get("effective_from", ""), hit.get("effective_until", ""), as_of
                    )
                ]
            search_hits += len(hits)
            for hit in hits:
                chunk_id = hit["chunk_id"]
                if chunk_id in seen:
                    continue
                new_seen.add(chunk_id)
                if chunk_id not in candidates:
                    candidates[chunk_id] = hit

        if not candidates:
            set_span_attributes(
                span,
                {
                    "model_name": ctx.config.models.embedding,
                    "embedding_model": ctx.config.models.embedding,
                    "latency_ms": int(round((time.perf_counter() - started) * 1000)),
                    "embed_latency_ms": embed_latency_ms,
                    "search_hits": search_hits,
                    "candidates": 0,
                    "rerank.top1_score": 0.0,
                },
            )
            return {
                "retrieved_chunks": [],
                "seen_chunk_ids": sorted(new_seen),
                "search_queries": queries,
            }

        candidate_list = list(candidates.values())
        top_k_rerank = ctx.config.retrieval.top_k_rerank
        rerank_started = time.perf_counter()
        reranked = await ctx.llm.rerank(
            standalone,
            [chunk["content"] for chunk in candidate_list],
            top_n=top_k_rerank,
        )
        rerank_latency_ms = int(round((time.perf_counter() - rerank_started) * 1000))

        merged: list[RetrievedChunk] = []
        used_indices: set[int] = set()
        for item in sorted(reranked, key=lambda result: result.relevance_score, reverse=True):
            if item.index < 0 or item.index >= len(candidate_list) or item.index in used_indices:
                continue
            used_indices.add(item.index)
            merged.append(_with_score(candidate_list[item.index], item.relevance_score))
            if len(merged) >= top_k_rerank:
                break

        if not merged:
            merged = [
                _with_score(chunk, chunk["rerank_score"])
                for chunk in sorted(
                    candidate_list,
                    key=lambda chunk: chunk.get("rerank_score", 0.0),
                    reverse=True,
                )[:top_k_rerank]
            ]

        top1 = max((float(chunk.get("rerank_score", 0.0)) for chunk in merged), default=0.0)
        set_span_attributes(
            span,
            {
                "model_name": ctx.config.models.reranker,
                "embedding_model": ctx.config.models.embedding,
                "embed_latency_ms": embed_latency_ms,
                "rerank_latency_ms": rerank_latency_ms,
                "latency_ms": int(round((time.perf_counter() - started) * 1000)),
                "search_hits": search_hits,
                "candidates": len(candidate_list),
                "reranked": len(merged),
                "rerank.top1_score": top1,
            },
        )
        return {
            "retrieved_chunks": merged,
            "seen_chunk_ids": sorted(new_seen),
            "search_queries": queries,
        }
