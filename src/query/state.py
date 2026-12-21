"""LangGraph query state (specs/03 §1)."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    tenant_id: str
    effective_from: str
    effective_until: str
    chunk_index: int
    title: str
    section_path: list[str]
    page_numbers: list[int]
    content: str
    rerank_score: float


class CitationError(TypedDict):
    chunk_id: str
    anchor_phrase: str
    best_score: float
    reason: Literal["unknown_chunk_id", "low_similarity", "malformed_marker"]


class QueryState(TypedDict):
    # Input & Session (resolved once at the FastAPI entry layer)
    trace_id: str
    tenant_id: str  # Authenticated tenant; drives collection resolution + search filters
    as_of: str  # ISO date pin for temporal queries; "" = no temporal filter
    domain_name: str
    active_version_id: str  # Used for OTEL / evals
    active_collection_id: str  # Used for every SearchBackend call
    user_message: str
    conversation_history: list[dict[str, str]]
    filters: dict[str, Any]
    start_time_ms: int

    # Contextualization & System 1 Front-Door Gate
    standalone_query: str
    is_injection: bool
    injection_prob: float
    domain_route: Literal["in_domain", "out_of_domain", "chitchat"]
    route_confidence: float
    needs_retrieval: bool  # Initialized True on turn 1; Jev Noul only asked on turns 2+

    # Corrective Retrieval Loop
    search_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    seen_chunk_ids: list[str]
    sufficiency_status: Literal["sufficient", "needs_expansion", "insufficient"]
    expand_chunk_ids: list[str]
    search_loops: int

    # Single-Step Generation & Deterministic Citation Loop
    draft_answer: str
    citation_errors: list[CitationError]
    citation_retries: int
    final_answer: str
    citations_valid: bool
    refusal_reason: str | None
