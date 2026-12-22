"""HTTP request/response schemas (specs/03 §4, specs/04 §5)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    domain_name: str = Field(min_length=1)
    message: str = Field(min_length=1)
    # Optional echo of the authenticated tenant; a mismatch is rejected 403 (Phase 3).
    tenant_id: str | None = None
    # Optional ISO date pin: only standards effective at this date may answer (Phase 3).
    as_of: str | None = None
    conversation_history: list[ChatTurn] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)


class CitationPayload(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    tenant_id: str = "default"
    effective_from: str = ""
    effective_until: str = ""
    title: str
    section_path: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    anchor_phrase: str


class QueryResponse(BaseModel):
    trace_id: str
    tenant_id: str = "default"
    as_of: str = ""
    answer: str
    citations: list[CitationPayload] = Field(default_factory=list)
    citations_valid: bool
    refusal_reason: str | None = None
    latency_ms: int
