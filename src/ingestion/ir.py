"""Canonical Intermediate Representation (specs/02 §2)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Block(BaseModel):
    block_id: str
    block_type: Literal["heading", "paragraph", "list", "code"]
    text: str
    heading_level: int | None = None  # 1..6 when block_type == "heading"
    section_path: list[str] = Field(default_factory=list)
    page_number: int | None = None  # Populated for PDF; None for MD/HTML/DOCX
    char_start: int  # Offset in ParsedDocument.full_text
    char_end: int


class ParsedDocument(BaseModel):
    doc_id: str
    source_uri: str
    mime_type: str
    title: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    full_text: str
    blocks: list[Block]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str = "default"  # Owning tenant; stamped at ingestion, hardcoded in search filters
    effective_from: str = ""  # ISO date, inclusive; "" = open-ended (temporal validity window)
    effective_until: str = ""  # ISO date, exclusive; "" = open-ended
    title: str  # Denormalized from ParsedDocument.title for Data Object payloads
    chunk_index: int  # Sequential 0..N-1 per doc (powers neighbor expansion)
    parent_id: str | None = None  # Reserved for future hierarchical chunkers
    section_path: list[str]
    page_numbers: list[int] = Field(default_factory=list)
    char_start: int
    char_end: int
    content: str
    token_count: int
    has_injection: bool = False
    injection_score: float = 0.0
    custom_metadata: dict[str, Any] = Field(default_factory=dict)
