"""Shared helpers for building canonical `ParsedDocument` IR (specs/02 §2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal

from src.ingestion.ir import Block, ParsedDocument

BlockType = Literal["heading", "paragraph", "list", "code"]


@dataclass
class BlockDraft:
    block_type: BlockType
    text: str
    section_path: list[str]
    heading_level: int | None = None
    page_number: int | None = None


def build_parsed_document(
    drafts: list[BlockDraft],
    *,
    doc_id: str,
    source_uri: str,
    mime_type: str,
    title: str,
    metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Normalize block text into `full_text` and compute exact character offsets.

    `full_text` is the canonical concatenation of non-empty blocks separated by a blank line;
    `Block.char_start` / `char_end` always index into it.
    """
    normalized: list[BlockDraft] = []
    for draft in drafts:
        text = draft.text.strip()
        if not text:
            continue
        normalized.append(
            BlockDraft(
                block_type=draft.block_type,
                text=text,
                section_path=[part.strip() for part in draft.section_path if part.strip()],
                heading_level=draft.heading_level,
                page_number=draft.page_number,
            )
        )

    separator = "\n\n"
    parts: list[str] = []
    blocks: list[Block] = []
    cursor = 0
    for draft in normalized:
        start = cursor
        end = start + len(draft.text)
        blocks.append(
            Block(
                block_id=f"b{len(blocks):04d}",
                block_type=draft.block_type,
                text=draft.text,
                heading_level=draft.heading_level,
                section_path=draft.section_path,
                page_number=draft.page_number,
                char_start=start,
                char_end=end,
            )
        )
        parts.append(draft.text)
        cursor = end + len(separator)

    resolved_title = title.strip() or source_uri.rsplit("/", 1)[-1] or doc_id
    return ParsedDocument(
        doc_id=doc_id,
        source_uri=source_uri,
        mime_type=mime_type,
        title=resolved_title,
        metadata=dict(metadata or {}),
        full_text=separator.join(parts),
        blocks=blocks,
    )


def resolve_doc_id(metadata: dict[str, Any], file_bytes: bytes) -> str:
    explicit = metadata.get("doc_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    return hashlib.sha256(file_bytes).hexdigest()[:16]
