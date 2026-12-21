"""Shared chunk construction helpers (specs/02 §2-3)."""

from __future__ import annotations

import uuid
from typing import Any

from src.ingestion.ir import Block, Chunk, ParsedDocument

_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def chunk_id_for(doc_id: str, chunk_index: int) -> str:
    """Deterministic RFC-1035-compatible chunk id (usable as a Data Object id)."""
    return f"c-{uuid.uuid5(_NAMESPACE, f'{doc_id}:{chunk_index}').hex[:24]}"


def custom_metadata_from_doc(doc: ParsedDocument) -> dict[str, Any]:
    custom = doc.metadata.get("custom_metadata")
    if isinstance(custom, dict):
        return dict(custom)
    return {}


def page_numbers_for(blocks: list[Block]) -> list[int]:
    return sorted({block.page_number for block in blocks if block.page_number is not None})


def finalize_chunks(doc_id: str, chunks: list[Chunk]) -> list[Chunk]:
    """Assign sequential `chunk_index` values and deterministic `chunk_id`s."""
    finalized: list[Chunk] = []
    for index, chunk in enumerate(chunks):
        finalized.append(
            chunk.model_copy(
                update={"chunk_index": index, "chunk_id": chunk_id_for(doc_id, index)}
            )
        )
    return finalized
