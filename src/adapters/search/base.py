"""Pluggable search backend protocol (specs/04 §2.1)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.ingestion.ir import Chunk
from src.query.state import RetrievedChunk


@runtime_checkable
class SearchBackend(Protocol):
    async def create_index(
        self, collection_id: str, dimensions: int, custom_fields: list[dict[str, Any]]
    ) -> None: ...

    async def delete_index(self, collection_id: str) -> None: ...

    async def upsert_chunks(
        self, collection_id: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    async def search(
        self,
        collection_id: str,
        query: str,
        query_vector: list[float],
        filters: dict[str, Any],
        top_k: int = 50,
    ) -> list[RetrievedChunk]: ...

    async def get_neighbor_chunks(
        self,
        collection_id: str,
        doc_id: str,
        chunk_indices: list[int],
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]: ...
