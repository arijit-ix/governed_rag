"""In-memory SearchBackend for fast, credential-free unit tests (specs/04 §2.1)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from src.ingestion.ir import Chunk
from src.query.state import RetrievedChunk
from src.tenancy import normalize_tenant_id

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class _Record:
    chunk: Chunk
    vector: list[float]
    tokens: frozenset[str]


def _tokenize(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _field_value(chunk: Chunk, field: str) -> Any:
    if field in Chunk.model_fields:
        return getattr(chunk, field)
    return chunk.custom_metadata.get(field)


def _matches_filters(chunk: Chunk, filters: dict[str, Any]) -> bool:
    if not filters:
        return True
    if "$and" in filters:
        clauses = filters["$and"]
        if not isinstance(clauses, list):
            return False
        return all(
            _matches_filters(chunk, clause) for clause in clauses if isinstance(clause, dict)
        )
    for field, condition in filters.items():
        value = _field_value(chunk, field)
        if isinstance(condition, dict):
            if "$eq" in condition and value != condition["$eq"]:
                return False
            if "$ne" in condition and value == condition["$ne"]:
                return False
            if "$in" in condition and value not in condition["$in"]:
                return False
            # Range operators compare ISO strings lexicographically (dates) or numerically.
            for op in ("$lt", "$lte", "$gt", "$gte"):
                if op not in condition:
                    continue
                if value is None or value == "":
                    return False
                try:
                    if op == "$lt" and not str(value) < str(condition[op]):
                        return False
                    if op == "$lte" and not str(value) <= str(condition[op]):
                        return False
                    if op == "$gt" and not str(value) > str(condition[op]):
                        return False
                    if op == "$gte" and not str(value) >= str(condition[op]):
                        return False
                except TypeError:
                    return False
        elif value != condition:
            return False
    return True


def _as_retrieved(chunk: Chunk, rerank_score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        tenant_id=normalize_tenant_id(chunk.tenant_id),
        effective_from=chunk.effective_from or "",
        effective_until=chunk.effective_until or "",
        chunk_index=chunk.chunk_index,
        title=chunk.title,
        section_path=list(chunk.section_path),
        page_numbers=list(chunk.page_numbers),
        content=chunk.content,
        rerank_score=float(rerank_score),
    )


class InMemorySearchBackend:
    """Cosine + keyword-filter mock implementing the `SearchBackend` protocol.

    Quarantined chunks (`has_injection=True`) are never returned by `search()` or
    `get_neighbor_chunks()`, mirroring the hardcoded `has_injection == false` clause required
    of the production Agent Retrieval backend.
    """

    def __init__(self) -> None:
        self._records: dict[str, dict[str, _Record]] = {}
        self._dimensions: dict[str, int] = {}
        self._custom_fields: dict[str, list[dict[str, Any]]] = {}

    async def create_index(
        self, collection_id: str, dimensions: int, custom_fields: list[dict[str, Any]]
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        existing = self._dimensions.get(collection_id)
        if existing is not None and existing != dimensions:
            raise ValueError(
                f"Collection {collection_id!r} already exists with {existing} dimensions"
            )
        self._records.setdefault(collection_id, {})
        self._dimensions[collection_id] = dimensions
        self._custom_fields[collection_id] = list(custom_fields)

    async def delete_index(self, collection_id: str) -> None:
        self._records.pop(collection_id, None)
        self._dimensions.pop(collection_id, None)
        self._custom_fields.pop(collection_id, None)

    async def upsert_chunks(
        self, collection_id: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        if collection_id not in self._records:
            raise KeyError(f"Unknown collection: {collection_id}")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        expected = self._dimensions[collection_id]
        records = self._records[collection_id]
        for chunk, vector in zip(chunks, embeddings, strict=True):
            if len(vector) != expected:
                raise ValueError(
                    f"Embedding for {chunk.chunk_id!r} has {len(vector)} dims, expected {expected}"
                )
            records[chunk.chunk_id] = _Record(
                chunk=chunk, vector=list(vector), tokens=_tokenize(chunk.content)
            )

    async def search(
        self,
        collection_id: str,
        query: str,
        query_vector: list[float],
        filters: dict[str, Any],
        top_k: int = 50,
    ) -> list[RetrievedChunk]:
        records = self._records.get(collection_id)
        if records is None:
            raise KeyError(f"Unknown collection: {collection_id}")
        query_tokens = _tokenize(query)
        scored: list[tuple[float, Chunk]] = []
        for record in records.values():
            chunk = record.chunk
            if chunk.has_injection:
                continue
            if not _matches_filters(chunk, filters):
                continue
            if query_vector:
                score = _cosine(query_vector, record.vector)
            else:
                score = _jaccard(query_tokens, record.tokens)
            scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [_as_retrieved(chunk, score) for score, chunk in scored[:top_k]]

    async def get_neighbor_chunks(
        self,
        collection_id: str,
        doc_id: str,
        chunk_indices: list[int],
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        records = self._records.get(collection_id)
        if records is None:
            raise KeyError(f"Unknown collection: {collection_id}")
        wanted = set(chunk_indices)
        tenant = normalize_tenant_id(tenant_id) if tenant_id is not None else None
        matches = [
            record.chunk
            for record in records.values()
            if record.chunk.doc_id == doc_id
            and record.chunk.chunk_index in wanted
            and not record.chunk.has_injection
            and (tenant is None or normalize_tenant_id(record.chunk.tenant_id) == tenant)
        ]
        matches.sort(key=lambda chunk: chunk.chunk_index)
        return [_as_retrieved(chunk, 0.0) for chunk in matches]

    def list_chunks(self, collection_id: str) -> list[Chunk]:
        """Return every stored chunk (including quarantined ones) for local evaluation."""
        records = self._records.get(collection_id)
        if records is None:
            raise KeyError(f"Unknown collection: {collection_id}")
        return [record.chunk for record in records.values()]
