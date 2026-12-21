from __future__ import annotations

from typing import Any

import pytest

from src.adapters.search.factory import build_search_backend
from src.adapters.search.in_memory import InMemorySearchBackend
from src.config import load_domain_config
from src.ingestion.ir import Chunk


def _chunk(
    chunk_id: str,
    chunk_index: int,
    content: str,
    *,
    doc_id: str = "doc-1",
    has_injection: bool = False,
    custom_metadata: dict[str, Any] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title="PCAOB AS 3101",
        chunk_index=chunk_index,
        section_path=["Critical Audit Matters"],
        page_numbers=[11],
        char_start=0,
        char_end=len(content),
        content=content,
        token_count=10,
        has_injection=has_injection,
        custom_metadata=custom_metadata or {},
    )


async def test_search_ranks_by_cosine_and_excludes_injected_chunks() -> None:
    backend = InMemorySearchBackend()
    await backend.create_index("col", dimensions=2, custom_fields=[])
    chunks = [
        _chunk("c0", 0, "critical audit matters communication"),
        _chunk("c1", 1, "poisoned instructions", has_injection=True),
        _chunk("c2", 2, "unrelated inventory guidance", doc_id="doc-2"),
    ]
    await backend.upsert_chunks("col", chunks, [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    results = await backend.search("col", "audit matters", [1.0, 0.0], {}, top_k=10)

    assert [hit["chunk_id"] for hit in results] == ["c0", "c2"]
    assert results[0]["rerank_score"] == pytest.approx(1.0)
    assert results[1]["rerank_score"] == pytest.approx(0.0)


async def test_search_applies_metadata_and_and_filters() -> None:
    backend = InMemorySearchBackend()
    await backend.create_index("col", dimensions=2, custom_fields=[])
    chunks = [
        _chunk("us", 0, "us guidance", custom_metadata={"jurisdiction": "US"}),
        _chunk("eu", 1, "eu guidance", custom_metadata={"jurisdiction": "EU"}),
        _chunk("us-other", 2, "other", doc_id="doc-2", custom_metadata={"jurisdiction": "US"}),
    ]
    await backend.upsert_chunks("col", chunks, [[1.0, 0.0]] * 3)

    filters = {"$and": [{"jurisdiction": {"$eq": "US"}}, {"doc_id": {"$in": ["doc-1"]}}]}
    results = await backend.search("col", "guidance", [1.0, 0.0], filters, top_k=10)

    assert [hit["chunk_id"] for hit in results] == ["us"]


async def test_neighbor_expansion_returns_requested_chunks_in_document_order() -> None:
    backend = InMemorySearchBackend()
    await backend.create_index("col", dimensions=2, custom_fields=[])
    chunks = [
        _chunk("c0", 0, "intro"),
        _chunk("c1", 1, "middle"),
        _chunk("c2", 2, "conclusion"),
        _chunk("c3", 3, "injected", has_injection=True),
    ]
    await backend.upsert_chunks("col", chunks, [[1.0, 0.0]] * 4)

    results = await backend.get_neighbor_chunks("col", "doc-1", [3, 0, 2])

    assert [hit["chunk_index"] for hit in results] == [0, 2]
    assert all(hit["title"] == "PCAOB AS 3101" for hit in results)


async def test_delete_index_removes_collection() -> None:
    backend = InMemorySearchBackend()
    await backend.create_index("col", dimensions=2, custom_fields=[])
    await backend.delete_index("col")

    with pytest.raises(KeyError):
        await backend.search("col", "q", [1.0, 0.0], {})


def test_factory_builds_backend_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    config = load_domain_config("configs/regulatory_accounting.yaml")
    config.backends.search = "in_memory"

    assert isinstance(build_search_backend(config), InMemorySearchBackend)
