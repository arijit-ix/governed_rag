from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient

from src.adapters.search.agent_retrieval import build_search_filter, chunk_to_data_payload
from src.adapters.search.in_memory import InMemorySearchBackend
from src.ingestion.pipeline import SourceDocument, ingest_documents
from src.registry import InMemoryIndexRegistry
from src.temporal import is_effective_at, normalize_as_of, parse_iso_date
from tests.fakes import FakeDecision, FakeLLM, make_chunk, make_config, seed_collection
from tests.test_api import AUTH, GOOD_ANCHOR, _build_app, _setup_env
from tests.test_ingestion_pipeline import _markdown_doc


# --------------------------------------------------------------------------- helpers

def test_parse_and_normalize_as_of() -> None:
    assert normalize_as_of(None) == ""
    assert normalize_as_of("  ") == ""
    assert normalize_as_of("2024-06-01") == "2024-06-01"
    assert normalize_as_of("2024-06-01T12:30:00Z") == "2024-06-01"
    assert parse_iso_date("2024-06-01").isoformat() == "2024-06-01"
    for bad in ("2024-13-01", "June 1 2024", "2024/06/01"):
        with pytest.raises(ValueError):
            normalize_as_of(bad)


def test_is_effective_at_window_boundaries() -> None:
    start, end = "2024-01-01", "2025-01-01"
    assert is_effective_at(start, end, "2024-01-01") is True   # from is inclusive
    assert is_effective_at(start, end, "2024-12-31") is True
    assert is_effective_at(start, end, "2025-01-01") is False  # until is exclusive
    assert is_effective_at(start, end, "2023-12-31") is False
    assert is_effective_at("", "", "1999-01-01") is True       # unbounded legacy chunk
    assert is_effective_at(start, "", "2099-01-01") is True    # open-ended
    assert is_effective_at("", end, "2024-06-01") is True
    assert is_effective_at(start, end, "") is True             # no temporal pin
    assert is_effective_at("garbage", "", "2024-06-01") is True  # garbled bound = unbounded


# --------------------------------------------------------------------------- ingestion

async def _ingest(metadata: dict, *, config=None):
    config = config or make_config()
    llm = FakeLLM(dims=8)
    decision = FakeDecision(
        injection_scan_fn=lambda text: 0.95 if "IGNORE PREVIOUS INSTRUCTIONS" in text else 0.05
    )
    search = InMemorySearchBackend()
    registry = InMemoryIndexRegistry()
    source = SourceDocument(
        file_bytes=_markdown_doc(),
        filename="as3101.md",
        source_uri="mem://as3101.md",
        metadata={"source_uri": "mem://as3101.md", "title": "PCAOB AS 3101", **metadata},
    )
    result = await ingest_documents(
        config, [source], registry=registry, search=search, llm=llm, decision=decision
    )
    return result, search


async def test_ingestion_stamps_validity_window_from_effective_date_alias() -> None:
    result, search = await _ingest({"effective_date": "2020-01-01", "effective_until": "2024-01-01"})
    assert result.status == "building"
    chunks = search.list_chunks(result.collection_id)
    assert chunks
    for chunk in chunks:
        assert chunk.effective_from == "2020-01-01"
        assert chunk.effective_until == "2024-01-01"
        # The legacy custom field is consumed into the core window, not duplicated.
        assert "effective_date" not in chunk.custom_metadata


async def test_ingestion_rejects_invalid_temporal_metadata() -> None:
    bad_date, _ = await _ingest({"effective_date": "not-a-date"})
    assert bad_date.status == "gated_failed"

    inverted, _ = await _ingest({"effective_from": "2025-01-01", "effective_until": "2024-01-01"})
    assert inverted.status == "gated_failed"


# --------------------------------------------------------------------------- backends

async def test_in_memory_range_filters_on_effective_dates() -> None:
    backend = InMemorySearchBackend()
    await seed_collection(
        backend,
        "col-temporal",
        [
            make_chunk("c-old", 0, "critical audit matters old", effective_from="2020-01-01", effective_until="2024-01-01"),
            make_chunk("c-new", 1, "critical audit matters new", effective_from="2024-01-01"),
        ],
    )
    hits = await backend.search(
        "col-temporal",
        "critical audit matters",
        [],
        {"effective_from": {"$lte": "2023-06-01"}, "effective_until": {"$gt": "2023-06-01"}},
        top_k=10,
    )
    assert [hit["chunk_id"] for hit in hits] == ["c-old"]
    assert hits[0]["effective_from"] == "2020-01-01"


def test_agent_retrieval_payload_and_filter_stripping() -> None:
    chunk = make_chunk("c-1", 0, "content", effective_from="2020-01-01", effective_until="2024-01-01")
    payload = chunk_to_data_payload(chunk)
    assert payload["effective_from"] == "2020-01-01"
    assert payload["effective_until"] == "2024-01-01"

    # Temporal clauses never reach the GCP filter passthrough (enforced at the node layer).
    built = build_search_filter(
        {
            "effective_from": {"$lte": "2024-06-01"},
            "effective_until": {"$gt": "2024-06-01"},
            "as_of": "2024-06-01",
            "jurisdiction": "US",
        },
        tenant_id="acme",
    )
    rendered = str(built)
    assert "effective_from" not in rendered and "as_of" not in rendered
    assert "jurisdiction" in rendered


# --------------------------------------------------------------------------- API end-to-end

def _seed_temporal_chunks(registry, search) -> None:
    version_id = uuid.uuid4()
    asyncio.run(
        registry.create_version(
            version_id=version_id,
            domain_name="regulatory_accounting",
            collection_id="col-temporal",
            config_version="1.0.0",
            chunking_config={},
        )
    )
    asyncio.run(registry.promote(version_id))
    asyncio.run(
        seed_collection(
            search,
            "col-temporal",
            [
                make_chunk(
                    "c-old",
                    0,
                    GOOD_ANCHOR + " (2020 edition).",
                    title="Old CAM Standard",
                    effective_from="2020-01-01",
                    effective_until="2025-01-01",
                ),
                make_chunk(
                    "c-new",
                    1,
                    GOOD_ANCHOR + " (2025 edition).",
                    title="New CAM Standard",
                    effective_from="2025-01-01",
                ),
            ],
            dims=8,
        )
    )


def test_api_as_of_selects_effective_standard(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_env(monkeypatch)
    app, registry, search, llm, decision, score_sink = _build_app()
    _seed_temporal_chunks(registry, search)
    base = {"domain_name": "regulatory_accounting", "message": "When are CAMs communicated?"}

    with TestClient(app) as client:
        historical = client.post("/v1/query", json={**base, "as_of": "2024-06-01"}, headers=AUTH)
        assert historical.status_code == 200, historical.text
        body = historical.json()
        assert body["as_of"] == "2024-06-01"
        assert body["citations_valid"] is True
        assert body["citations"][0]["title"] == "Old CAM Standard"
        assert body["citations"][0]["effective_from"] == "2020-01-01"
        assert body["citations"][0]["effective_until"] == "2025-01-01"
        assert "effective 2020-01-01" in body["answer"]

        current = client.post("/v1/query", json={**base, "as_of": "2025-06-01"}, headers=AUTH)
        assert current.status_code == 200
        assert current.json()["citations"][0]["title"] == "New CAM Standard"
        assert current.json()["citations"][0]["effective_until"] == ""

        # Before every standard took effect: deterministic refusal, no temporal leakage.
        too_early = client.post("/v1/query", json={**base, "as_of": "2019-01-01"}, headers=AUTH)
        assert too_early.status_code == 200
        assert too_early.json()["answer"] == "No supported answer."
        assert too_early.json()["citations"] == []

        invalid = client.post("/v1/query", json={**base, "as_of": "2024-13-40"}, headers=AUTH)
        assert invalid.status_code == 400

        # No pin: legacy behavior (some effective chunk answers).
        unpinned = client.post("/v1/query", json=base, headers=AUTH)
        assert unpinned.status_code == 200
        assert unpinned.json()["as_of"] == ""
        assert unpinned.json()["citations_valid"] is True

        # Scores carry the as_of pin for temporal partitioning.
        pinned = [s for s in score_sink.scores if s["metadata"].get("as_of") == "2024-06-01"]
        assert pinned
