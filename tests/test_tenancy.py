from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.adapters.observability.postgres_exporter import _span_to_row
from src.adapters.observability.scores import PostgresScoreSink
from src.adapters.search.agent_retrieval import (
    build_neighbor_filter,
    build_search_filter,
    chunk_to_data_payload,
    tenant_id_from_filters,
)
from src.adapters.search.in_memory import InMemorySearchBackend
from src.api.auth import require_api_key
from src.ingestion.pipeline import SourceDocument, generate_collection_id, ingest_documents
from src.registry import InMemoryIndexRegistry, PostgresIndexRegistry
from src.tenancy import DEFAULT_TENANT_ID, normalize_tenant_id, tenant_slug
from tests.fakes import FakeDecision, FakeLLM, make_chunk, make_config, seed_collection
from tests.test_api import GOOD_ANCHOR, _build_app
from tests.test_ingestion_pipeline import _markdown_doc

ROOT = Path(__file__).resolve().parents[1]
ACME = {"Authorization": "Bearer acme-key"}
GLOBEX = {"Authorization": "Bearer globex-key"}
LEGACY = {"Authorization": "Bearer test-key"}


def _tenant_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.api.auth.load_dotenv", lambda: None)
    monkeypatch.setattr("src.api.main.load_dotenv", lambda: None)
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv(
        "TENANT_API_KEYS_JSON", json.dumps({"acme": "acme-key", "globex": "globex-key"})
    )


# --------------------------------------------------------------------------- tenancy helpers

def test_normalize_tenant_id_defaults_and_validates() -> None:
    assert normalize_tenant_id(None) == DEFAULT_TENANT_ID
    assert normalize_tenant_id("") == DEFAULT_TENANT_ID
    assert normalize_tenant_id("  acme  ") == "acme"
    assert normalize_tenant_id("tenant-1_eu.v2") == "tenant-1_eu.v2"
    for bad in ("acme corp", "acme!", "-acme", "a" * 65):
        with pytest.raises(ValueError):
            normalize_tenant_id(bad)
    assert tenant_slug("acme") == "acme"
    assert tenant_slug("Tenant_1.EU") == "tenant-1-eu"


def test_generate_collection_id_isolates_non_default_tenants() -> None:
    version_id = uuid.uuid4()
    default_id = generate_collection_id("regulatory_accounting", version_id)
    assert default_id == f"col-regulatory-accounting-{version_id.hex[:8]}"
    acme_id = generate_collection_id("regulatory_accounting", version_id, "acme")
    assert acme_id.startswith("col-acme-regulatory-accountin-")
    assert acme_id.endswith(version_id.hex[:8])
    assert acme_id != default_id


# --------------------------------------------------------------------------- registry isolation

async def test_in_memory_registry_isolates_tenants() -> None:
    registry = InMemoryIndexRegistry()

    def kwargs(collection: str, tenant: str) -> dict:
        return {
            "version_id": uuid.uuid4(),
            "domain_name": "regulatory_accounting",
            "tenant_id": tenant,
            "collection_id": collection,
            "config_version": "1.0.0",
            "chunking_config": {},
        }

    acme_v1, acme_v2, globex_v1, default_v1 = (
        kwargs("col-acme-1", "acme"),
        kwargs("col-acme-2", "acme"),
        kwargs("col-globex-1", "globex"),
        kwargs("col-default-1", "default"),
    )
    for spec in (acme_v1, acme_v2, globex_v1, default_v1):
        await registry.create_version(**spec)

    await registry.promote(acme_v1["version_id"])
    await registry.promote(globex_v1["version_id"])
    await registry.promote(default_v1["version_id"])

    # One active version per tenant can coexist for the same domain.
    assert (await registry.get_active("regulatory_accounting", tenant_id="acme")).collection_id == "col-acme-1"
    assert (await registry.get_active("regulatory_accounting", tenant_id="globex")).collection_id == "col-globex-1"
    assert (await registry.get_active("regulatory_accounting")).collection_id == "col-default-1"

    # Promoting acme v2 archives only acme v1.
    await registry.promote(acme_v2["version_id"])
    assert (await registry.get_active("regulatory_accounting", tenant_id="acme")).collection_id == "col-acme-2"
    assert (await registry.get_active("regulatory_accounting", tenant_id="globex")).collection_id == "col-globex-1"
    old = await registry.get_version(acme_v1["version_id"])
    assert old.is_active is False and old.status == "archived"

    # Listing is tenant-scoped by default; tenant_id=None is the explicit all-tenants escape.
    assert {v.collection_id for v in await registry.list_versions("regulatory_accounting")} == {"col-default-1"}
    assert {v.collection_id for v in await registry.list_versions("regulatory_accounting", tenant_id="acme")} == {"col-acme-1", "col-acme-2"}
    assert len(await registry.list_versions("regulatory_accounting", tenant_id=None)) == 4


def test_postgres_registry_row_mapping_reads_tenant() -> None:
    mapping = {
        "version_id": uuid.uuid4(),
        "domain_name": "regulatory_accounting",
        "tenant_id": "acme",
        "collection_id": "col-acme-1",
        "ann_index_id": None,
        "config_version": "1.0.0",
        "chunking_config": "{}",
        "quality_report": "{}",
        "status": "building",
        "is_active": False,
        "created_at": datetime.now(UTC),
    }
    version = PostgresIndexRegistry._row_to_version(SimpleNamespace(_mapping=mapping))
    assert version.tenant_id == "acme"
    assert version.to_dict()["tenant_id"] == "acme"

    legacy = dict(mapping)
    del legacy["tenant_id"]
    assert PostgresIndexRegistry._row_to_version(SimpleNamespace(_mapping=legacy)).tenant_id == "default"


# --------------------------------------------------------------------------- auth

def test_require_api_key_binds_tenant_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _tenant_env(monkeypatch)
    assert require_api_key(authorization="Bearer acme-key", x_tenant_id=None) == "acme"
    assert require_api_key(authorization="Bearer globex-key", x_tenant_id="globex") == "globex"
    with pytest.raises(HTTPException) as mismatched:
        require_api_key(authorization="Bearer acme-key", x_tenant_id="globex")
    assert mismatched.value.status_code == 403
    with pytest.raises(HTTPException) as bad_key:
        require_api_key(authorization="Bearer nope", x_tenant_id=None)
    assert bad_key.value.status_code == 401


def test_require_api_key_legacy_key_defaults_and_honors_header(monkeypatch: pytest.MonkeyPatch) -> None:
    _tenant_env(monkeypatch)
    assert require_api_key(authorization="Bearer test-key", x_tenant_id=None) == "default"
    assert require_api_key(authorization="Bearer test-key", x_tenant_id="acme") == "acme"
    with pytest.raises(HTTPException) as invalid:
        require_api_key(authorization="Bearer test-key", x_tenant_id="bad tenant!")
    assert invalid.value.status_code == 400


def test_require_api_key_without_any_keys_is_500(monkeypatch: pytest.MonkeyPatch) -> None:
    _tenant_env(monkeypatch)
    monkeypatch.delenv("API_KEY")
    monkeypatch.delenv("TENANT_API_KEYS_JSON")
    with pytest.raises(HTTPException) as exc:
        require_api_key(authorization="Bearer anything", x_tenant_id=None)
    assert exc.value.status_code == 500
    assert "API_KEY" in exc.value.detail


def test_require_api_key_rejects_malformed_tenant_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    _tenant_env(monkeypatch)
    monkeypatch.setenv("TENANT_API_KEYS_JSON", "{not json")
    with pytest.raises(HTTPException) as exc:
        require_api_key(authorization="Bearer acme-key", x_tenant_id=None)
    assert exc.value.status_code == 500
    assert "TENANT_API_KEYS_JSON" in exc.value.detail


# --------------------------------------------------------------------------- search filters

def test_agent_retrieval_filters_hardcode_tenant() -> None:
    assert build_search_filter(None, tenant_id="acme") == {
        "$and": [
            {"has_injection": {"$eq": False}},
            {"tenant_id": {"$eq": "acme"}},
        ]
    }
    # Callers can never widen or redirect the tenant/injection clauses.
    widened = build_search_filter(
        {"tenant_id": {"$eq": "globex"}, "has_injection": {"$eq": True}, "jurisdiction": "US"},
        tenant_id="acme",
    )
    assert {"tenant_id": {"$eq": "acme"}} in widened["$and"]
    assert {"tenant_id": {"$eq": "globex"}} not in widened["$and"]
    assert {"has_injection": {"$eq": True}} not in widened["$and"]
    assert build_neighbor_filter("doc-1", tenant_id="acme") == {
        "$and": [
            {"doc_id": {"$eq": "doc-1"}},
            {"has_injection": {"$eq": False}},
            {"tenant_id": {"$eq": "acme"}},
        ]
    }
    assert tenant_id_from_filters({"tenant_id": {"$eq": "acme"}}) == "acme"
    assert tenant_id_from_filters({"$and": [{"tenant_id": {"$eq": "globex"}}]}) == "globex"
    assert tenant_id_from_filters({"jurisdiction": "US"}) is None


def test_chunk_payload_carries_tenant_and_reserves_field() -> None:
    chunk = make_chunk("c-1", 0, "content", tenant_id="acme")
    payload = chunk_to_data_payload(chunk)
    assert payload["tenant_id"] == "acme"
    assert "tenant_id" in {"tenant_id"}  # reserved core field, not custom metadata
    with pytest.raises(ValueError, match="core chunk field"):
        chunk_to_data_payload(
            make_chunk("c-2", 0, "content", custom_metadata={"tenant_id": "globex"})
        )


async def test_in_memory_search_and_neighbors_filter_by_tenant() -> None:
    backend = InMemorySearchBackend()
    await seed_collection(
        backend,
        "col-shared",
        [
            make_chunk("c-acme", 0, "critical audit matters acme", tenant_id="acme"),
            make_chunk("c-globex", 1, "critical audit matters globex", tenant_id="globex"),
        ],
    )
    hits = await backend.search(
        "col-shared",
        "critical audit matters",
        [],
        {"tenant_id": {"$eq": "acme"}},
        top_k=10,
    )
    assert [hit["chunk_id"] for hit in hits] == ["c-acme"]
    assert hits[0]["tenant_id"] == "acme"

    neighbors = await backend.get_neighbor_chunks("col-shared", "doc-1", [0, 1], tenant_id="globex")
    assert [n["chunk_id"] for n in neighbors] == ["c-globex"]


# --------------------------------------------------------------------------- ingestion stamping

async def test_ingestion_stamps_tenant_and_rejects_cross_tenant_source() -> None:
    config = make_config()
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
        metadata={"source_uri": "mem://as3101.md", "title": "PCAOB AS 3101"},
    )
    result = await ingest_documents(
        config,
        [source],
        registry=registry,
        search=search,
        llm=llm,
        decision=decision,
        tenant_id="acme",
    )
    assert result.tenant_id == "acme"
    assert result.collection_id.startswith("col-acme-")
    version = await registry.get_version(result.version_id)
    assert version.tenant_id == "acme"
    chunks = search.list_chunks(result.collection_id)
    assert chunks and all(chunk.tenant_id == "acme" for chunk in chunks)

    foreign = SourceDocument(
        file_bytes=_markdown_doc(),
        filename="as3101.md",
        source_uri="mem://as3101.md",
        metadata={"tenant_id": "globex"},
    )
    with pytest.raises(ValueError, match="declares tenant"):
        await ingest_documents(
            config,
            [foreign],
            registry=registry,
            search=search,
            llm=llm,
            decision=decision,
            tenant_id="acme",
        )


# --------------------------------------------------------------------------- API end-to-end

def _seed_tenant(app, registry, search, tenant: str, collection: str, title: str) -> uuid.UUID:
    version_id = uuid.uuid4()
    asyncio.run(
        registry.create_version(
            version_id=version_id,
            domain_name="regulatory_accounting",
            tenant_id=tenant,
            collection_id=collection,
            config_version="1.0.0",
            chunking_config={},
        )
    )
    asyncio.run(registry.promote(version_id))
    chunk = make_chunk(
        f"c-{tenant}",
        0,
        GOOD_ANCHOR + " in the auditor's report.",
        tenant_id=tenant,
        title=title,
    )
    asyncio.run(seed_collection(search, collection, [chunk], dims=8))
    return version_id


def test_api_query_resolves_collection_per_auth_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    _tenant_env(monkeypatch)
    app, registry, search, llm, decision, score_sink = _build_app()
    acme_version = _seed_tenant(app, registry, search, "acme", "col-acme", "Acme CAM Guide")
    _seed_tenant(app, registry, search, "globex", "col-globex", "Globex CAM Guide")

    payload = {"domain_name": "regulatory_accounting", "message": "When are CAMs communicated?"}
    with TestClient(app) as client:
        acme = client.post("/v1/query", json=payload, headers=ACME)
        assert acme.status_code == 200, acme.text
        assert acme.json()["tenant_id"] == "acme"
        assert acme.json()["citations"][0]["title"] == "Acme CAM Guide"

        globex = client.post("/v1/query", json=payload, headers=GLOBEX)
        assert globex.status_code == 200
        assert globex.json()["tenant_id"] == "globex"
        assert globex.json()["citations"][0]["title"] == "Globex CAM Guide"

        # Legacy key without a tenant header resolves the default tenant: none active -> 404.
        assert client.post("/v1/query", json=payload, headers=LEGACY).status_code == 404
        # Legacy key + tenant header routes to acme.
        routed = client.post(
            "/v1/query", json=payload, headers={**LEGACY, "X-Tenant-ID": "acme"}
        )
        assert routed.status_code == 200
        assert routed.json()["citations"][0]["title"] == "Acme CAM Guide"

        # Body-declared tenant must match the authenticated tenant.
        forged = client.post(
            "/v1/query", json={**payload, "tenant_id": "globex"}, headers=ACME
        )
        assert forged.status_code == 403
        # Header-declared tenant must match a tenant-bound key.
        mismatched = client.post(
            "/v1/query", json=payload, headers={**ACME, "X-Tenant-ID": "globex"}
        )
        assert mismatched.status_code == 403

        # Index listing is tenant-scoped; cross-tenant promotion looks unknown.
        listed = client.get("/v1/indexes", headers=ACME).json()
        assert [item["tenant_id"] for item in listed] == ["acme"]
        cross = client.post(f"/v1/indexes/{acme_version}/promote", headers=GLOBEX)
        assert cross.status_code == 404

        # Online scores are tenant-tagged.
        assert score_sink.scores
        assert all(item["metadata"].get("tenant_id") in {"acme", "globex"} for item in score_sink.scores)


def test_api_ingest_is_tenant_scoped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _tenant_env(monkeypatch)
    app, registry, search, llm, decision, score_sink = _build_app()
    source_path = tmp_path / "as3101.md"
    source_path.write_bytes(_markdown_doc())

    with TestClient(app) as client:
        forged = client.post(
            "/v1/ingest",
            json={
                "source_uris": [str(source_path)],
                "metadata": {"tenant_id": "globex", "title": "PCAOB AS 3101"},
            },
            headers=ACME,
        )
        assert forged.status_code == 403

        ok = client.post(
            "/v1/ingest",
            json={
                "source_uris": [str(source_path)],
                "metadata": {"tenant_id": "acme", "title": "PCAOB AS 3101"},
            },
            headers=ACME,
        )
        assert ok.status_code == 202, ok.text
        body = ok.json()
        assert body["tenant_id"] == "acme"
        assert body["collection_id"].startswith("col-acme-")
        assert body["quality_report"]["tenant_id"] == "acme"
        chunks = search.list_chunks(body["collection_id"])
        assert chunks and all(chunk.tenant_id == "acme" for chunk in chunks)


# --------------------------------------------------------------------------- observability

def test_span_row_and_score_row_carry_tenant() -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with provider.get_tracer("test").start_as_current_span("query.request", attributes={"tenant_id": "acme"}):
        pass
    with provider.get_tracer("test").start_as_current_span("query.other"):
        pass
    rows = [_span_to_row(span) for span in exporter.get_finished_spans()]
    assert rows[0]["tenant_id"] == "acme"
    assert rows[1]["tenant_id"] == "default"


async def test_postgres_score_sink_row_carries_tenant() -> None:
    rows: list[dict] = []

    async def writer(row: dict) -> None:
        rows.append(row)

    sink = PostgresScoreSink(writer=writer)
    await sink.record_score("trace-1", "retrieval_loops", 1.0, {"tenant_id": "acme"})
    assert rows[0]["tenant_id"] == "acme"
    await sink.record_score("trace-2", "retrieval_loops", 1.0)
    assert rows[1]["tenant_id"] == "default"


def test_tenant_migration_is_chained_after_initial() -> None:
    text = (ROOT / "alembic" / "versions" / "0002_tenant_isolation.py").read_text(encoding="utf-8")
    assert 'revision = "0002_tenant_isolation"' in text
    assert 'down_revision = "0001_initial"' in text
    assert "uq_active_index_per_tenant_domain" in text
    assert "tenant_id" in text
