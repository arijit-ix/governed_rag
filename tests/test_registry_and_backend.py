from __future__ import annotations

import types
from typing import Any

import pytest

from src.adapters.search.agent_retrieval import (
    AgentRetrievalBackend,
    build_data_schema,
    build_neighbor_filter,
    build_search_filter,
    chunk_to_data_payload,
)
from src.config.models import AgentRetrievalConfig, MetadataField
from src.registry import (
    IndexVersionNotFoundError,
    IndexVersionNotPromotableError,
    InMemoryIndexRegistry,
)
from tests.fakes import make_chunk


def _version_kwargs(version_id, domain: str = "regulatory_accounting", collection: str = "col-a"):
    return {
        "version_id": version_id,
        "domain_name": domain,
        "collection_id": collection,
        "config_version": "1.0.0",
        "chunking_config": {"strategy": "structure_aware"},
        "quality_report": {"passed": True},
    }


async def test_in_memory_registry_promote_archives_previous_and_rollback_restores() -> None:
    import uuid

    registry = InMemoryIndexRegistry()
    first_id, second_id = uuid.uuid4(), uuid.uuid4()
    await registry.create_version(**_version_kwargs(first_id, collection="col-first"))
    await registry.update_version(first_id, status="building")
    await registry.create_version(**_version_kwargs(second_id, collection="col-second"))

    # Before promotion there is no active version.
    assert await registry.get_active("regulatory_accounting") is None

    first = await registry.promote(first_id)
    assert first.is_active is True and first.status == "active"
    assert (await registry.get_active("regulatory_accounting")).version_id == first_id

    second = await registry.promote(second_id)
    assert second.is_active is True and second.status == "active"
    old_first = await registry.get_version(first_id)
    assert old_first is not None
    assert old_first.is_active is False and old_first.status == "archived"
    assert (await registry.get_active("regulatory_accounting")).version_id == second_id

    # Rollback re-activates the first version atomically.
    rolled = await registry.rollback(first_id)
    assert rolled.is_active is True and rolled.status == "active"
    assert (await registry.get_active("regulatory_accounting")).version_id == first_id
    archived_second = await registry.get_version(second_id)
    assert archived_second is not None and archived_second.is_active is False

    versions = await registry.list_versions("regulatory_accounting")
    assert {version.version_id for version in versions} == {first_id, second_id}
    assert await registry.list_versions("other_domain") == []


async def test_in_memory_registry_refuses_gated_failed_versions() -> None:
    import uuid

    registry = InMemoryIndexRegistry()
    failed_id = uuid.uuid4()
    await registry.create_version(**_version_kwargs(failed_id, collection="col-failed"))
    await registry.update_version(failed_id, status="gated_failed")

    with pytest.raises(IndexVersionNotPromotableError):
        await registry.promote(failed_id)

    with pytest.raises(IndexVersionNotFoundError):
        await registry.promote(uuid.uuid4())
    with pytest.raises(IndexVersionNotFoundError):
        await registry.update_version(uuid.uuid4(), status="building")


async def test_in_memory_registry_rejects_duplicate_ids_and_bad_status() -> None:
    import uuid

    registry = InMemoryIndexRegistry()
    version_id = uuid.uuid4()
    await registry.create_version(**_version_kwargs(version_id, collection="col-a"))
    with pytest.raises(ValueError):
        await registry.create_version(**_version_kwargs(version_id, collection="col-b"))
    with pytest.raises(ValueError):
        await registry.create_version(**_version_kwargs(uuid.uuid4(), collection="col-a"))
    with pytest.raises(ValueError):
        await registry.create_version(
            **{**_version_kwargs(uuid.uuid4(), collection="col-c"), "status": "bogus"}
        )


def test_build_data_schema_merges_core_and_custom_without_additional_properties() -> None:
    schema = build_data_schema(
        [
            MetadataField(name="jurisdiction", type="string"),
            {"name": "effective_year", "type": "integer"},
        ]
    )
    assert schema["type"] == "object"
    assert "additionalProperties" not in schema
    properties = schema["properties"]
    for core in (
        "chunk_id",
        "doc_id",
        "title",
        "chunk_index",
        "section_path",
        "page_numbers",
        "content",
        "has_injection",
        "injection_score",
    ):
        assert core in properties
    assert properties["section_path"] == {"type": "array", "items": {"type": "string"}}
    assert properties["jurisdiction"] == {"type": "string"}
    assert properties["effective_year"] == {"type": "integer"}


def test_build_data_schema_rejects_collisions_and_unsupported_types() -> None:
    with pytest.raises(ValueError):
        build_data_schema([{"name": "content", "type": "string"}])
    with pytest.raises(ValueError):
        build_data_schema([{"name": "bad", "type": "array"}])
    with pytest.raises(ValueError):
        build_data_schema([{"name": "", "type": "string"}])


def test_search_filter_hardcodes_injection_quarantine() -> None:
    assert build_search_filter(None) == {
        "$and": [{"has_injection": {"$eq": False}}]
    }
    assert build_search_filter({"jurisdiction": {"$eq": "US"}}) == {
        "$and": [{"has_injection": {"$eq": False}}, {"jurisdiction": {"$eq": "US"}}]
    }
    # A caller can never widen the quarantine by asking for has_injection = true.
    assert build_search_filter({"has_injection": {"$eq": True}}) == {
        "$and": [{"has_injection": {"$eq": False}}]
    }
    assert build_neighbor_filter("doc-1") == {
        "$and": [
            {"doc_id": {"$eq": "doc-1"}},
            {"has_injection": {"$eq": False}},
        ]
    }


def test_chunk_to_data_payload_flattens_custom_metadata_and_validates_keys() -> None:
    chunk = make_chunk(
        "c-abc",
        0,
        "content",
        custom_metadata={"jurisdiction": "US", "effective_year": 2024},
    )
    payload = chunk_to_data_payload(chunk, allowed_custom_fields={"jurisdiction", "effective_year"})
    assert payload["jurisdiction"] == "US"
    assert payload["effective_year"] == 2024
    assert payload["has_injection"] is False
    assert chunk_to_data_payload(chunk, allowed_custom_fields=None)["jurisdiction"] == "US"

    with pytest.raises(ValueError):
        chunk_to_data_payload(chunk, allowed_custom_fields={"jurisdiction"})

    colliding = make_chunk("c-abc", 0, "content", custom_metadata={"content": "overwrite"})
    with pytest.raises(ValueError):
        chunk_to_data_payload(colliding)


class _FakeOperation:
    def __init__(self, result: Any = None) -> None:
        self._result = result

    async def result(self) -> Any:
        return self._result


class _FakeVectorClient:
    def __init__(self) -> None:
        self.collections: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.indexes: list[dict[str, Any]] = []
        self.deleted_indexes: list[str] = []

    async def create_collection(self, *, parent: str, collection_id: str, collection: Any):
        self.collections.append(
            {"parent": parent, "collection_id": collection_id, "collection": collection}
        )
        return _FakeOperation()

    async def delete_collection(self, *, name: str):
        self.deleted.append(name)
        return _FakeOperation()

    async def create_index(self, *, parent: str, index_id: str, index: Any):
        self.indexes.append({"parent": parent, "index_id": index_id, "index": index})
        return _FakeOperation(
            types.SimpleNamespace(name=f"{parent}/indexes/{index_id}")
        )

    async def delete_index(self, *, name: str):
        self.deleted_indexes.append(name)
        return _FakeOperation()

    async def list_indexes(self, *, parent: str):
        return [
            types.SimpleNamespace(name=f"{item['parent']}/indexes/{item['index_id']}")
            for item in self.indexes
            if item["parent"] == parent
        ]


class _FakeDataClient:
    def __init__(self) -> None:
        self.created: list[Any] = []
        self.deleted: list[Any] = []

    async def batch_create_data_objects(self, *, request: Any):
        self.created.append(request)

    async def batch_delete_data_objects(self, *, request: Any):
        self.deleted.append(request)


class _FakePager:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def __aiter__(self):
        async def iterate():
            for item in self._items:
                yield item

        return iterate()


class _FakeSearchClient:
    def __init__(self) -> None:
        self.search_requests: list[Any] = []
        self.search_results: list[Any] = []
        self.query_requests: list[Any] = []
        self.query_results: list[Any] = []

    async def search_data_objects(self, *, request: Any):
        self.search_requests.append(request)
        return _FakePager(self.search_results)

    async def query_data_objects(self, *, request: Any):
        self.query_requests.append(request)
        return _FakePager(self.query_results)


async def test_agent_retrieval_backend_creates_schema_and_hardcodes_filters() -> None:
    from google.cloud import vectorsearch_v1 as v
    from google.protobuf import json_format

    vector_client = _FakeVectorClient()
    data_client = _FakeDataClient()
    search_client = _FakeSearchClient()
    config = AgentRetrievalConfig(project_id="test-project", location="us-central1")
    backend = AgentRetrievalBackend(
        config,
        vector_client=vector_client,
        data_client=data_client,
        search_client=search_client,
    )

    await backend.create_index("col-1", 4, [{"name": "jurisdiction", "type": "string"}])
    assert len(vector_client.collections) == 1
    created = vector_client.collections[0]
    assert created["parent"] == "projects/test-project/locations/us-central1"
    assert created["collection_id"] == "col-1"
    collection = created["collection"]
    assert collection.vector_schema["embedding"].dense_vector.dimensions == 4
    schema_dict = json_format.MessageToDict(collection._pb.data_schema)
    assert schema_dict["properties"]["jurisdiction"] == {"type": "string"}
    assert "additionalProperties" not in schema_dict

    chunk = make_chunk("c-abc", 0, "critical audit matters", custom_metadata={"jurisdiction": "US"})
    await backend.upsert_chunks("col-1", [chunk], [[0.1, 0.2, 0.3, 0.4]])
    assert len(data_client.created) == 1
    request = data_client.created[0]
    assert request.parent == "projects/test-project/locations/us-central1/collections/col-1"
    created_object = request.requests[0]
    assert created_object.data_object_id == "c-abc"
    data_dict = json_format.MessageToDict(created_object.data_object._pb.data)
    assert data_dict["jurisdiction"] == "US"
    assert data_dict["has_injection"] is False
    assert list(
        created_object.data_object.vectors["embedding"].dense.values
    ) == pytest.approx([0.1, 0.2, 0.3, 0.4])

    # Search: verify hardcoded injection filter and distance -> similarity conversion.
    result_object = v.DataObject(
        data=json_format.ParseDict(
            {
                "chunk_id": "c-abc",
                "doc_id": "doc-1",
                "title": "PCAOB AS 3101",
                "chunk_index": 0,
                "section_path": ["Critical Audit Matters"],
                "page_numbers": [11],
                "content": "critical audit matters",
                "has_injection": False,
                "injection_score": 0.0,
                "jurisdiction": "US",
            },
            __import__("google.protobuf.struct_pb2", fromlist=["Struct"]).Struct(),
        )
    )
    search_client.search_results = [
        types.SimpleNamespace(data_object=result_object, distance=0.25)
    ]
    results = await backend.search(
        "col-1", "audit", [0.1, 0.2, 0.3, 0.4], {"jurisdiction": {"$eq": "US"}}, top_k=5
    )
    assert len(results) == 1
    assert results[0]["chunk_id"] == "c-abc"
    assert results[0]["rerank_score"] == pytest.approx(0.75)
    search_request = search_client.search_requests[0]
    assert search_request.parent.endswith("/collections/col-1")
    assert search_request.vector_search.top_k == 5
    assert search_request.vector_search.search_field == "embedding"
    assert (
        search_request.vector_search.distance_metric
        == v.DistanceMetric.COSINE_DISTANCE
    )
    filter_dict = json_format.MessageToDict(search_request.vector_search._pb.filter)
    assert {"has_injection": {"$eq": False}} in filter_dict["$and"]
    assert {"jurisdiction": {"$eq": "US"}} in filter_dict["$and"]

    # Neighbor query: filter by doc_id AND has_injection == false; return doc order.
    neighbor_payloads = [
        {
            "chunk_id": "c-n1",
            "doc_id": "doc-1",
            "title": "T",
            "chunk_index": 2,
            "section_path": [],
            "page_numbers": [1],
            "content": "neighbor two",
            "has_injection": False,
            "injection_score": 0.0,
        },
        {
            "chunk_id": "c-n0",
            "doc_id": "doc-1",
            "title": "T",
            "chunk_index": 0,
            "section_path": [],
            "page_numbers": [1],
            "content": "neighbor zero",
            "has_injection": False,
            "injection_score": 0.0,
        },
        {
            "chunk_id": "c-bad",
            "doc_id": "doc-1",
            "title": "T",
            "chunk_index": 1,
            "section_path": [],
            "page_numbers": [1],
            "content": "injected",
            "has_injection": True,
            "injection_score": 0.99,
        },
    ]
    from google.protobuf import struct_pb2

    search_client.query_results = [
        v.DataObject(data=json_format.ParseDict(item, struct_pb2.Struct()))
        for item in neighbor_payloads
    ]
    neighbors = await backend.get_neighbor_chunks("col-1", "doc-1", [0, 2, 9])
    assert [item["chunk_index"] for item in neighbors] == [0, 2]
    query_filter = json_format.MessageToDict(search_client.query_requests[0]._pb.filter)
    assert query_filter == {
        "$and": [
            {"doc_id": {"$eq": "doc-1"}},
            {"has_injection": {"$eq": False}},
        ]
    }

    # delete_index empties data objects before deleting the collection.
    search_client.query_results = [
        v.DataObject(name=f"projects/p/locations/l/collections/col-1/dataObjects/c-{i}")
        for i in range(3)
    ]
    await backend.delete_index("col-1")
    assert len(data_client.deleted) == 1
    assert len(data_client.deleted[0].requests) == 3
    assert vector_client.deleted == [
        "projects/test-project/locations/us-central1/collections/col-1"
    ]
