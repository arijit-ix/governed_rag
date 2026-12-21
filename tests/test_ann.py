from __future__ import annotations

import types
from typing import Any

import pytest

from src.adapters.search.agent_retrieval import AgentRetrievalBackend
from src.config.models import AgentRetrievalConfig
from src.registry import InMemoryIndexRegistry

from tests.test_registry_and_backend import (  # noqa: E402
    _FakeDataClient,
    _FakeSearchClient,
    _FakeVectorClient,
    _version_kwargs,
)


def _backend(
    *, search_mode: str = "exact_knn", vector_client: Any = None
) -> tuple[AgentRetrievalBackend, _FakeVectorClient]:
    vector = vector_client or _FakeVectorClient()
    config = AgentRetrievalConfig(
        project_id="test-project",
        location="us-central1",
        search_mode=search_mode,
        ann_min_replicas=1,
        ann_max_replicas=1,
    )
    return (
        AgentRetrievalBackend(
            config,
            vector_client=vector,
            data_client=_FakeDataClient(),
            search_client=_FakeSearchClient(),
        ),
        vector,
    )


async def test_create_ann_index_uses_scann_single_replica_bounds() -> None:
    from google.cloud import vectorsearch_v1 as v
    from google.protobuf import json_format

    backend, vector = _backend()
    index_id = await backend.create_ann_index("col-1")

    assert index_id == "ann-col-1"
    created = vector.indexes[0]
    assert created["parent"] == "projects/test-project/locations/us-central1/collections/col-1"
    payload = json_format.MessageToDict(created["index"]._pb)
    assert payload["denseScann"] == {"featureNormType": "UNIT_L2_NORM"}
    assert payload["dedicatedInfrastructure"] == {
        "mode": "PERFORMANCE_OPTIMIZED",
        "autoscalingSpec": {"minReplicaCount": 1, "maxReplicaCount": 1},
    }
    assert payload["distanceMetric"] == "COSINE_DISTANCE"
    assert payload["indexField"] == "embedding"
    assert payload["filterFields"] == ["doc_id", "tenant_id", "effective_from", "effective_until", "has_injection"]
    assert created["index"].dedicated_infrastructure.autoscaling_spec.min_replica_count == 1
    assert backend._ann_index_names["col-1"].endswith(f"/indexes/{index_id}")


async def test_delete_ann_index_only_deletes_the_index() -> None:
    backend, vector = _backend()
    index_id = await backend.create_ann_index("col-1")
    await backend.delete_ann_index(index_id, collection_id="col-1")

    assert vector.deleted_indexes == [
        f"projects/test-project/locations/us-central1/collections/col-1/indexes/{index_id}"
    ]
    assert vector.deleted == []
    assert backend._ann_index_names == {}


async def test_delete_ann_index_accepts_resource_name_and_requires_collection() -> None:
    backend, vector = _backend()
    resource = "projects/p/locations/l/collections/col-1/indexes/ann-x"
    await backend.delete_ann_index(resource)
    assert vector.deleted_indexes == [resource]

    with pytest.raises(ValueError):
        await backend.delete_ann_index("ann-short")


async def test_search_ann_mode_uses_attached_index_hint() -> None:
    from google.cloud import vectorsearch_v1 as v

    vector = _FakeVectorClient()
    vector.indexes.append(
        {
            "parent": "projects/test-project/locations/us-central1/collections/col-1",
            "index_id": "ann-col-1",
            "index": v.Index(),
        }
    )
    backend, _ = _backend(search_mode="ann_index", vector_client=vector)
    await backend.search("col-1", "audit", [0.1, 0.2], {}, top_k=3)

    request = backend._clients()[2].search_requests[0]
    hint = request.vector_search.search_hint
    assert hint.index_hint.name == (
        "projects/test-project/locations/us-central1/collections/col-1/indexes/ann-col-1"
    )


async def test_search_ann_mode_requires_an_attached_index() -> None:
    backend, _ = _backend(search_mode="ann_index")
    with pytest.raises(RuntimeError, match="ann-up"):
        await backend.search("col-1", "audit", [0.1, 0.2], {}, top_k=3)


async def test_delete_index_removes_attached_ann_indexes_first() -> None:
    from google.cloud import vectorsearch_v1 as v

    backend, vector = _backend()
    parent = "projects/test-project/locations/us-central1/collections/col-1"
    vector.indexes.append({"parent": parent, "index_id": "ann-col-1", "index": v.Index()})
    await backend.create_ann_index("col-1")
    backend._clients()[2].query_results = []

    await backend.delete_index("col-1")

    assert vector.deleted_indexes == [
        f"{parent}/indexes/ann-col-1",
        f"{parent}/indexes/ann-col-1",
    ]
    assert vector.deleted == [parent]


async def test_in_memory_registry_updates_clears_and_preserves_ann_index_id() -> None:
    import uuid

    registry = InMemoryIndexRegistry()
    version_id = uuid.uuid4()
    await registry.create_version(**_version_kwargs(version_id, collection="col-1"))

    updated = await registry.update_version(version_id, ann_index_id="ann-col-1")
    assert updated.ann_index_id == "ann-col-1"

    preserved = await registry.update_version(version_id, status="building")
    assert preserved.ann_index_id == "ann-col-1"

    cleared = await registry.update_version(version_id, ann_index_id=None)
    assert cleared.ann_index_id is None
    assert (await registry.get_version(version_id)).ann_index_id is None
