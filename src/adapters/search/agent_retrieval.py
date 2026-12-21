"""Google Cloud Agent Retrieval (Vector Search 2.0) backend (specs/04 §2.1).

Uses the modular `google-cloud-vectorsearch` async clients:

* `VectorSearchServiceAsyncClient` — schema-enforced Collections + optional ScaNN Indexes.
* `DataObjectServiceAsyncClient` — batch create/delete Data Objects.
* `DataObjectSearchServiceAsyncClient` — vector search + metadata queries.

Every search and neighbor query hardcodes `{"has_injection": {"$eq": False}}` and, when a tenant
is supplied, `{"tenant_id": {"$eq": <tenant>}}`. Chunks flagged
by the ingestion-time injection scan stay in the Collection (quarantined) so they remain
inspectable with an explicit `has_injection == true` audit query.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

from src.config.models import AgentRetrievalConfig, MetadataField
from src.ingestion.ir import Chunk
from src.query.state import RetrievedChunk
from src.tenancy import normalize_tenant_id

_VECTOR_FIELD = "embedding"
_CORE_DATA_FIELDS: dict[str, dict[str, Any]] = {
    "chunk_id": {"type": "string"},
    "doc_id": {"type": "string"},
    "title": {"type": "string"},
    "chunk_index": {"type": "integer"},
    "section_path": {"type": "array", "items": {"type": "string"}},
    "page_numbers": {"type": "array", "items": {"type": "integer"}},
    "content": {"type": "string"},
    "tenant_id": {"type": "string"},
    "effective_from": {"type": "string"},
    "effective_until": {"type": "string"},
    "has_injection": {"type": "boolean"},
    "injection_score": {"type": "number"},
}
_CORE_DATA_FIELD_NAMES = frozenset(_CORE_DATA_FIELDS)
INJECTION_FILTER: dict[str, Any] = {"has_injection": {"$eq": False}}


def ann_index_id_for(collection_id: str) -> str:
    """Derive a valid RFC-1035 Index ID (<=63 chars) from a Collection ID."""
    slug = re.sub(r"[^a-z0-9-]+", "-", collection_id.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    candidate = slug if slug.startswith("ann-") else f"ann-{slug}"
    candidate = candidate[:63].rstrip("-")
    if not candidate or not candidate[0].isalpha():
        candidate = f"ann-{candidate}"[:63].rstrip("-")
    return candidate


def _field_payload(field: str | MetadataField | dict[str, Any]) -> dict[str, Any]:
    if isinstance(field, MetadataField):
        return field.model_dump()
    if isinstance(field, dict):
        return field
    return {"name": str(field), "type": "string", "filterable": True}


def build_data_schema(custom_fields: list[Any]) -> dict[str, Any]:
    """Merge fixed core chunk fields with filterable `metadata_schema` fields.

    No `additionalProperties` key is emitted: Agent Retrieval rejects `true` and the schema
    must stay closed. Undeclared custom metadata keys are rejected at ingest/upsert.
    """
    properties: dict[str, Any] = {name: dict(spec) for name, spec in _CORE_DATA_FIELDS.items()}
    for raw_field in custom_fields:
        field = _field_payload(raw_field)
        name = str(field.get("name", "")).strip()
        if not name:
            raise ValueError("metadata_schema field name must not be empty")
        if name in _CORE_DATA_FIELDS:
            raise ValueError(f"metadata_schema field {name!r} collides with a core chunk field")
        field_type = field.get("type", "string")
        if field_type not in {"string", "integer", "number", "boolean"}:
            raise ValueError(f"Unsupported metadata_schema type for {name!r}: {field_type!r}")
        properties[name] = {"type": field_type}
    return {"type": "object", "properties": properties}


def build_search_filter(
    filters: dict[str, Any] | None, *, tenant_id: str | None = None
) -> dict[str, Any]:
    """AND the hardcoded injection + tenant filters with caller filters.

    Caller-supplied ``has_injection``/``tenant_id`` clauses are dropped so they can never
    widen the quarantine or cross tenant boundaries.
    """
    clauses: list[dict[str, Any]] = [INJECTION_FILTER]
    if tenant_id is not None:
        clauses.append({"tenant_id": {"$eq": normalize_tenant_id(tenant_id)}})
    if filters:
        sanitized = {
            key: value
            for key, value in filters.items()
            if key not in ("has_injection", "tenant_id", "effective_from", "effective_until", "as_of")
        }
        if sanitized:
            clauses.append(sanitized)
    return {"$and": clauses}


def tenant_id_from_filters(filters: dict[str, Any] | None) -> str | None:
    """Extract an explicit ``$eq`` tenant filter, e.g. injected by the retrieve node."""
    if not filters:
        return None
    clauses: list[dict[str, Any]] = []
    if isinstance(filters.get("$and"), list):
        clauses.extend(c for c in filters["$and"] if isinstance(c, dict))
    clauses.append({k: v for k, v in filters.items() if k != "$and"})
    for clause in clauses:
        condition = clause.get("tenant_id")
        if isinstance(condition, dict) and condition.get("$eq") is not None:
            return normalize_tenant_id(condition["$eq"])
        if isinstance(condition, str) and condition:
            return normalize_tenant_id(condition)
    return None


def build_neighbor_filter(doc_id: str, *, tenant_id: str | None = None) -> dict[str, Any]:
    clauses: list[dict[str, Any]] = [{"doc_id": {"$eq": doc_id}}, INJECTION_FILTER]
    if tenant_id is not None:
        clauses.append({"tenant_id": {"$eq": normalize_tenant_id(tenant_id)}})
    return {"$and": clauses}


def chunk_to_data_payload(
    chunk: Chunk,
    *,
    allowed_custom_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Flatten `Chunk.custom_metadata` to top-level `data` fields."""
    custom = chunk.custom_metadata or {}
    if allowed_custom_fields is not None:
        undeclared = sorted(set(custom) - allowed_custom_fields)
        if undeclared:
            raise ValueError(
                "Undeclared custom_metadata keys (add them to metadata_schema first): "
                + ", ".join(undeclared)
            )
    payload: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "chunk_index": chunk.chunk_index,
        "section_path": list(chunk.section_path),
        "page_numbers": list(chunk.page_numbers),
        "content": chunk.content,
        "tenant_id": normalize_tenant_id(chunk.tenant_id),
        "effective_from": chunk.effective_from or "",
        "effective_until": chunk.effective_until or "",
        "has_injection": bool(chunk.has_injection),
        "injection_score": float(chunk.injection_score),
    }
    for key, value in custom.items():
        if key in _CORE_DATA_FIELD_NAMES:
            raise ValueError(f"custom_metadata key {key!r} collides with a core chunk field")
        payload[key] = value
    return payload


def _data_object_payload(data_object: Any) -> dict[str, Any]:
    """Convert a DataObject's `data` Struct (proto-plus or raw pb) to a plain dict."""
    from google.protobuf import json_format

    message = getattr(data_object, "_pb", data_object)
    return json_format.MessageToDict(message.data, preserving_proto_field_name=True)


def data_object_to_retrieved_chunk(payload: dict[str, Any], *, rerank_score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", "")),
        doc_id=str(payload.get("doc_id", "")),
        tenant_id=normalize_tenant_id(payload.get("tenant_id")),
        effective_from=str(payload.get("effective_from") or ""),
        effective_until=str(payload.get("effective_until") or ""),
        chunk_index=int(payload.get("chunk_index", 0)),
        title=str(payload.get("title", "")),
        section_path=[str(item) for item in payload.get("section_path", [])],
        page_numbers=[int(item) for item in payload.get("page_numbers", [])],
        content=str(payload.get("content", "")),
        rerank_score=float(rerank_score),
    )


class AgentRetrievalBackend:
    """Primary `SearchBackend` backed by Agent Retrieval Collections."""

    def __init__(
        self,
        config: AgentRetrievalConfig,
        *,
        vector_client: Any | None = None,
        data_client: Any | None = None,
        search_client: Any | None = None,
    ) -> None:
        self._config = config
        self._vector_client = vector_client
        self._data_client = data_client
        self._search_client = search_client
        self._allowed_custom_fields: dict[str, set[str]] = {}
        self._ann_index_names: dict[str, str] = {}

    # -- Lazy SDK clients -------------------------------------------------------------
    def _clients(self) -> tuple[Any, Any, Any]:
        if self._vector_client is None or self._data_client is None or self._search_client is None:
            from google.cloud import vectorsearch_v1

            if self._vector_client is None:
                self._vector_client = vectorsearch_v1.VectorSearchServiceAsyncClient()
            if self._data_client is None:
                self._data_client = vectorsearch_v1.DataObjectServiceAsyncClient()
            if self._search_client is None:
                self._search_client = vectorsearch_v1.DataObjectSearchServiceAsyncClient()
        return self._vector_client, self._data_client, self._search_client

    @property
    def _parent(self) -> str:
        return f"projects/{self._config.project_id}/locations/{self._config.location}"

    def _collection_path(self, collection_id: str) -> str:
        return (
            f"projects/{self._config.project_id}/locations/{self._config.location}"
            f"/collections/{collection_id}"
        )

    # -- Schema helpers ---------------------------------------------------------------
    async def create_index(
        self, collection_id: str, dimensions: int, custom_fields: list[dict[str, Any]]
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        from google.cloud import vectorsearch_v1 as v
        from google.protobuf import json_format, struct_pb2

        vector_client, _, _ = self._clients()
        data_schema = build_data_schema(custom_fields)
        data_schema_struct = json_format.ParseDict(data_schema, struct_pb2.Struct())
        collection = v.Collection(
            display_name=collection_id,
            description="Governed RAG chunk collection",
            vector_schema={
                _VECTOR_FIELD: v.VectorField(
                    dense_vector=v.DenseVectorField(dimensions=dimensions)
                )
            },
            data_schema=data_schema_struct,
        )
        operation = await vector_client.create_collection(
            parent=self._parent,
            collection_id=collection_id,
            collection=collection,
        )
        await operation.result()
        self._allowed_custom_fields[collection_id] = set(data_schema["properties"]) - set(
            _CORE_DATA_FIELD_NAMES
        )

    async def _list_attached_index_names(self, collection_id: str) -> list[str]:
        vector_client, _, _ = self._clients()
        lister = getattr(vector_client, "list_indexes", None)
        if lister is None:
            return []
        result = lister(parent=self._collection_path(collection_id))
        if inspect.isawaitable(result):
            result = await result
        names: list[str] = []
        if hasattr(result, "__aiter__"):
            async for item in result:
                name = getattr(item, "name", None) or (item.get("name") if isinstance(item, dict) else None)
                if name:
                    names.append(str(name))
        elif isinstance(result, (list, tuple)):
            for item in result:
                name = getattr(item, "name", None) or (item.get("name") if isinstance(item, dict) else None)
                if name:
                    names.append(str(name))
        return names

    async def _resolve_ann_index_name(self, collection_id: str) -> str:
        cached = self._ann_index_names.get(collection_id)
        if cached:
            return cached
        names = await self._list_attached_index_names(collection_id)
        if not names:
            raise RuntimeError(
                f"search_mode='ann_index' but collection {collection_id!r} has no ANN index; "
                "run `make ann-up` first or switch search_mode to 'exact_knn'."
            )
        self._ann_index_names[collection_id] = names[0]
        return names[0]

    async def create_ann_index(
        self, collection_id: str, *, index_id: str | None = None
    ) -> str:
        """Provision the optional ScaNN Index with explicit single-replica bounds."""
        from google.cloud import vectorsearch_v1 as v

        vector_client, _, _ = self._clients()
        short_id = index_id or ann_index_id_for(collection_id)
        index = v.Index(
            display_name=short_id,
            description="Optional ScaNN ANN index for latency benchmarking",
            labels={"app": "governed-rag"},
            dense_scann=v.DenseScannIndex(
                feature_norm_type=v.DenseScannIndex.FeatureNormType.UNIT_L2_NORM
            ),
            dedicated_infrastructure=v.DedicatedInfrastructure(
                mode=v.DedicatedInfrastructure.Mode.PERFORMANCE_OPTIMIZED,
                autoscaling_spec=v.DedicatedInfrastructure.AutoscalingSpec(
                    min_replica_count=self._config.ann_min_replicas,
                    max_replica_count=self._config.ann_max_replicas,
                ),
            ),
            distance_metric=v.DistanceMetric.COSINE_DISTANCE,
            index_field=_VECTOR_FIELD,
            filter_fields=["doc_id", "tenant_id", "effective_from", "effective_until", "has_injection"],
        )
        operation = await vector_client.create_index(
            parent=self._collection_path(collection_id),
            index_id=short_id,
            index=index,
        )
        result = await operation.result()
        resource_name = getattr(result, "name", "") or (
            f"{self._collection_path(collection_id)}/indexes/{short_id}"
        )
        self._ann_index_names[collection_id] = resource_name
        return short_id

    async def delete_ann_index(
        self, index_id: str, *, collection_id: str | None = None
    ) -> None:
        """Delete only the ANN Index, leaving the Collection and its Data Objects intact."""
        from google.cloud import vectorsearch_v1 as v

        if not index_id:
            return
        vector_client, _, _ = self._clients()
        if index_id.startswith("projects/"):
            name = index_id
        else:
            if not collection_id:
                raise ValueError("collection_id is required when deleting a short index id")
            name = f"{self._collection_path(collection_id)}/indexes/{index_id}"
        operation = await vector_client.delete_index(name=name)
        await operation.result()
        for coll, resource in list(self._ann_index_names.items()):
            if resource == name or resource.endswith(f"/indexes/{index_id}"):
                self._ann_index_names.pop(coll, None)

    async def delete_index(self, collection_id: str) -> None:
        from google.cloud import vectorsearch_v1 as v

        vector_client, data_client, search_client = self._clients()
        parent = self._collection_path(collection_id)

        # Attached ANN Indexes must be removed before the Collection itself.
        list_indexes = getattr(vector_client, "list_indexes", None)
        delete_index_rpc = getattr(vector_client, "delete_index", None)
        if list_indexes is not None and delete_index_rpc is not None:
            for index_name in await self._list_attached_index_names(collection_id):
                operation = await delete_index_rpc(name=index_name)
                await operation.result()
        self._ann_index_names.pop(collection_id, None)

        # Agent Retrieval requires a Collection to be empty before delete_collection().
        names: list[str] = []
        pager = await search_client.query_data_objects(
            request=v.QueryDataObjectsRequest(parent=parent, page_size=1000)
        )
        async for data_object in pager:
            if data_object.name:
                names.append(data_object.name)
        for start in range(0, len(names), 1000):
            batch = names[start : start + 1000]
            await data_client.batch_delete_data_objects(
                request=v.BatchDeleteDataObjectsRequest(
                    parent=parent,
                    requests=[v.DeleteDataObjectRequest(name=name) for name in batch],
                )
            )
        operation = await vector_client.delete_collection(name=parent)
        await operation.result()
        self._allowed_custom_fields.pop(collection_id, None)

    async def upsert_chunks(
        self, collection_id: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        from google.cloud import vectorsearch_v1 as v
        from google.protobuf import json_format, struct_pb2

        _, data_client, _ = self._clients()
        parent = self._collection_path(collection_id)
        allowed = self._allowed_custom_fields.get(collection_id)
        requests = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            payload = chunk_to_data_payload(chunk, allowed_custom_fields=allowed)
            data_struct = json_format.ParseDict(payload, struct_pb2.Struct())
            data_object = v.DataObject(
                data=data_struct,
                vectors={
                    _VECTOR_FIELD: v.Vector(
                        dense=v.DenseVector(values=[float(value) for value in embedding])
                    )
                },
            )
            requests.append(
                v.CreateDataObjectRequest(
                    parent=parent,
                    data_object_id=chunk.chunk_id,
                    data_object=data_object,
                )
            )
        for start in range(0, len(requests), 1000):
            batch = requests[start : start + 1000]
            await data_client.batch_create_data_objects(
                request=v.BatchCreateDataObjectsRequest(parent=parent, requests=batch)
            )

    async def search(
        self,
        collection_id: str,
        query: str,
        query_vector: list[float],
        filters: dict[str, Any],
        top_k: int = 50,
    ) -> list[RetrievedChunk]:
        from google.cloud import vectorsearch_v1 as v
        from google.protobuf import json_format, struct_pb2

        _, _, search_client = self._clients()
        tenant_id = tenant_id_from_filters(filters)
        filter_struct = json_format.ParseDict(
            build_search_filter(filters, tenant_id=tenant_id), struct_pb2.Struct()
        )
        kwargs: dict[str, Any] = {
            "vector": v.DenseVector(values=[float(value) for value in query_vector]),
            "search_field": _VECTOR_FIELD,
            "filter": filter_struct,
            "top_k": int(top_k),
            "output_fields": v.OutputFields(data_fields=["*"]),
            "distance_metric": v.DistanceMetric.COSINE_DISTANCE,
        }
        if self._config.search_mode == "exact_knn":
            kwargs["search_hint"] = v.SearchHint(knn_hint=v.SearchHint.KnnHint())
        else:
            index_name = await self._resolve_ann_index_name(collection_id)
            kwargs["search_hint"] = v.SearchHint(
                index_hint=v.SearchHint.IndexHint(name=index_name)
            )
        request = v.SearchDataObjectsRequest(
            parent=self._collection_path(collection_id),
            vector_search=v.VectorSearch(**kwargs),
            page_size=int(top_k),
        )
        pager = await search_client.search_data_objects(request=request)
        results: list[RetrievedChunk] = []
        async for search_result in pager:
            data_object = search_result.data_object
            payload = _data_object_payload(data_object)
            # Defense in depth: never surface another tenant's chunk even if a backend
            # filter were bypassed. Legacy payloads without tenant_id count as "default".
            if tenant_id is not None and normalize_tenant_id(payload.get("tenant_id")) != tenant_id:
                continue
            # Cosine distance -> cosine similarity (higher is better).
            score = 1.0 - float(search_result.distance)
            results.append(
                data_object_to_retrieved_chunk(payload, rerank_score=max(-1.0, min(1.0, score)))
            )
            if len(results) >= top_k:
                break
        return results

    async def get_neighbor_chunks(
        self,
        collection_id: str,
        doc_id: str,
        chunk_indices: list[int],
        tenant_id: str | None = None,
    ) -> list[RetrievedChunk]:
        from google.cloud import vectorsearch_v1 as v
        from google.protobuf import json_format, struct_pb2

        if not chunk_indices:
            return []
        _, _, search_client = self._clients()
        wanted = set(int(index) for index in chunk_indices)
        parent = self._collection_path(collection_id)
        filter_struct = json_format.ParseDict(
            build_neighbor_filter(doc_id, tenant_id=tenant_id), struct_pb2.Struct()
        )
        pager = await search_client.query_data_objects(
            request=v.QueryDataObjectsRequest(
                parent=parent,
                filter=filter_struct,
                output_fields=v.OutputFields(data_fields=["*"]),
                page_size=1000,
            )
        )
        matches: list[RetrievedChunk] = []
        async for data_object in pager:
            payload = _data_object_payload(data_object)
            if int(payload.get("chunk_index", -1)) not in wanted:
                continue
            if payload.get("has_injection", False):
                continue
            if tenant_id is not None and normalize_tenant_id(payload.get("tenant_id")) != normalize_tenant_id(tenant_id):
                continue
            matches.append(data_object_to_retrieved_chunk(payload, rerank_score=0.0))
        matches.sort(key=lambda item: item["chunk_index"])
        return matches
