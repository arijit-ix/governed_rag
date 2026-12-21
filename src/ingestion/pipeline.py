"""Async ingestion orchestrator (specs/02 §6)."""

from __future__ import annotations

import argparse
import asyncio
import json
import mimetypes
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from src.adapters.decision.base import DecisionClient
from src.adapters.llm.litellm_client import LiteLLMClient
from src.adapters.observability.tracing import (
    mark_span_error,
    set_span_attributes,
    start_span,
)
from src.adapters.search.base import SearchBackend
from src.config import DomainConfig, load_domain_config, load_dotenv
from src.config.models import MetadataField
from src.ingestion.chunkers import get_chunker
from src.ingestion.chunkers.token_capper import enforce_token_limits
from src.ingestion.gates import GateReport, GateThresholds, evaluate_gates
from src.ingestion.injection import scan_chunks_for_injection
from src.ingestion.ir import Chunk
from src.ingestion.parsers import get_parser
from src.registry import IndexRegistry
from src.temporal import normalize_window_bound
from src.tenancy import DEFAULT_TENANT_ID, normalize_tenant_id, tenant_slug

EMBEDDING_BATCH_SIZE = 32


@dataclass
class SourceDocument:
    file_bytes: bytes
    filename: str
    source_uri: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionResult:
    version_id: UUID
    collection_id: str
    status: str
    quality_report: dict[str, Any]
    tenant_id: str = DEFAULT_TENANT_ID

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": str(self.version_id),
            "tenant_id": self.tenant_id,
            "collection_id": self.collection_id,
            "status": self.status,
            "quality_report": self.quality_report,
        }


def generate_collection_id(
    domain_name: str, version_id: UUID, tenant_id: str = DEFAULT_TENANT_ID
) -> str:
    slug = re.sub(r"[^a-z0-9-]", "-", domain_name.lower())
    slug = re.sub(r"-+", "-", slug).strip("-") or "domain"
    tenant_id = normalize_tenant_id(tenant_id)
    if tenant_id != DEFAULT_TENANT_ID:
        return f"col-{tenant_slug(tenant_id)[:20]}-{slug[:20]}-{version_id.hex[:8]}"
    return f"col-{slug[:30]}-{version_id.hex[:8]}"


def _infer_mime_type(filename: str, metadata: dict[str, Any]) -> str | None:
    explicit = metadata.get("mime_type")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    guessed, _ = mimetypes.guess_type(filename)
    return guessed


def _validate_field_value(field: MetadataField, value: Any) -> Any:
    if value is None:
        return None
    if field.type == "string":
        if not isinstance(value, str):
            raise ValueError(f"metadata field {field.name!r} must be a string")
        return value
    if field.type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"metadata field {field.name!r} must be an integer")
        return value
    if field.type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"metadata field {field.name!r} must be a number")
        return float(value)
    if field.type == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"metadata field {field.name!r} must be a boolean")
        return value
    raise ValueError(f"Unsupported metadata field type: {field.type!r}")


def apply_metadata_schema(
    chunks: list[Chunk],
    document_metadata: dict[str, Any],
    schema: list[MetadataField],
) -> list[Chunk]:
    """Merge declared doc metadata and reject undeclared custom_metadata keys."""
    fields = {field.name: field for field in schema}
    allowed = set(fields)
    base: dict[str, Any] = {}
    raw_custom = document_metadata.get("custom_metadata")
    if isinstance(raw_custom, dict):
        for key, value in raw_custom.items():
            if key == "tenant_id":
                raise ValueError(
                    "custom_metadata key 'tenant_id' is reserved for tenant isolation; "
                    "set the ingestion tenant instead"
                )
            if key not in allowed:
                raise ValueError(
                    f"Undeclared custom_metadata keys (add them to metadata_schema): {key}"
                )
            coerced = _validate_field_value(fields[key], value)
            if coerced is not None:
                base[key] = coerced
    for name, field_spec in fields.items():
        if name in base:
            continue
        if name in document_metadata:
            coerced = _validate_field_value(field_spec, document_metadata[name])
            if coerced is not None:
                base[name] = coerced

    updated: list[Chunk] = []
    for chunk in chunks:
        custom = dict(chunk.custom_metadata or {})
        undeclared = sorted(set(custom) - allowed)
        if undeclared:
            raise ValueError(
                "Undeclared custom_metadata keys (add them to metadata_schema): "
                + ", ".join(undeclared)
            )
        merged = dict(base)
        for key, value in custom.items():
            coerced = _validate_field_value(fields[key], value)
            if coerced is not None:
                merged[key] = coerced
        updated.append(chunk.model_copy(update={"custom_metadata": merged}))
    return updated


def _temporal_window(document_metadata: dict[str, Any]) -> tuple[str, str]:
    """Derive the ``[effective_from, effective_until)`` window for a document.

    Accepts top-level metadata or ``custom_metadata`` entries; the legacy domain field
    ``effective_date`` is an alias for ``effective_from``. Bounds are validated ISO dates.
    """
    custom = document_metadata.get("custom_metadata")
    custom = custom if isinstance(custom, dict) else {}

    def pick(*names: str) -> Any:
        for name in names:
            if document_metadata.get(name) is not None:
                return document_metadata[name]
        for name in names:
            if custom.get(name) is not None:
                return custom[name]
        return None

    effective_from = normalize_window_bound(
        pick("effective_from", "effective_date"), field="effective_from"
    )
    effective_until = normalize_window_bound(
        pick("effective_until", "valid_until"), field="effective_until"
    )
    if effective_from and effective_until and effective_until <= effective_from:
        raise ValueError(
            f"effective_until ({effective_until}) must be after effective_from ({effective_from})"
        )
    return effective_from, effective_until


def _stamp_temporal_window(
    chunks: list[Chunk], effective_from: str, effective_until: str
) -> list[Chunk]:
    """Stamp the core validity window; the legacy custom ``effective_date`` is consumed."""
    stamped: list[Chunk] = []
    for chunk in chunks:
        custom = dict(chunk.custom_metadata or {})
        custom.pop("effective_date", None)
        stamped.append(
            chunk.model_copy(
                update={
                    "effective_from": effective_from,
                    "effective_until": effective_until,
                    "custom_metadata": custom,
                }
            )
        )
    return stamped


def _gate_report_dict(report: GateReport) -> dict[str, Any]:
    return report.to_dict()


async def ingest_documents(
    config: DomainConfig,
    sources: list[SourceDocument],
    *,
    registry: IndexRegistry,
    search: SearchBackend,
    llm: LiteLLMClient,
    decision: DecisionClient,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> IngestionResult:
    """Instrumented ingestion entry point (outer span wraps the full pipeline run)."""
    tenant_id = normalize_tenant_id(tenant_id)
    with start_span(
        "ingestion.run",
        domain_name=config.domain.name,
        tenant_id=tenant_id,
        config_version=config.domain.config_version,
        documents=len(sources),
    ) as run_span:
        try:
            result = await _ingest_documents_impl(
                config,
                sources,
                registry=registry,
                search=search,
                llm=llm,
                decision=decision,
                tenant_id=tenant_id,
            )
        except Exception as exc:
            mark_span_error(run_span, exc)
            raise
        set_span_attributes(
            run_span,
            {
                "index_version_id": str(result.version_id),
                "collection_id": result.collection_id,
                "status": result.status,
                "chunks": int(result.quality_report.get("chunks") or 0),
                "injection_flagged": int(
                    result.quality_report.get("injection_flagged") or 0
                ),
                "gate_passed": result.status != "gated_failed",
            },
        )
        return result


async def _ingest_documents_impl(
    config: DomainConfig,
    sources: list[SourceDocument],
    *,
    registry: IndexRegistry,
    search: SearchBackend,
    llm: LiteLLMClient,
    decision: DecisionClient,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> IngestionResult:
    tenant_id = normalize_tenant_id(tenant_id)
    # Document-level entitlement check: a source may declare its tenant, but it must be the
    # tenant being ingested for — never another tenant's namespace.
    for source in sources:
        declared = (source.metadata or {}).get("tenant_id")
        if declared is not None and normalize_tenant_id(declared) != tenant_id:
            raise ValueError(
                f"Source {source.source_uri!r} declares tenant {declared!r} but ingestion "
                f"is for tenant {tenant_id!r}"
            )
    version_id = uuid.uuid4()
    collection_id = generate_collection_id(config.domain.name, version_id, tenant_id)
    chunking_config = config.ingestion.chunking.model_dump()
    quality_report: dict[str, Any] = {
        "domain_name": config.domain.name,
        "tenant_id": tenant_id,
        "config_version": config.domain.config_version,
        "collection_id": collection_id,
        "documents": [],
        "batch_gate": None,
        "chunks": 0,
        "injection_flagged": 0,
    }
    await registry.create_version(
        version_id=version_id,
        domain_name=config.domain.name,
        tenant_id=tenant_id,
        collection_id=collection_id,
        config_version=config.domain.config_version,
        chunking_config=chunking_config,
        quality_report=quality_report,
        status="building",
    )

    collection_created = False
    try:
        if not sources:
            raise ValueError("No source documents were provided.")

        thresholds = GateThresholds(
            max_empty_ratio=config.ingestion.quality_gates.max_empty_ratio,
            max_duplicate_ratio=config.ingestion.quality_gates.max_duplicate_ratio,
            max_overlong_ratio=config.ingestion.quality_gates.max_overlong_ratio,
        )
        chunker = get_chunker(config.ingestion.chunking)
        all_chunks: list[Chunk] = []
        raw_chunk_count = 0
        raw_overlong_count = 0
        any_gate_failed = False
        raw_reports: list[GateReport] = []
        document_summaries: list[dict[str, Any]] = []

        for source in sources:
            metadata = dict(source.metadata or {})
            metadata.setdefault("source_uri", source.source_uri)
            mime_type = _infer_mime_type(source.filename or source.source_uri, metadata)
            extension = Path(source.filename or source.source_uri).suffix.lower()
            parser = get_parser(mime_type=mime_type, extension=extension)
            parse_started = time.perf_counter()
            with start_span(
                "ingestion.parse",
                index_version_id=str(version_id),
                tenant_id=tenant_id,
                collection_id=collection_id,
                source_uri=source.source_uri,
                filename=source.filename,
                mime_type=mime_type or "",
                parser=type(parser).__name__,
            ) as parse_span:
                try:
                    document = parser.parse(source.file_bytes, metadata)
                except Exception as exc:
                    mark_span_error(parse_span, exc)
                    raise
                set_span_attributes(
                    parse_span,
                    {
                        "doc_id": document.doc_id,
                        "latency_ms": int(round((time.perf_counter() - parse_started) * 1000)),
                        "chars": len(document.full_text),
                        "blocks": len(document.blocks),
                        "needs_ocr": bool(document.metadata.get("needs_ocr", False)),
                    },
                )

            chunk_started = time.perf_counter()
            with start_span(
                "ingestion.chunk_and_gate",
                index_version_id=str(version_id),
                tenant_id=tenant_id,
                collection_id=collection_id,
                doc_id=document.doc_id,
                strategy=config.ingestion.chunking.strategy,
            ) as chunk_span:
                raw_chunks = chunker.chunk(document, config.ingestion.chunking)
                pre_cap_overlong = (
                    sum(
                        1
                        for chunk in raw_chunks
                        if chunk.token_count > config.ingestion.chunking.max_tokens
                    )
                    / len(raw_chunks)
                    if raw_chunks
                    else 0.0
                )
                raw_chunk_count += len(raw_chunks)
                raw_overlong_count += sum(
                    1
                    for chunk in raw_chunks
                    if chunk.token_count > config.ingestion.chunking.max_tokens
                )

                schema_chunks = apply_metadata_schema(
                    raw_chunks, document.metadata, config.metadata_schema
                )
                capped_chunks = enforce_token_limits(
                    document.doc_id, schema_chunks, config.ingestion.chunking
                )
                capped_chunks = [
                    chunk.model_copy(update={"tenant_id": tenant_id}) for chunk in capped_chunks
                ]
                win_from, win_until = _temporal_window(document.metadata)
                capped_chunks = _stamp_temporal_window(capped_chunks, win_from, win_until)
                report = evaluate_gates(
                    capped_chunks,
                    thresholds,
                    min_tokens=config.ingestion.chunking.min_tokens,
                    max_tokens=config.ingestion.chunking.max_tokens,
                    pre_cap_overlong_ratio=pre_cap_overlong,
                )
                set_span_attributes(
                    chunk_span,
                    {
                        "raw_chunks": len(raw_chunks),
                        "chunks": len(capped_chunks),
                        "pre_cap_overlong_ratio": float(pre_cap_overlong),
                        "empty_ratio": float(report.empty_ratio),
                        "duplicate_ratio": float(report.duplicate_ratio),
                        "overlong_ratio": float(report.overlong_ratio),
                        "gate_passed": bool(report.passed),
                        "latency_ms": int(round((time.perf_counter() - chunk_started) * 1000)),
                    },
                )
            raw_reports.append(report)
            any_gate_failed = any_gate_failed or not report.passed
            all_chunks.extend(capped_chunks)
            document_summaries.append(
                {
                    "doc_id": document.doc_id,
                    "source_uri": document.source_uri,
                    "title": document.title,
                    "mime_type": document.mime_type,
                    "chunks": len(capped_chunks),
                    "pre_cap_overlong_ratio": pre_cap_overlong,
                    "gate": _gate_report_dict(report),
                    "needs_ocr": bool(document.metadata.get("needs_ocr", False)),
                    "needs_ocr_pages": document.metadata.get("needs_ocr_pages", []),
                }
            )

        batch_pre_cap_overlong = (
            raw_overlong_count / raw_chunk_count if raw_chunk_count else 0.0
        )
        batch_gate = evaluate_gates(
            all_chunks,
            thresholds,
            min_tokens=config.ingestion.chunking.min_tokens,
            max_tokens=config.ingestion.chunking.max_tokens,
            pre_cap_overlong_ratio=batch_pre_cap_overlong,
        )
        any_gate_failed = any_gate_failed or not batch_gate.passed
        quality_report["documents"] = document_summaries
        quality_report["batch_gate"] = _gate_report_dict(batch_gate)
        quality_report["chunks"] = len(all_chunks)

        if any_gate_failed:
            updated = await registry.update_version(
                version_id, status="gated_failed", quality_report=quality_report
            )
            return IngestionResult(
                version_id=version_id,
                collection_id=collection_id,
                status=updated.status,
                quality_report=quality_report,
                tenant_id=tenant_id,
            )

        if config.ingestion.injection_scan.enabled:
            scan_started = time.perf_counter()
            with start_span(
                "ingestion.injection_scan",
                index_version_id=str(version_id),
                tenant_id=tenant_id,
                collection_id=collection_id,
                model_name=config.backends.decision_model,
                threshold=float(config.ingestion.injection_scan.threshold),
                chunks=len(all_chunks),
            ) as scan_span:
                try:
                    all_chunks = await scan_chunks_for_injection(
                        all_chunks,
                        decision,
                        threshold=config.ingestion.injection_scan.threshold,
                    )
                except Exception as exc:
                    mark_span_error(scan_span, exc)
                    raise
                set_span_attributes(
                    scan_span,
                    {
                        "injection_flagged": sum(
                            1 for chunk in all_chunks if chunk.has_injection
                        ),
                        "latency_ms": int(round((time.perf_counter() - scan_started) * 1000)),
                    },
                )
        flagged = sum(1 for chunk in all_chunks if chunk.has_injection)
        quality_report["injection_flagged"] = flagged

        dimensions = config.models.embedding_dimensions
        embeddings: list[list[float]] = []
        embed_started = time.perf_counter()
        with start_span(
            "ingestion.embed",
            index_version_id=str(version_id),
            tenant_id=tenant_id,
            collection_id=collection_id,
            model_name=config.models.embedding,
            embedding_model=config.models.embedding,
            chunks=len(all_chunks),
            batch_size=EMBEDDING_BATCH_SIZE,
        ) as embed_span:
            try:
                for start in range(0, len(all_chunks), EMBEDDING_BATCH_SIZE):
                    batch = all_chunks[start : start + EMBEDDING_BATCH_SIZE]
                    batch_embeddings = await llm.embed(
                        [chunk.content for chunk in batch], input_type="passage"
                    )
                    if len(batch_embeddings) != len(batch):
                        raise ValueError(
                            "Embedding provider returned a different number of vectors than inputs"
                        )
                    for vector in batch_embeddings:
                        if len(vector) != dimensions:
                            raise ValueError(
                                f"Embedding dimension mismatch: expected {dimensions}, got {len(vector)}"
                            )
                    embeddings.extend(batch_embeddings)
            except Exception as exc:
                mark_span_error(embed_span, exc)
                raise
            set_span_attributes(
                embed_span,
                {
                    "prompt_tokens": sum(int(chunk.token_count) for chunk in all_chunks),
                    "embeddings": len(embeddings),
                    "latency_ms": int(round((time.perf_counter() - embed_started) * 1000)),
                },
            )

        upsert_started = time.perf_counter()
        with start_span(
            "ingestion.index_upsert",
            index_version_id=str(version_id),
            tenant_id=tenant_id,
            collection_id=collection_id,
            dimensions=dimensions,
            chunks=len(all_chunks),
        ) as index_span:
            try:
                await search.create_index(
                    collection_id,
                    dimensions,
                    [field.model_dump() for field in config.metadata_schema],
                )
                collection_created = True
                await search.upsert_chunks(collection_id, all_chunks, embeddings)
            except Exception as exc:
                mark_span_error(index_span, exc)
                raise
            set_span_attributes(
                index_span,
                {
                    "embeddings": len(embeddings),
                    "latency_ms": int(round((time.perf_counter() - upsert_started) * 1000)),
                },
            )
        quality_report["embeddings"] = len(embeddings)

        updated = await registry.update_version(
            version_id,
            status="building",
            quality_report=quality_report,
        )
        return IngestionResult(
            version_id=version_id,
            collection_id=collection_id,
            status=updated.status,
            quality_report=quality_report,
            tenant_id=tenant_id,
        )
    except (ValueError, KeyError) as exc:
        quality_report["error"] = f"{type(exc).__name__}: {exc}"
        updated = await registry.update_version(
            version_id, status="gated_failed", quality_report=quality_report
        )
        return IngestionResult(
            version_id=version_id,
            collection_id=collection_id,
            status=updated.status,
            quality_report=quality_report,
            tenant_id=tenant_id,
        )
    except Exception as exc:
        quality_report["error"] = f"{type(exc).__name__}: {exc}"
        if collection_created:
            try:
                await search.delete_index(collection_id)
            except Exception:
                quality_report["cleanup_error"] = "failed to delete candidate collection"
        await registry.update_version(
            version_id, status="gated_failed", quality_report=quality_report
        )
        raise


async def _run_cli(
    config_path: str, paths: list[str], promote: bool, tenant_id: str = DEFAULT_TENANT_ID
) -> None:
    from src.adapters.decision.factory import build_decision_client
    from src.adapters.search.factory import build_search_backend
    from src.registry import build_index_registry

    load_dotenv()
    config = load_domain_config(config_path)
    candidates: list[Path] = []
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and child.suffix.lower() in {".pdf", ".docx", ".html", ".htm", ".md", ".markdown"}:
                    candidates.append(child)
        elif path.is_file():
            candidates.append(path)
    if not candidates:
        raise SystemExit("No supported files found. Pass files or directories to ingest.")
    sources = [
        SourceDocument(
            file_bytes=path.read_bytes(),
            filename=path.name,
            source_uri=str(path),
            metadata={"source_uri": str(path), "title": path.stem},
        )
        for path in candidates
    ]
    registry = build_index_registry()
    result = await ingest_documents(
        config,
        sources,
        registry=registry,
        search=build_search_backend(config),
        llm=LiteLLMClient(config.models),
        decision=build_decision_client(config),
        tenant_id=tenant_id,
    )
    if promote and result.status == "building":
        await registry.promote(result.version_id)
        result.status = "active"
    print(json.dumps(result.to_dict(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the gated ingestion pipeline.")
    parser.add_argument("--config", default="configs/regulatory_accounting.yaml")
    parser.add_argument("--promote", action="store_true", help="Activate the new version on success")
    parser.add_argument("--tenant-id", default=DEFAULT_TENANT_ID, help="Owning tenant (default: 'default')")
    parser.add_argument("paths", nargs="*", help="Files or directories to ingest")
    args = parser.parse_args()
    asyncio.run(_run_cli(args.config, args.paths, args.promote, args.tenant_id))


if __name__ == "__main__":
    main()
