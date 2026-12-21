"""Ingestion endpoint: multipart upload or JSON `source_uris` list (specs/04 §5.1)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.datastructures import UploadFile as StarletteUploadFile

from src.api.auth import assert_tenant_matches, require_api_key
from src.ingestion.pipeline import SourceDocument, ingest_documents

router = APIRouter(prefix="/v1", tags=["ingestion"], dependencies=[Depends(require_api_key)])


def _parse_metadata_field(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=400, detail="'metadata' must be a JSON object."
            ) from exc
        if not isinstance(decoded, dict):
            raise HTTPException(status_code=400, detail="'metadata' must be a JSON object.")
        return decoded
    raise HTTPException(status_code=400, detail="'metadata' must be a JSON object.")


def _resolve_source_path(uri: str) -> Path | None:
    # Windows drive paths (`C:\dir\file.md`) look like a URL scheme to urlparse.
    if re.match(r"^[A-Za-z]:[\\/]", uri) or uri.startswith("\\\\"):
        return Path(uri)
    parsed = urlparse(uri)
    if parsed.scheme == "":
        return Path(uri)
    if parsed.scheme == "file":
        raw_path = unquote(parsed.path)
        if parsed.netloc:
            raw_path = f"//{parsed.netloc}{raw_path}"
        if re.match(r"^/[A-Za-z]:", raw_path):
            raw_path = raw_path[1:]
        return Path(raw_path)
    # Remote schemes (http/https/gs/...) are intentionally unsupported on the synchronous
    # admin endpoint: the API fetches bytes lazily from local storage instead of acting as
    # an open SSRF proxy.
    return None


async def _collect_sources(request: Request) -> list[SourceDocument]:
    content_type = request.headers.get("content-type", "")
    sources: list[SourceDocument] = []

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        uploads: list[StarletteUploadFile] = []
        for field_name in ("files", "file"):
            uploads.extend(
                item
                for item in form.getlist(field_name)
                if isinstance(item, StarletteUploadFile)
            )
        if not uploads:
            raise HTTPException(
                status_code=400,
                detail="Multipart upload requires at least one file in 'files' (or 'file').",
            )
        shared_metadata = _parse_metadata_field(form.get("metadata"))
        for upload in uploads:
            filename = upload.filename or "document"
            data = await upload.read()
            metadata = dict(shared_metadata)
            metadata.setdefault("title", Path(filename).stem)
            content_type_value = upload.content_type
            if content_type_value and content_type_value != "application/octet-stream":
                metadata.setdefault("mime_type", content_type_value)
            metadata["source_uri"] = f"upload://{filename}"
            sources.append(
                SourceDocument(
                    file_bytes=data,
                    filename=filename,
                    source_uri=f"upload://{filename}",
                    metadata=metadata,
                )
            )
        return sources

    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001 - invalid JSON body
        raise HTTPException(
            status_code=400,
            detail="Expected a JSON body with 'source_uris' or multipart file uploads.",
        ) from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object.")
    raw_uris = body.get("source_uris")
    if (
        not isinstance(raw_uris, list)
        or not raw_uris
        or not all(isinstance(uri, str) and uri.strip() for uri in raw_uris)
    ):
        raise HTTPException(
            status_code=400,
            detail="'source_uris' must be a non-empty list of local file paths or file:// URIs.",
        )
    shared_metadata = _parse_metadata_field(body.get("metadata"))
    for uri in raw_uris:
        path = _resolve_source_path(uri)
        if path is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported source_uri scheme (use a local path or file://): {uri}",
            )
        if not path.is_file():
            raise HTTPException(status_code=400, detail=f"Source not found: {uri}")
        metadata = dict(shared_metadata)
        metadata.setdefault("title", path.stem)
        metadata["source_uri"] = uri
        sources.append(
            SourceDocument(
                file_bytes=path.read_bytes(),
                filename=path.name,
                source_uri=uri,
                metadata=metadata,
            )
        )
    return sources


@router.post("/ingest", status_code=202)
async def ingest(
    request: Request, tenant_id: str = Depends(require_api_key)
) -> dict[str, Any]:
    sources = await _collect_sources(request)
    for source in sources:
        assert_tenant_matches((source.metadata or {}).get("tenant_id"), tenant_id)
    state = request.app.state
    result = await ingest_documents(
        state.config,
        sources,
        registry=state.registry,
        search=state.search,
        llm=state.llm,
        decision=state.decision,
        tenant_id=tenant_id,
    )
    return result.to_dict()
