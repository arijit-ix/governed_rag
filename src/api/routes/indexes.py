"""Index admin routes over the versioned registry (specs/04 §5.1)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request

from src.api.auth import require_api_key
from src.registry import (
    IndexVersion,
    IndexVersionNotFoundError,
    IndexVersionNotPromotableError,
)
from src.tenancy import normalize_tenant_id

router = APIRouter(prefix="/v1/indexes", tags=["indexes"], dependencies=[Depends(require_api_key)])


def _activation_response(version: IndexVersion) -> dict[str, Any]:
    return version.to_dict()


async def _activate(
    request: Request,
    action: Callable[[UUID], Awaitable[IndexVersion]],
    version_id: UUID,
    tenant_id: str,
) -> dict[str, Any]:
    # Tenant must own the version; cross-tenant ids are reported as unknown.
    existing = await request.app.state.registry.get_version(version_id)
    if existing is None or normalize_tenant_id(existing.tenant_id) != normalize_tenant_id(tenant_id):
        raise HTTPException(
            status_code=404, detail=f"Unknown index version: {version_id}"
        )
    try:
        version = await action(version_id)
    except IndexVersionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexVersionNotPromotableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _activation_response(version)


@router.get("")
async def list_indexes(
    request: Request,
    tenant_id: str = Depends(require_api_key),
    domain_name: str | None = None,
) -> list[dict[str, Any]]:
    versions = await request.app.state.registry.list_versions(
        domain_name, tenant_id=tenant_id
    )
    return [version.to_dict() for version in versions]


@router.post("/{version_id}/promote")
async def promote_index(
    request: Request, version_id: UUID, tenant_id: str = Depends(require_api_key)
) -> dict[str, Any]:
    return await _activate(request, request.app.state.registry.promote, version_id, tenant_id)


@router.post("/{version_id}/rollback")
async def rollback_index(
    request: Request, version_id: UUID, tenant_id: str = Depends(require_api_key)
) -> dict[str, Any]:
    return await _activate(request, request.app.state.registry.rollback, version_id, tenant_id)
