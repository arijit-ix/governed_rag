"""Bearer-token auth shared by every `/v1` endpoint (specs/03 §4, specs/04 §5.2, Phase 3).

Tenant identity is derived from the credential, never asserted by the client:

* ``TENANT_API_KEYS_JSON`` — per-tenant keys as a JSON object, e.g.
  ``{"acme": "secret-a", "globex": "secret-b"}``. Each key is bound to its tenant.
* ``API_KEY`` — legacy single key, bound to the ``default`` tenant unless the caller sends
  an ``X-Tenant-ID`` header (multi-tenant deployments should prefer per-tenant keys).

A tenant-key caller that also sends a mismatched ``X-Tenant-ID`` is rejected with 403.
"""

from __future__ import annotations

import hmac
import json
import os

from fastapi import Header, HTTPException, status

from src.config.env import load_dotenv
from src.tenancy import normalize_tenant_id


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _forbidden(detail: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)


def tenant_api_keys() -> dict[str, str]:
    """Parse TENANT_API_KEYS_JSON ({tenant: api_key}); empty when unset."""
    raw = os.environ.get("TENANT_API_KEYS_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="TENANT_API_KEYS_JSON is not set to a valid JSON object on the server.",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="TENANT_API_KEYS_JSON must be a JSON object mapping tenant_id to API key.",
        )
    keys: dict[str, str] = {}
    for tenant, key in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="TENANT_API_KEYS_JSON contains an empty API key on the server.",
            )
        try:
            keys[normalize_tenant_id(str(tenant))] = key.strip()
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"TENANT_API_KEYS_JSON contains an invalid tenant_id: {tenant!r}",
            ) from exc
    return keys


def require_api_key(
    authorization: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
) -> str:
    """Authenticate the bearer token and return the bound tenant_id."""
    load_dotenv()
    expected = os.environ.get("API_KEY", "").strip()
    tenant_keys = tenant_api_keys()
    if not expected and not tenant_keys:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API_KEY is not configured on the server.",
        )
    if not authorization:
        raise _unauthorized("Missing Authorization header.")
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise _unauthorized("Expected 'Authorization: Bearer <API_KEY>'.")

    declared = x_tenant_id.strip() if x_tenant_id and x_tenant_id.strip() else None

    # Per-tenant key: the tenant is bound to the credential.
    for tenant, key in tenant_keys.items():
        if hmac.compare_digest(token, key):
            if declared is not None and normalize_tenant_id(declared) != tenant:
                raise _forbidden("X-Tenant-ID does not match the tenant bound to this API key.")
            return tenant

    # Legacy single key: default tenant unless explicitly routed via header.
    if expected and hmac.compare_digest(token, expected):
        if declared is None:
            return normalize_tenant_id(None)
        try:
            return normalize_tenant_id(declared)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

    raise _unauthorized("Invalid API key.")


def assert_tenant_matches(declared: object | None, tenant_id: str) -> None:
    """403 when a request body/metadata declares a tenant other than the authenticated one."""
    if declared is None or (isinstance(declared, str) and not declared.strip()):
        return
    try:
        declared_tenant = normalize_tenant_id(declared)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc
    if declared_tenant != normalize_tenant_id(tenant_id):
        raise _forbidden(
            f"Request declares tenant {declared_tenant!r} but the authenticated tenant "
            f"is {tenant_id!r}."
        )
