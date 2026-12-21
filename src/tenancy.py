"""Tenant identity helpers for multi-tenant isolation (Phase 3, specs/05 §6).

A tenant is an opaque string identifier. ``"default"`` is the legacy single-tenant namespace so
existing deployments, keys, and collections keep working unchanged; every new tenant gets its own
Collections, registry rows, and trace partitioning.
"""

from __future__ import annotations

import re

DEFAULT_TENANT_ID = "default"
_TENANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SLUG_RE = re.compile(r"[^a-z0-9-]+")


def normalize_tenant_id(value: object | None = None) -> str:
    """Return the canonical tenant id, defaulting blank input to the legacy namespace."""
    if value is None:
        return DEFAULT_TENANT_ID
    text = str(value).strip()
    if not text:
        return DEFAULT_TENANT_ID
    if not _TENANT_RE.match(text):
        raise ValueError(
            "Invalid tenant_id: expected 1-64 characters of letters, digits, '.', '_' or '-' "
            "starting with a letter or digit."
        )
    return text


def tenant_slug(value: object | None = None) -> str:
    """Slugify a tenant id for use inside Agent Retrieval Collection IDs."""
    slug = _SLUG_RE.sub("-", normalize_tenant_id(value).lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug or DEFAULT_TENANT_ID


__all__ = ["DEFAULT_TENANT_ID", "normalize_tenant_id", "tenant_slug"]
