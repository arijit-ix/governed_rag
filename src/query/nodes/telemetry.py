"""Shared span attribute helpers for query nodes."""

from __future__ import annotations

from typing import Any

from src.ingestion.tokens import count_tokens
from src.query.context import QueryContext
from src.query.state import QueryState
from src.temporal import normalize_as_of
from src.tenancy import normalize_tenant_id


def state_attributes(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    return {
        "trace_id": state.get("trace_id"),
        "tenant_id": normalize_tenant_id(state.get("tenant_id")),
        "as_of": normalize_as_of(state.get("as_of")),
        "index_version_id": state.get("active_version_id"),
        "collection_id": state.get("active_collection_id"),
        "config_version": ctx.config.domain.config_version,
    }


def token_attributes(prompt: str, completion: str) -> dict[str, int]:
    return {
        "prompt_tokens": count_tokens(prompt),
        "completion_tokens": count_tokens(completion),
    }
