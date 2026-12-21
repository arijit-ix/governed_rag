"""Temporal ("as of") helpers for versioned regulatory standards (Phase 3, specs/05 §6).

Each document (and therefore each chunk) carries a validity window
``[effective_from, effective_until)`` as ISO ``YYYY-MM-DD`` strings; an empty bound means
open-ended. A query may pin an ``as_of`` date: only chunks effective on that date are
eligible for retrieval, so a superseded standard never answers a historical question and a
future standard never answers a current one. ISO dates compare correctly lexicographically,
which keeps the hot path free of date parsing; parsing happens once at the API/ingest edges.
"""

from __future__ import annotations

from datetime import date, datetime

NO_AS_OF = ""


def parse_iso_date(value: object, *, field: str = "date") -> date:
    """Parse an ISO date (or datetime) into a ``date``; ValueError on anything else."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD), got empty value")
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


def normalize_as_of(value: object | None = None) -> str:
    """Canonical ``YYYY-MM-DD`` for a query ``as_of``; ``""`` means no temporal pin."""
    if value is None:
        return NO_AS_OF
    if isinstance(value, str) and not value.strip():
        return NO_AS_OF
    return parse_iso_date(value, field="as_of").isoformat()


def normalize_window_bound(value: object | None, *, field: str) -> str:
    """Canonical ISO bound for ingestion metadata; ``""`` means open-ended."""
    if value is None:
        return NO_AS_OF
    if isinstance(value, str) and not value.strip():
        return NO_AS_OF
    return parse_iso_date(value, field=field).isoformat()


def is_effective_at(effective_from: object, effective_until: object, as_of: object) -> bool:
    """True when ``as_of`` falls inside ``[effective_from, effective_until)``.

    Empty/garbled chunk bounds are treated as unbounded (legacy payloads predate temporal
    stamping); the query side is always normalized before it reaches here.
    """
    target = normalize_as_of(as_of)
    if not target:
        return True
    start = _bound_or_none(effective_from)
    end = _bound_or_none(effective_until)
    if start is not None and target < start:
        return False
    if end is not None and target >= end:
        return False
    return True


def _bound_or_none(value: object) -> str | None:
    try:
        normalized = normalize_window_bound(value, field="effective bound")
    except ValueError:
        return None
    return normalized or None


__all__ = [
    "NO_AS_OF",
    "is_effective_at",
    "normalize_as_of",
    "normalize_window_bound",
    "parse_iso_date",
]
