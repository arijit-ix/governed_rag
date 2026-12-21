"""DocumentParser protocol (specs/02 §2)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.ingestion.ir import ParsedDocument


@runtime_checkable
class DocumentParser(Protocol):
    """Format parser: raw bytes + metadata -> canonical `ParsedDocument` IR."""

    mime_types: tuple[str, ...]
    extensions: tuple[str, ...]

    def parse(self, file_bytes: bytes, metadata: dict[str, Any]) -> ParsedDocument: ...
