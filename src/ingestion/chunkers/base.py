"""Chunker protocol (specs/02 §3)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.config.models import ChunkingConfig
from src.ingestion.ir import Chunk, ParsedDocument


@runtime_checkable
class Chunker(Protocol):
    name: str

    def chunk(self, doc: ParsedDocument, config: ChunkingConfig) -> list[Chunk]: ...
