"""Chunker registry, resolved from `ingestion.chunking.strategy` (specs/02 §3)."""

from __future__ import annotations

from src.config.models import ChunkingConfig
from src.ingestion.chunkers.base import Chunker

CHUNKER_REGISTRY: dict[str, Chunker] = {}


def register_chunker(chunker: Chunker) -> Chunker:
    CHUNKER_REGISTRY[chunker.name] = chunker
    return chunker


def get_chunker(strategy: ChunkingConfig | str) -> Chunker:
    name = strategy if isinstance(strategy, str) else strategy.strategy
    try:
        return CHUNKER_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"No chunker registered for strategy {name!r}") from exc


def _register_builtin_chunkers() -> None:
    from src.ingestion.chunkers.recursive import RecursiveChunker
    from src.ingestion.chunkers.structure_aware import StructureAwareChunker

    register_chunker(RecursiveChunker())
    register_chunker(StructureAwareChunker())


_register_builtin_chunkers()

__all__ = ["CHUNKER_REGISTRY", "Chunker", "get_chunker", "register_chunker"]
