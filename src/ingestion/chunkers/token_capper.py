"""Deterministic hard token cap post-processor (specs/02 §3).

Enforces two invariants after any chunker:

* Ceiling: splits any chunk larger than `max_tokens` (e.g., a massive uninterrupted paragraph
  or code block) so no chunk overflows the embedding model's context limit.
* Floor: merges tiny chunks (`< min_tokens`) with an adjacent chunk in the same `section_path`
  when the combined size stays within `max_tokens`.
"""

from __future__ import annotations

from src.config.models import ChunkingConfig
from src.ingestion.chunkers.common import finalize_chunks
from src.ingestion.ir import Chunk
from src.ingestion.tokens import count_tokens, split_text_by_tokens


def _split_oversized(chunk: Chunk, config: ChunkingConfig) -> list[Chunk]:
    if chunk.token_count <= config.max_tokens:
        return [chunk]
    spans = split_text_by_tokens(chunk.content, config.max_tokens, config.overlap_tokens)
    if len(spans) <= 1:
        return [chunk.model_copy(update={"token_count": count_tokens(chunk.content)})]
    span_chars = max(1, chunk.char_end - chunk.char_start)
    content_chars = max(1, len(chunk.content))
    scale = span_chars / content_chars
    pieces: list[Chunk] = []
    for start, end in spans:
        content = chunk.content[start:end]
        piece_start = chunk.char_start + int(start * scale)
        piece_end = min(chunk.char_end, chunk.char_start + int(end * scale))
        if piece_end <= piece_start:
            piece_end = min(chunk.char_end, piece_start + 1)
        pieces.append(
            chunk.model_copy(
                update={
                    "content": content,
                    "token_count": count_tokens(content),
                    "char_start": piece_start,
                    "char_end": piece_end,
                }
            )
        )
    return pieces


def _merge(left: Chunk, right: Chunk, token_count: int) -> Chunk:
    content = f"{left.content.rstrip()}\n\n{right.content.lstrip()}"
    return left.model_copy(
        update={
            "content": content,
            "token_count": token_count,
            "char_end": max(left.char_end, right.char_end),
            "page_numbers": sorted(set(left.page_numbers) | set(right.page_numbers)),
        }
    )


def enforce_token_limits(doc_id: str, chunks: list[Chunk], config: ChunkingConfig) -> list[Chunk]:
    expanded: list[Chunk] = []
    for chunk in chunks:
        expanded.extend(_split_oversized(chunk, config))

    merged: list[Chunk] = []
    for chunk in expanded:
        if merged:
            previous = merged[-1]
            if (
                previous.section_path == chunk.section_path
                and (
                    chunk.token_count < config.min_tokens
                    or previous.token_count < config.min_tokens
                )
            ):
                combined_content = f"{previous.content.rstrip()}\n\n{chunk.content.lstrip()}"
                combined_tokens = count_tokens(combined_content)
                if combined_tokens <= config.max_tokens:
                    merged[-1] = _merge(previous, chunk, combined_tokens)
                    continue
        merged.append(chunk)

    for chunk in merged:
        if chunk.token_count > config.max_tokens:
            raise ValueError(
                f"Chunk {chunk.chunk_id or '<new>'} exceeds max_tokens "
                f"({chunk.token_count} > {config.max_tokens})"
            )
    return finalize_chunks(doc_id, merged)
