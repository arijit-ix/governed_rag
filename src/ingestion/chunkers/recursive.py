"""Recursive baseline chunker (specs/02 §3).

Splits `doc.full_text` on token-bounded word boundaries (`max_tokens`, `overlap_tokens`) and
maps each resulting `(char_start, char_end)` span back to overlapping `Block`s so it inherits
`section_path` and `page_numbers`. Serves as the clean baseline for benchmark ablations.
"""

from __future__ import annotations

from src.config.models import ChunkingConfig
from src.ingestion.chunkers.common import (
    custom_metadata_from_doc,
    finalize_chunks,
    page_numbers_for,
)
from src.ingestion.ir import Block, Chunk, ParsedDocument
from src.ingestion.tokens import count_tokens, split_text_by_tokens


def _overlapping_blocks(blocks: list[Block], char_start: int, char_end: int) -> list[Block]:
    overlapping = [
        block
        for block in blocks
        if block.char_end > char_start and block.char_start < char_end
    ]
    return overlapping


class RecursiveChunker:
    name = "recursive"

    def chunk(self, doc: ParsedDocument, config: ChunkingConfig) -> list[Chunk]:
        spans = split_text_by_tokens(doc.full_text, config.max_tokens, config.overlap_tokens)
        custom_metadata = custom_metadata_from_doc(doc)
        chunks: list[Chunk] = []
        for char_start, char_end in spans:
            content = doc.full_text[char_start:char_end].strip()
            if not content:
                continue
            overlapping = _overlapping_blocks(doc.blocks, char_start, char_end)
            if overlapping:
                best = max(
                    overlapping,
                    key=lambda block: min(block.char_end, char_end)
                    - max(block.char_start, char_start),
                )
                section_path = list(best.section_path)
                page_numbers = page_numbers_for(overlapping)
            else:
                section_path = []
                page_numbers = []
            chunks.append(
                Chunk(
                    chunk_id="",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    chunk_index=0,
                    section_path=section_path,
                    page_numbers=page_numbers,
                    char_start=char_start,
                    char_end=char_end,
                    content=content,
                    token_count=count_tokens(content),
                    custom_metadata=dict(custom_metadata),
                )
            )
        return finalize_chunks(doc.doc_id, chunks)
