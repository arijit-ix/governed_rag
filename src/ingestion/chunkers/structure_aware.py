"""Structure-aware chunker (specs/02 §3).

Walks `doc.blocks`, starting a new chunk whenever `section_path` changes or the token budget is
reached, and prepends a section breadcrumb header so embeddings/rerankers keep structure.
"""

from __future__ import annotations

from src.config.models import ChunkingConfig
from src.ingestion.chunkers.common import (
    custom_metadata_from_doc,
    finalize_chunks,
    page_numbers_for,
)
from src.ingestion.ir import Block, Chunk, ParsedDocument
from src.ingestion.tokens import count_tokens


def _render(blocks: list[Block], section_path: list[str]) -> str:
    body = "\n\n".join(block.text for block in blocks)
    if section_path:
        header = f"Section: {' > '.join(section_path)}"
        return f"{header}\n\n{body}"
    return body


class StructureAwareChunker:
    name = "structure_aware"

    def chunk(self, doc: ParsedDocument, config: ChunkingConfig) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_blocks: list[Block] = []
        current_section: list[str] = []

        def flush() -> None:
            nonlocal current_blocks
            if not current_blocks:
                return
            content = _render(current_blocks, current_section)
            chunks.append(
                Chunk(
                    chunk_id="",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    chunk_index=0,
                    section_path=list(current_section),
                    page_numbers=page_numbers_for(current_blocks),
                    char_start=current_blocks[0].char_start,
                    char_end=current_blocks[-1].char_end,
                    content=content,
                    token_count=count_tokens(content),
                    custom_metadata=custom_metadata_from_doc(doc),
                )
            )
            current_blocks = []

        for block in doc.blocks:
            if not block.text.strip():
                continue
            if block.block_type == "heading":
                # Headings live in the `Section: ...` breadcrumb header rather than the body;
                # on a section change they close the prior chunk so heading-only orphans are
                # never emitted.
                if current_blocks and block.section_path != current_section:
                    flush()
                continue
            if current_blocks and block.section_path != current_section:
                flush()
            if current_blocks:
                candidate = _render([*current_blocks, block], current_section)
                if count_tokens(candidate) > config.max_tokens:
                    flush()
            if not current_blocks:
                current_section = list(block.section_path)
            current_blocks.append(block)

        flush()
        return finalize_chunks(doc.doc_id, chunks)
