from __future__ import annotations

import re

import pytest

from src.config.models import ChunkingConfig
from src.ingestion.chunkers import get_chunker
from src.ingestion.chunkers.recursive import RecursiveChunker
from src.ingestion.chunkers.structure_aware import StructureAwareChunker
from src.ingestion.chunkers.token_capper import enforce_token_limits
from src.ingestion.ir import Block, Chunk, ParsedDocument
from src.ingestion.tokens import count_tokens, split_text_by_tokens

RFC1035_RE = re.compile(r"^[a-z][a-z0-9-]{0,62}$")


def _block(
    index: int,
    text: str,
    *,
    section_path: list[str],
    block_type: str = "paragraph",
    page_number: int | None = 1,
) -> Block:
    start = index * 1000
    return Block(
        block_id=f"b{index:04d}",
        block_type=block_type,
        text=text,
        section_path=section_path,
        page_number=page_number,
        char_start=start,
        char_end=start + len(text),
    )


def _doc(blocks: list[Block]) -> ParsedDocument:
    full_text = "\n\n".join(block.text for block in blocks)
    cursor = 0
    fixed: list[Block] = []
    for block in blocks:
        fixed.append(
            block.model_copy(
                update={"char_start": cursor, "char_end": cursor + len(block.text)}
            )
        )
        cursor += len(block.text) + 2
    return ParsedDocument(
        doc_id="doc-1",
        source_uri="doc.md",
        mime_type="text/markdown",
        title="Audit Guide",
        metadata={"custom_metadata": {"jurisdiction": "US"}},
        full_text=full_text,
        blocks=fixed,
    )


def test_count_tokens_and_split_text_by_tokens_respect_caps_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    assert count_tokens(text) > 100
    spans = split_text_by_tokens(text, max_tokens=40, overlap_tokens=10)
    assert len(spans) >= 3
    previous_end = None
    for start, end in spans:
        piece = text[start:end]
        assert count_tokens(piece) <= 40
        assert not piece.startswith(" ") and not piece.endswith(" ")
        if previous_end is not None:
            assert start < previous_end  # overlapping progress
        previous_end = end
    # The last span reaches the end of the text.
    assert text[spans[-1][0] : spans[-1][1]].endswith("word119")
    assert [count_tokens(text[start:end]) for start, end in spans[:1]]


def test_split_text_by_tokens_splits_oversized_atoms() -> None:
    single_token_run = "x" * 4000  # tokenizes into many tokens without whitespace
    spans = split_text_by_tokens(single_token_run, max_tokens=50, overlap_tokens=0)
    assert len(spans) > 1
    assert all(count_tokens(single_token_run[start:end]) <= 50 for start, end in spans)
    assert "".join(single_token_run[start:end] for start, end in spans) == single_token_run


def test_split_text_by_tokens_validates_arguments() -> None:
    with pytest.raises(ValueError):
        split_text_by_tokens("hello", max_tokens=0)
    with pytest.raises(ValueError):
        split_text_by_tokens("hello", max_tokens=10, overlap_tokens=-1)
    with pytest.raises(ValueError):
        split_text_by_tokens("hello", max_tokens=10, overlap_tokens=10)


def test_structure_aware_chunker_splits_on_section_change_and_adds_breadcrumb() -> None:
    blocks = [
        _block(0, "Planning paragraph " * 20, section_path=["Audit", "Planning"], page_number=1),
        _block(1, "More planning text " * 20, section_path=["Audit", "Planning"], page_number=1),
        _block(2, "Risk paragraph " * 25, section_path=["Audit", "Risk"], page_number=2),
    ]
    doc = _doc(blocks)
    config = ChunkingConfig(strategy="structure_aware", max_tokens=1000, min_tokens=10, overlap_tokens=10)
    chunks = StructureAwareChunker().chunk(doc, config)

    assert len(chunks) == 2
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert chunks[0].content.startswith("Section: Audit > Planning")
    assert chunks[1].content.startswith("Section: Audit > Risk")
    assert chunks[0].section_path == ["Audit", "Planning"]
    assert chunks[1].page_numbers == [2]
    assert chunks[0].title == "Audit Guide"
    assert chunks[0].custom_metadata == {"jurisdiction": "US"}
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert all(RFC1035_RE.match(chunk.chunk_id) for chunk in chunks)
    assert all(chunk.token_count == count_tokens(chunk.content) for chunk in chunks)


def test_structure_aware_chunker_respects_max_tokens() -> None:
    blocks = [
        _block(i, f"Paragraph {i} " + "content " * 120, section_path=["Big Section"])
        for i in range(6)
    ]
    doc = _doc(blocks)
    config = ChunkingConfig(strategy="structure_aware", max_tokens=250, min_tokens=10, overlap_tokens=10)
    chunks = StructureAwareChunker().chunk(doc, config)
    assert len(chunks) > 1
    assert all(chunk.token_count <= 250 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_recursive_chunker_splits_long_text_with_overlap_and_metadata() -> None:
    blocks = [
        _block(0, " ".join(f"audit{i}" for i in range(400)), section_path=["Audit", "Scope"], page_number=3)
    ]
    doc = _doc(blocks)
    config = ChunkingConfig(strategy="recursive", max_tokens=120, min_tokens=10, overlap_tokens=20)
    chunks = RecursiveChunker().chunk(doc, config)
    assert len(chunks) > 1
    assert all(chunk.token_count <= 120 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.section_path == ["Audit", "Scope"] for chunk in chunks)
    assert all(chunk.page_numbers == [3] for chunk in chunks)
    assert chunks[0].content.split()[0] == "audit0"
    assert chunks[-1].content.split()[-1] == "audit399"


def test_token_capper_splits_oversized_and_merges_tiny_chunks() -> None:
    config = ChunkingConfig(strategy="structure_aware", max_tokens=60, min_tokens=25, overlap_tokens=5)
    huge_content = " ".join(f"token{i}" for i in range(400))
    huge = Chunk(
        chunk_id="",
        doc_id="doc-1",
        title="T",
        chunk_index=0,
        section_path=["S"],
        page_numbers=[1],
        char_start=0,
        char_end=len(huge_content),
        content=huge_content,
        token_count=count_tokens(huge_content),
    )
    split = enforce_token_limits("doc-1", [huge], config)
    assert len(split) > 1
    assert all(chunk.token_count <= 60 for chunk in split)
    assert [chunk.chunk_index for chunk in split] == list(range(len(split)))
    assert all(RFC1035_RE.match(chunk.chunk_id) for chunk in split)

    small_a = huge.model_copy(
        update={"content": "tiny one", "token_count": count_tokens("tiny one"), "section_path": ["A"]}
    )
    small_b = huge.model_copy(
        update={
            "content": "tiny two",
            "token_count": count_tokens("tiny two"),
            "section_path": ["A"],
            "page_numbers": [2],
        }
    )
    other_section = huge.model_copy(
        update={
            "content": "other tiny",
            "token_count": count_tokens("other tiny"),
            "section_path": ["B"],
        }
    )
    merged = enforce_token_limits("doc-1", [small_a, small_b, other_section], config)
    assert len(merged) == 2
    assert merged[0].section_path == ["A"]
    assert "tiny one" in merged[0].content and "tiny two" in merged[0].content
    assert merged[0].page_numbers == [1, 2]
    assert merged[1].section_path == ["B"]
    assert [chunk.chunk_index for chunk in merged] == [0, 1]


def test_chunker_registry_resolves_by_config_or_name() -> None:
    config = ChunkingConfig(strategy="structure_aware")
    assert isinstance(get_chunker(config), StructureAwareChunker)
    assert isinstance(get_chunker("recursive"), RecursiveChunker)
    with pytest.raises(KeyError):
        get_chunker("unknown")
