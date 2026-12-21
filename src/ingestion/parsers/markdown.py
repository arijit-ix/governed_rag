"""Markdown parser using `markdown-it-py` tokens (specs/02 §2).

Token-based parsing avoids regex pitfalls such as `#` comments inside fenced code blocks.
"""

from __future__ import annotations

from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from src.ingestion.ir import ParsedDocument
from src.ingestion.parsers.common import BlockDraft, build_parsed_document, resolve_doc_id

_HEADING_TAGS = {f"h{level}": level for level in range(1, 7)}


def _inline_text(token: Token) -> str:
    if token.children:
        parts: list[str] = []
        for child in token.children:
            if child.type in {"text", "code_inline"}:
                parts.append(child.content)
            elif child.type in {"softbreak", "hardbreak"}:
                parts.append(" ")
            elif child.type == "image":
                alt = child.content or ""
                if alt:
                    parts.append(alt)
            elif child.type == "html_inline":
                parts.append(child.content)
            elif child.type in {"link_open", "link_close", "em_open", "em_close", "strong_open", "strong_close"}:
                continue
            else:
                # Nested inline children (e.g. emphasis) fall back to content if present.
                parts.append(child.content)
        return "".join(parts)
    return token.content


class MarkdownParser:
    mime_types = ("text/markdown", "text/x-markdown", "text/plain")
    extensions = (".md", ".markdown")

    def __init__(self) -> None:
        self._md = MarkdownIt("commonmark").enable("table")

    def parse(self, file_bytes: bytes, metadata: dict[str, Any]) -> ParsedDocument:
        text = file_bytes.decode("utf-8-sig", errors="replace")
        tokens = self._md.parse(text)

        drafts: list[BlockDraft] = []
        # (level, text) pairs; popping by level handles skipped levels and documents that
        # do not start with an H1 without retaining stale sibling headings.
        heading_stack: list[tuple[int, str]] = []
        list_depth = 0

        def current_path() -> list[str]:
            return [text for _, text in heading_stack]

        in_paragraph = False
        paragraph_is_list = False
        paragraph_parts: list[str] = []
        heading_level: int | None = None
        heading_parts: list[str] = []

        def flush_paragraph() -> None:
            nonlocal paragraph_parts, in_paragraph, paragraph_is_list
            if not in_paragraph:
                return
            content = " ".join(part.strip() for part in paragraph_parts if part.strip()).strip()
            if content:
                drafts.append(
                    BlockDraft(
                        block_type="list" if paragraph_is_list else "paragraph",
                        text=content,
                        section_path=current_path(),
                    )
                )
            paragraph_parts = []
            in_paragraph = False
            paragraph_is_list = False

        for token in tokens:
            if token.type in {"bullet_list_open", "ordered_list_open"}:
                list_depth += 1
            elif token.type in {"bullet_list_close", "ordered_list_close"}:
                list_depth = max(0, list_depth - 1)
            elif token.type == "heading_open":
                flush_paragraph()
                level = _HEADING_TAGS.get(token.tag, 1)
                heading_level = level
                heading_parts = []
            elif token.type == "heading_close":
                content = " ".join(heading_parts).strip()
                if content:
                    resolved_level = heading_level or 1
                    while heading_stack and heading_stack[-1][0] >= resolved_level:
                        heading_stack.pop()
                    heading_stack.append((resolved_level, content))
                    drafts.append(
                        BlockDraft(
                            block_type="heading",
                            text=content,
                            heading_level=heading_level,
                            section_path=current_path(),
                        )
                    )
                heading_level = None
                heading_parts = []
            elif token.type == "inline":
                if heading_level is not None:
                    heading_parts.append(_inline_text(token))
                else:
                    # Paragraphs and tight list items both surface as inline tokens.
                    if not in_paragraph:
                        in_paragraph = True
                        paragraph_parts = []
                    paragraph_is_list = list_depth > 0
                    paragraph_parts.append(_inline_text(token))
            elif token.type == "paragraph_open":
                flush_paragraph()
                in_paragraph = True
                paragraph_is_list = list_depth > 0
                paragraph_parts = []
            elif token.type == "paragraph_close":
                flush_paragraph()
            elif token.type in {"fence", "code_block"}:
                flush_paragraph()
                code = token.content.rstrip("\n")
                if code.strip():
                    drafts.append(
                        BlockDraft(
                            block_type="code",
                            text=code,
                            section_path=current_path(),
                        )
                    )

        flush_paragraph()

        doc_id = resolve_doc_id(metadata, file_bytes)
        source_uri = str(metadata.get("source_uri", ""))
        title = str(metadata.get("title") or (heading_stack[0][1] if heading_stack else ""))
        return build_parsed_document(
            drafts,
            doc_id=doc_id,
            source_uri=source_uri,
            mime_type=str(metadata.get("mime_type") or "text/markdown"),
            title=title,
            metadata=metadata,
        )
