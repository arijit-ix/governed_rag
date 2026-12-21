"""DOCX parser using `python-docx` native OOXML styles (specs/02 §2)."""

from __future__ import annotations

import io
import re
from typing import Any

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.ingestion.ir import ParsedDocument
from src.ingestion.parsers.common import BlockDraft, build_parsed_document, resolve_doc_id

_HEADING_RE = re.compile(r"heading\s*([1-6])", re.IGNORECASE)
_LIST_RE = re.compile(r"list\s*(bullet|number)", re.IGNORECASE)


def _heading_level(paragraph: Paragraph) -> int | None:
    style = paragraph.style.name if paragraph.style is not None else ""
    match = _HEADING_RE.search(style or "")
    if match:
        return int(match.group(1))
    if style and style.strip().lower() == "title":
        return 1
    # Fall back to the paragraph outline level when a custom heading style is used.
    p_pr = paragraph._p.pPr
    if p_pr is not None:
        outline = p_pr.find(qn("w:outlineLvl"))
        if outline is not None:
            val = outline.get(qn("w:val"))
            if val is not None and val.isdigit() and int(val) < 6:
                return int(val) + 1
    return None


def _is_list(paragraph: Paragraph) -> bool:
    style = paragraph.style.name if paragraph.style is not None else ""
    return bool(style and _LIST_RE.search(style))


def _iter_block_items(parent: DocxDocument):
    body = parent.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, parent)
        elif child.tag == qn("w:tbl"):
            yield Table(child, parent)


class DocxParser:
    mime_types = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    extensions = (".docx",)

    def parse(self, file_bytes: bytes, metadata: dict[str, Any]) -> ParsedDocument:
        document = Document(io.BytesIO(file_bytes))
        heading_stack: list[str] = []
        drafts: list[BlockDraft] = []

        for item in _iter_block_items(document):
            if isinstance(item, Table):
                for row in item.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    text = " | ".join(cell for cell in cells if cell)
                    if text:
                        drafts.append(
                            BlockDraft(
                                block_type="paragraph",
                                text=text,
                                section_path=list(heading_stack),
                            )
                        )
                continue

            text = item.text.strip()
            if not text:
                continue
            level = _heading_level(item)
            if level is not None:
                heading_stack = heading_stack[: level - 1] + [text]
                drafts.append(
                    BlockDraft(
                        block_type="heading",
                        text=text,
                        heading_level=level,
                        section_path=list(heading_stack),
                    )
                )
            elif _is_list(item):
                drafts.append(
                    BlockDraft(block_type="list", text=text, section_path=list(heading_stack))
                )
            else:
                drafts.append(
                    BlockDraft(block_type="paragraph", text=text, section_path=list(heading_stack))
                )

        doc_id = resolve_doc_id(metadata, file_bytes)
        source_uri = str(metadata.get("source_uri", ""))
        core_title = document.core_properties.title or ""
        title = str(metadata.get("title") or (heading_stack[0] if heading_stack else "") or core_title)
        return build_parsed_document(
            drafts,
            doc_id=doc_id,
            source_uri=source_uri,
            mime_type=str(
                metadata.get("mime_type")
                or "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            ),
            title=title,
            metadata=metadata,
        )
