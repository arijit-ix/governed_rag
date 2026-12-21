"""PDF parser using PyMuPDF (`pymupdf`) with TOC + font heading inference (specs/02 §2).

Preserves `section_path` (TOC/bookmarks and font-inferred headings), `page_number`, and exact
character offsets in `ParsedDocument.full_text`. Pages with fewer than ~50 extracted characters
are recorded in `metadata["needs_ocr_pages"]` (and `metadata["needs_ocr"] = True`) so the
ingestion report can surface scanned pages.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pymupdf

from src.ingestion.ir import ParsedDocument
from src.ingestion.parsers.common import BlockDraft, build_parsed_document, resolve_doc_id

_WS_RE = re.compile(r"\s+")
_BULLET_RE = re.compile(r"^(\u2022|\u2023|\u25e6|\u2043|-|\*)\s+")
_MIN_PAGE_CHARS = 50


def _normalize_title(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _body_font_size(doc: pymupdf.Document) -> float:
    sizes: Counter[float] = Counter()
    for page_index in range(min(doc.page_count, 25)):
        page = doc.load_page(page_index)
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if text:
                        sizes[round(float(span.get("size", 0.0)), 1)] += len(text)
    return sizes.most_common(1)[0][0] if sizes else 11.0


def _font_heading_level(
    block: dict[str, Any], body_size: float, toc_levels: dict[str, int]
) -> int | None:
    spans = [
        span
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    if not spans:
        return None
    text = " ".join(span.get("text", "").strip() for span in spans).strip()
    toc_level = toc_levels.get(_normalize_title(text))
    max_size = max(float(span.get("size", 0.0)) for span in spans)
    all_bold = all(
        bool(int(span.get("flags", 0)) & 16) or "bold" in str(span.get("font", "")).lower()
        for span in spans
    )
    if toc_level is not None:
        return toc_level
    if max_size >= body_size * 1.55:
        return 1
    if max_size >= body_size * 1.3:
        return 2
    if max_size >= body_size * 1.12 or (all_bold and len(text) <= 160):
        return 3
    return None


class PdfParser:
    mime_types = ("application/pdf",)
    extensions = (".pdf",)

    def parse(self, file_bytes: bytes, metadata: dict[str, Any]) -> ParsedDocument:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        try:
            toc_entries = doc.get_toc(simple=True) or []
            body_size = _body_font_size(doc)
            toc_by_page: dict[int, list[tuple[int, str]]] = {}
            toc_levels: dict[str, int] = {}
            for level, title, page_number in toc_entries:
                clean_title = _WS_RE.sub(" ", str(title)).strip()
                if not clean_title:
                    continue
                toc_by_page.setdefault(int(page_number), []).append((int(level), clean_title))
                toc_levels.setdefault(_normalize_title(clean_title), int(level))

            heading_stack: list[str] = []
            drafts: list[BlockDraft] = []
            needs_ocr_pages: list[int] = []

            for page_index in range(doc.page_count):
                page_number = page_index + 1
                page = doc.load_page(page_index)
                extracted = page.get_text("text") or ""
                if len(extracted.strip()) < _MIN_PAGE_CHARS:
                    needs_ocr_pages.append(page_number)

                emitted_toc_titles: set[str] = set()
                for level, title in toc_by_page.get(page_number, []):
                    emitted_toc_titles.add(_normalize_title(title))
                    heading_stack = heading_stack[: level - 1] + [title]
                    drafts.append(
                        BlockDraft(
                            block_type="heading",
                            text=title,
                            heading_level=level,
                            section_path=list(heading_stack),
                            page_number=page_number,
                        )
                    )

                data = page.get_text("dict")
                for block in data.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    lines: list[str] = []
                    for line in block.get("lines", []):
                        line_text = "".join(
                            span.get("text", "") for span in line.get("spans", [])
                        )
                        if line_text.strip():
                            lines.append(line_text.strip())
                    if not lines:
                        continue
                    text = _WS_RE.sub(" ", " ".join(lines)).strip()
                    if not text:
                        continue

                    normalized = _normalize_title(text)
                    if normalized in emitted_toc_titles:
                        emitted_toc_titles.discard(normalized)
                        continue

                    level = _font_heading_level(block, body_size, toc_levels)
                    if level is not None:
                        heading_stack = heading_stack[: level - 1] + [text]
                        drafts.append(
                            BlockDraft(
                                block_type="heading",
                                text=text,
                                heading_level=level,
                                section_path=list(heading_stack),
                                page_number=page_number,
                            )
                        )
                    else:
                        block_type = "list" if _BULLET_RE.match(text) else "paragraph"
                        cleaned = _BULLET_RE.sub("", text) if block_type == "list" else text
                        drafts.append(
                            BlockDraft(
                                block_type=block_type,
                                text=cleaned,
                                section_path=list(heading_stack),
                                page_number=page_number,
                            )
                        )

            doc_id = resolve_doc_id(metadata, file_bytes)
            source_uri = str(metadata.get("source_uri", ""))
            pdf_title = (doc.metadata or {}).get("title") or ""
            title = str(
                metadata.get("title") or (heading_stack[0] if heading_stack else "") or pdf_title
            )
            enriched_metadata = dict(metadata)
            enriched_metadata["page_count"] = doc.page_count
            if needs_ocr_pages:
                enriched_metadata["needs_ocr"] = True
                enriched_metadata["needs_ocr_pages"] = needs_ocr_pages
            return build_parsed_document(
                drafts,
                doc_id=doc_id,
                source_uri=source_uri,
                mime_type=str(metadata.get("mime_type") or "application/pdf"),
                title=title,
                metadata=enriched_metadata,
            )
        finally:
            doc.close()
