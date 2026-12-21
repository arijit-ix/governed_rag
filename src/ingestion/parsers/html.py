"""HTML parser using `trafilatura` + `BeautifulSoup4` (specs/02 §2).

`trafilatura` strips navbars, footers and boilerplate; BeautifulSoup walks the cleaned DOM
(`h1`-`h6`, `p`, `ul`/`li`, `pre`) to preserve heading hierarchy and DOM anchors.
"""

from __future__ import annotations

import re
from typing import Any

import trafilatura
from bs4 import BeautifulSoup, Tag

from src.ingestion.ir import ParsedDocument
from src.ingestion.parsers.common import BlockDraft, build_parsed_document, resolve_doc_id

_HEADING_TAGS = {f"h{level}": level for level in range(1, 7)}
_BLOCK_SELECTOR = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"]
_BOILERPLATE_TAGS = ["nav", "header", "footer", "aside", "script", "style", "noscript", "form"]
_WS_RE = re.compile(r"\s+")


def _clean_text(element: Tag) -> str:
    return _WS_RE.sub(" ", element.get_text(" ", strip=True)).strip()


def _has_block_ancestor(element: Tag) -> bool:
    parent = element.parent
    while isinstance(parent, Tag):
        if parent.name in _HEADING_TAGS or parent.name in {"p", "li", "pre", "blockquote"}:
            return True
        parent = parent.parent
    return False


def _extract_cleaned_html(raw_html: str) -> str | None:
    try:
        return trafilatura.extract(
            raw_html,
            output_format="html",
            include_formatting=True,
            include_links=False,
            include_tables=False,
            include_comments=False,
        )
    except Exception:
        return None


class HtmlParser:
    mime_types = ("text/html", "application/xhtml+xml")
    extensions = (".html", ".htm", ".xhtml")

    def parse(self, file_bytes: bytes, metadata: dict[str, Any]) -> ParsedDocument:
        raw_html = file_bytes.decode("utf-8-sig", errors="replace")
        cleaned = _extract_cleaned_html(raw_html)
        soup = BeautifulSoup(cleaned or raw_html, "html.parser")
        if cleaned and not soup.find(_BLOCK_SELECTOR):
            soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup.find_all(_BOILERPLATE_TAGS):
            tag.decompose()

        heading_stack: list[str] = []
        drafts: list[BlockDraft] = []
        for element in soup.find_all(_BLOCK_SELECTOR):
            if _has_block_ancestor(element):
                continue
            if element.name in _HEADING_TAGS:
                text = _clean_text(element)
                if not text:
                    continue
                level = _HEADING_TAGS[element.name]
                heading_stack = heading_stack[: level - 1] + [text]
                drafts.append(
                    BlockDraft(
                        block_type="heading",
                        text=text,
                        heading_level=level,
                        section_path=list(heading_stack),
                    )
                )
            elif element.name == "pre":
                text = element.get_text("").strip("\n")
                if text.strip():
                    drafts.append(
                        BlockDraft(
                            block_type="code",
                            text=text,
                            section_path=list(heading_stack),
                        )
                    )
            elif element.name == "li":
                # If a list item wraps block children, those children are handled separately.
                if element.find(_BLOCK_SELECTOR):
                    continue
                text = _clean_text(element)
                if text:
                    drafts.append(
                        BlockDraft(
                            block_type="list",
                            text=text,
                            section_path=list(heading_stack),
                        )
                    )
            else:
                text = _clean_text(element)
                if text:
                    drafts.append(
                        BlockDraft(
                            block_type="paragraph",
                            text=text,
                            section_path=list(heading_stack),
                        )
                    )

        doc_id = resolve_doc_id(metadata, file_bytes)
        source_uri = str(metadata.get("source_uri", ""))
        page_title = soup.find("title")
        title = str(
            metadata.get("title")
            or (heading_stack[0] if heading_stack else "")
            or (page_title.get_text(strip=True) if page_title else "")
        )
        return build_parsed_document(
            drafts,
            doc_id=doc_id,
            source_uri=source_uri,
            mime_type=str(metadata.get("mime_type") or "text/html"),
            title=title,
            metadata=metadata,
        )
