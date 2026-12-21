from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document

from src.ingestion.parsers import get_parser
from src.ingestion.parsers.docx import DocxParser
from src.ingestion.parsers.html import HtmlParser
from src.ingestion.parsers.markdown import MarkdownParser
from src.ingestion.parsers.pdf import PdfParser


def _assert_offsets(doc) -> None:
    for block in doc.blocks:
        assert doc.full_text[block.char_start : block.char_end] == block.text
    assert doc.blocks
    assert doc.full_text


def test_markdown_parser_preserves_structure_and_ignores_hash_in_code() -> None:
    markdown = (
        "# Audit Guide\n\n"
        "Intro paragraph about audit planning.\n\n"
        "## Risk Assessment\n\n"
        "Risk paragraph.\n\n"
        "- First bullet\n"
        "- Second bullet\n\n"
        "```python\n"
        "# this is a code comment, not a heading\n"
        "print('hello')\n"
        "```\n"
    ).encode("utf-8")

    doc = MarkdownParser().parse(markdown, {"source_uri": "guide.md", "title": "Guide"})
    _assert_offsets(doc)
    assert doc.title == "Guide"
    headings = [block for block in doc.blocks if block.block_type == "heading"]
    assert [block.text for block in headings] == ["Audit Guide", "Risk Assessment"]
    assert headings[1].heading_level == 2
    assert headings[1].section_path == ["Audit Guide", "Risk Assessment"]
    code = [block for block in doc.blocks if block.block_type == "code"]
    assert len(code) == 1
    assert "# this is a code comment" in code[0].text
    assert code[0].section_path == ["Audit Guide", "Risk Assessment"]
    lists = [block for block in doc.blocks if block.block_type == "list"]
    assert [block.text for block in lists] == ["First bullet", "Second bullet"]


def test_html_parser_strips_boilerplate_and_keeps_heading_hierarchy() -> None:
    html = (
        "<html><head><title>SEC Bulletin</title></head>"
        "<body><nav>Home About Contact</nav>"
        "<article><h1>Staff Accounting Bulletin</h1>"
        "<p>This paragraph explains revenue recognition guidance in detail.</p>"
        "<h2>Scope</h2><ul><li>Scope item one</li><li>Scope item two</li></ul>"
        "<pre>def example(): pass</pre></article>"
        "<footer>Copyright footer text</footer></body></html>"
    ).encode("utf-8")

    doc = HtmlParser().parse(html, {"source_uri": "https://example.test/sab"})
    _assert_offsets(doc)
    assert all("Home About Contact" not in block.text for block in doc.blocks)
    assert all("Copyright footer" not in block.text for block in doc.blocks)
    assert doc.title == "Staff Accounting Bulletin"
    headings = [block.text for block in doc.blocks if block.block_type == "heading"]
    assert headings == ["Staff Accounting Bulletin", "Scope"]
    paragraph = next(block for block in doc.blocks if "revenue recognition" in block.text)
    assert paragraph.section_path == ["Staff Accounting Bulletin"]
    scoped_blocks = [
        block
        for block in doc.blocks
        if block.block_type != "heading" and block.text != paragraph.text
    ]
    assert scoped_blocks
    assert all("Scope" in block.section_path for block in scoped_blocks)
    assert any(block.block_type == "list" and block.text == "Scope item one" for block in doc.blocks)
    assert any("def example" in block.text for block in doc.blocks)


def test_docx_parser_uses_native_styles_and_tables() -> None:
    document = Document()
    document.add_heading("PCAOB Standard", level=1)
    document.add_paragraph("Auditors must communicate critical audit matters.")
    document.add_heading("Requirements", level=2)
    document.add_paragraph("Determine critical audit matters.", style="List Bullet")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    buffer = io.BytesIO()
    document.save(buffer)

    doc = DocxParser().parse(buffer.getvalue(), {"source_uri": "std.docx"})
    _assert_offsets(doc)
    assert doc.title == "PCAOB Standard"
    headings = [block for block in doc.blocks if block.block_type == "heading"]
    assert [block.text for block in headings] == ["PCAOB Standard", "Requirements"]
    assert headings[1].section_path == ["PCAOB Standard", "Requirements"]
    requirement = next(block for block in doc.blocks if "Determine critical" in block.text)
    assert requirement.block_type == "list"
    assert requirement.section_path == ["PCAOB Standard", "Requirements"]
    assert any(block.text == "Metric | Value" for block in doc.blocks)


def test_pdf_parser_tracks_pages_headings_and_offsets() -> None:
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 60), "Audit Standards Update", fontsize=24)
    body_lines = [
        "Auditors are required to plan the engagement carefully and assess risks.",
        "This paragraph explains the responsibilities of the engagement team.",
        "Critical audit matters must be communicated to the audit committee.",
        "The communication must describe the principal considerations leading to the decision.",
        "Each matter must be included in the auditor's report unless a specific exception applies.",
        "Documentation must be sufficient to support the auditor's conclusions.",
    ]
    y = 110
    for line in body_lines:
        page1.insert_text((72, y), line, fontsize=11)
        y += 18
    pdf.set_toc([[1, "Audit Standards Update", 1], [2, "Communication", 1]])
    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Second page content about quality management and supervision.", fontsize=11)
    data = pdf.tobytes()
    pdf.close()

    doc = PdfParser().parse(data, {"source_uri": "std.pdf"})
    _assert_offsets(doc)
    assert doc.metadata["page_count"] == 2
    headings = [block.text for block in doc.blocks if block.block_type == "heading"]
    assert "Audit Standards Update" in headings
    assert "Communication" in headings
    paragraphs = [block for block in doc.blocks if block.block_type == "paragraph"]
    assert paragraphs[0].page_number == 1
    assert any(block.page_number == 2 for block in paragraphs)
    assert "Critical audit matters" in doc.full_text


def test_pdf_parser_flags_scanned_pages_for_ocr() -> None:
    pdf = pymupdf.open()
    pdf.new_page()  # blank page -> < 50 chars
    data = pdf.tobytes()
    pdf.close()

    doc = PdfParser().parse(data, {"source_uri": "scan.pdf"})
    assert doc.metadata["needs_ocr"] is True
    assert doc.metadata["needs_ocr_pages"] == [1]


def test_parser_registry_resolves_by_mime_and_extension() -> None:
    assert isinstance(get_parser(mime_type="application/pdf"), PdfParser)
    assert isinstance(get_parser(extension=".pdf"), PdfParser)
    assert isinstance(get_parser(extension=".docx"), DocxParser)
    assert isinstance(get_parser(mime_type="text/html"), HtmlParser)
    assert isinstance(get_parser(extension=".md"), MarkdownParser)
    with pytest.raises(KeyError):
        get_parser(mime_type="application/zip", extension=".zip")
