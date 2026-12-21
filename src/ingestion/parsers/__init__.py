"""Parser registry, keyed by MIME type / file extension (specs/02 §2)."""

from __future__ import annotations

from src.ingestion.parsers.base import DocumentParser

PARSER_REGISTRY: dict[str, DocumentParser] = {}


def register_parser(parser: DocumentParser) -> DocumentParser:
    for key in (*parser.mime_types, *parser.extensions):
        PARSER_REGISTRY[key.lower()] = parser
    return parser


def get_parser(mime_type: str | None = None, extension: str | None = None) -> DocumentParser:
    for key in (mime_type, extension):
        if key:
            parser = PARSER_REGISTRY.get(key.lower())
            if parser is not None:
                return parser
    raise KeyError(f"No parser registered for mime_type={mime_type!r} extension={extension!r}")


def _register_builtin_parsers() -> None:
    # Imported lazily to keep optional parser dependencies out of registry import time.
    from src.ingestion.parsers.docx import DocxParser
    from src.ingestion.parsers.html import HtmlParser
    from src.ingestion.parsers.markdown import MarkdownParser
    from src.ingestion.parsers.pdf import PdfParser

    for parser in (PdfParser(), DocxParser(), HtmlParser(), MarkdownParser()):
        register_parser(parser)


_register_builtin_parsers()

__all__ = ["DocumentParser", "PARSER_REGISTRY", "get_parser", "register_parser"]
