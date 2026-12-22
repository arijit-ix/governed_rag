"""Node 7: Deterministic Citation Validator (specs/03 §2).

Pure Python: parse `[C<n> | "anchor"]` markers, verify the chunk id, then require
`rapidfuzz.fuzz.partial_ratio(normalize(anchor), normalize(chunk.content)) / 100 >= threshold`
(default 0.90). Pass routes to the link formatter; failures trigger bounded repair, then the
configured `refuse` / `strip_unverified` fallback.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz

from src.adapters.observability.tracing import set_span_attributes, start_span
from src.query.context import QueryContext
from src.query.nodes.telemetry import state_attributes
from src.query.state import CitationError, QueryState, RetrievedChunk

_MARKER_RE = re.compile(r'\[C(\d+)\s*\|\s*"((?:[^"\\]|\\.)*)"\]')
_ANY_MARKER_RE = re.compile(r"\[C\d+[^\]]*\]")
_PUNCT_RE = re.compile(r"[.!?]+")
_LEADING_WS_RE = re.compile(r"\s*")
_SENTENCE_START_RE = re.compile(r"\s*$|\s+[A-Z0-9\"'(\[]")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedCitation:
    start: int
    end: int
    number: int
    anchor_phrase: str


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = (
        normalized.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    normalized = normalized.lower()
    return _WS_RE.sub(" ", normalized).strip()


def _unescape_anchor(anchor: str) -> str:
    return anchor.replace('\\"', '"').replace("\\\\", "\\")


def parse_citations(answer: str) -> list[ParsedCitation]:
    citations: list[ParsedCitation] = []
    for match in _MARKER_RE.finditer(answer):
        citations.append(
            ParsedCitation(
                start=match.start(),
                end=match.end(),
                number=int(match.group(1)),
                anchor_phrase=_unescape_anchor(match.group(2)),
            )
        )
    return citations


def _malformed_errors(answer: str, valid: list[ParsedCitation]) -> list[CitationError]:
    valid_spans = [(citation.start, citation.end) for citation in valid]
    errors: list[CitationError] = []
    for match in _ANY_MARKER_RE.finditer(answer):
        if any(start <= match.start() and match.end() <= end for start, end in valid_spans):
            continue
        raw = match.group(0)
        number_match = re.match(r"\[C(\d+)", raw)
        errors.append(
            CitationError(
                chunk_id=f"C{number_match.group(1)}" if number_match else "",
                anchor_phrase=raw,
                best_score=0.0,
                reason="malformed_marker",
            )
        )
    return errors


def validate_citations(
    answer: str,
    chunks: list[RetrievedChunk],
    similarity_threshold: float,
) -> tuple[list[CitationError], list[ParsedCitation]]:
    parsed = parse_citations(answer)
    chunk_by_number = {index + 1: chunk for index, chunk in enumerate(chunks)}
    errors: list[CitationError] = []

    for citation in parsed:
        chunk = chunk_by_number.get(citation.number)
        if chunk is None:
            errors.append(
                CitationError(
                    chunk_id=f"C{citation.number}",
                    anchor_phrase=citation.anchor_phrase,
                    best_score=0.0,
                    reason="unknown_chunk_id",
                )
            )
            continue
        score = (
            fuzz.partial_ratio(
                normalize_text(citation.anchor_phrase), normalize_text(chunk["content"])
            )
            / 100.0
        )
        if score < similarity_threshold:
            errors.append(
                CitationError(
                    chunk_id=chunk["chunk_id"],
                    anchor_phrase=citation.anchor_phrase,
                    best_score=float(score),
                    reason="low_similarity",
                )
            )

    errors.extend(_malformed_errors(answer, parsed))
    if chunks and not parsed and not errors:
        errors.append(
            CitationError(
                chunk_id="",
                anchor_phrase="",
                best_score=0.0,
                reason="malformed_marker",
            )
        )
    return errors, parsed


def format_verified_answer(answer: str, chunks: list[RetrievedChunk]) -> str:
    """Replace raw markers with clickable links and append a Sources section."""
    parsed = parse_citations(answer)
    if not parsed:
        return answer
    chunk_by_number = {index + 1: chunk for index, chunk in enumerate(chunks)}
    parts: list[str] = []
    last = 0
    cited_numbers: list[int] = []
    for citation in parsed:
        chunk = chunk_by_number.get(citation.number)
        if chunk is None:
            continue
        parts.append(answer[last : citation.start])
        parts.append(f"[C{citation.number}](#source-c{citation.number})")
        last = citation.end
        if citation.number not in cited_numbers:
            cited_numbers.append(citation.number)
    parts.append(answer[last:])
    formatted = "".join(parts).strip()
    if not cited_numbers:
        return formatted

    lines = ["", "", "### Sources"]
    for number in cited_numbers:
        chunk = chunk_by_number[number]
        section = " > ".join(chunk.get("section_path") or [])
        pages = ", ".join(str(page) for page in chunk.get("page_numbers") or [])
        detail_parts = [chunk.get("title") or chunk["doc_id"]]
        if section:
            detail_parts.append(section)
        if pages:
            detail_parts.append(f"pp. {pages}")
        if chunk.get("effective_from"):
            detail_parts.append(f"effective {chunk['effective_from']}")
        if chunk.get("effective_until"):
            detail_parts.append(f"until {chunk['effective_until']}")
        detail = " — ".join(detail_parts)
        lines.append(f'- <a id="source-c{number}"></a>**C{number}** — {detail} — `{chunk["doc_id"]}`')
    return formatted + "\n".join(lines)


def extract_citation_payloads(
    answer: str, chunks: list[RetrievedChunk]
) -> list[dict[str, Any]]:
    chunk_by_number = {index + 1: chunk for index, chunk in enumerate(chunks)}
    payloads: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for citation in parse_citations(answer):
        chunk = chunk_by_number.get(citation.number)
        if chunk is None:
            continue
        key = (chunk["chunk_id"], citation.anchor_phrase)
        if key in seen:
            continue
        seen.add(key)
        payloads.append(
            {
                "number": citation.number,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "tenant_id": chunk.get("tenant_id", "default"),
                "effective_from": chunk.get("effective_from", ""),
                "effective_until": chunk.get("effective_until", ""),
                "title": chunk["title"],
                "section_path": list(chunk.get("section_path") or []),
                "page_numbers": list(chunk.get("page_numbers") or []),
                "anchor_phrase": citation.anchor_phrase,
            }
        )
    return payloads


def split_sentences(answer: str) -> list[str]:
    """Split into sentences while keeping each citation marker attached to its claim.

    Markers may appear before or after the terminal punctuation, e.g.
    `Claim [C1 | "anchor"].` or `Claim. [C1 | "anchor"] Next claim.`. Punctuation inside an
    anchor phrase (quoted abbreviations such as `U.S.`) never starts a new sentence.
    """
    citations = parse_citations(answer)
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _PUNCT_RE.finditer(answer):
        if any(c.start <= match.start() < c.end for c in citations):
            continue
        pos = match.end()
        # Absorb any citation markers that follow the terminal punctuation.
        while True:
            next_pos = _LEADING_WS_RE.match(answer, pos).end()
            marker = next((c for c in citations if c.start == next_pos), None)
            if marker is None:
                break
            pos = marker.end
        if _SENTENCE_START_RE.match(answer, pos):
            spans.append((start, pos))
            start = pos
    if start < len(answer):
        spans.append((start, len(answer)))
    return [answer[s:e].strip() for s, e in spans if answer[s:e].strip()]


def strip_unverified_sentences(
    answer: str,
    chunks: list[RetrievedChunk],
    similarity_threshold: float,
) -> str | None:
    if not chunks:
        return answer
    kept: list[str] = []
    for sentence in split_sentences(answer):
        if not sentence:
            continue
        parsed = parse_citations(sentence)
        if not parsed:
            continue
        errors, _ = validate_citations(sentence, chunks, similarity_threshold)
        if not errors:
            kept.append(sentence)
    if not kept:
        return None
    return " ".join(kept)


def _is_exact_refusal(answer: str) -> bool:
    normalized = _WS_RE.sub(" ", answer.strip().lower()).rstrip(".")
    return normalized == "no supported answer"


async def validate_draft(state: QueryState, ctx: QueryContext) -> dict[str, Any]:
    answer = state.get("draft_answer") or ""
    chunks = list(state.get("retrieved_chunks") or [])
    threshold = ctx.config.citations.similarity_threshold
    retries = int(state.get("citation_retries") or 0)

    with start_span(
        "query.validate",
        **state_attributes(state, ctx),
        citation_retries=retries,
        attempt=retries + 1,
        chunks=len(chunks),
    ) as span:

        def _done(
            update: dict[str, Any],
            *,
            errors: list[CitationError] | None = None,
            valid: bool = False,
        ) -> dict[str, Any]:
            set_span_attributes(
                span,
                {
                    "citations_valid": bool(update.get("citations_valid", valid)),
                    "citation_retries": int(state.get("citation_retries") or 0),
                    "citation_errors_count": len(errors or []),
                    "refusal_reason": update.get("refusal_reason"),
                },
            )
            return update

        if _is_exact_refusal(answer):
            return _done(
                {
                    "final_answer": "No supported answer.",
                    "citations_valid": False,
                    "citation_errors": [],
                    "refusal_reason": "insufficient_evidence",
                },
                errors=[],
            )

        errors, _ = validate_citations(answer, chunks, threshold)
        if not errors:
            return _done(
                {
                    "final_answer": format_verified_answer(answer, chunks),
                    "citations_valid": True,
                    "citation_errors": [],
                    "refusal_reason": None,
                },
                errors=[],
                valid=True,
            )

        if retries < ctx.config.citations.max_repair_retries:
            return _done(
                {
                    "citation_errors": errors,
                    "citation_retries": retries + 1,
                    "final_answer": "",
                    "citations_valid": False,
                    "refusal_reason": None,
                },
                errors=errors,
            )

        if ctx.config.citations.fallback_mode == "strip_unverified":
            kept = strip_unverified_sentences(answer, chunks, threshold)
            if kept:
                formatted = format_verified_answer(kept, chunks)
                formatted += "\n\n_Note: sentences with unverified citations were removed._"
                return _done(
                    {
                        "draft_answer": kept,
                        "final_answer": formatted,
                        "citations_valid": True,
                        "citation_errors": errors,
                        "refusal_reason": None,
                    },
                    errors=errors,
                    valid=True,
                )

        return _done(
            {
                "final_answer": "No supported answer.",
                "citations_valid": False,
                "citation_errors": errors,
                "refusal_reason": "citation_validation_failed",
            },
            errors=errors,
        )
