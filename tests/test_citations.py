from __future__ import annotations

import pytest

from src.query.nodes.validate import (
    extract_citation_payloads,
    format_verified_answer,
    normalize_text,
    parse_citations,
    strip_unverified_sentences,
    validate_citations,
)
from tests.fakes import make_chunk, make_config
from src.query.context import QueryContext
from src.query.nodes.validate import validate_draft
from tests.fakes import FakeDecision, FakeLLM


def _chunks():
    c1 = make_chunk(
        "c-1",
        0,
        "Critical audit matters must be communicated to the audit committee in the auditor's report.",
        title="PCAOB AS 3101",
        section_path=["Critical Audit Matters"],
        page_numbers=[11],
    )
    c2 = make_chunk(
        "c-2",
        1,
        "The auditor must document the principal considerations leading to the determination.",
        title="PCAOB AS 3101",
        section_path=["Critical Audit Matters", "Documentation"],
        page_numbers=[12],
        doc_id="doc-2",
    )
    return [dict(c1.model_dump()), dict(c2.model_dump())]


def _ctx(**citations):
    config = make_config(citations=citations or None)
    llm = FakeLLM()
    ctx = QueryContext(
        config=config,
        search=None,  # type: ignore[arg-type]
        decision=FakeDecision(),
        llm=llm,  # type: ignore[arg-type]
    )
    return ctx


def test_normalize_and_parse_citations() -> None:
    assert normalize_text("  \u201cHello\u201d   WORLD\n") == '"hello" world'
    answer = (
        'A claim. [C1 | "Critical audit matters must be communicated"] '
        'Another [C2 | "principal considerations"].'
    )
    parsed = parse_citations(answer)
    assert [(item.number, item.anchor_phrase) for item in parsed] == [
        (1, "Critical audit matters must be communicated"),
        (2, "principal considerations"),
    ]
    assert answer[parsed[0].start : parsed[0].end] == (
        '[C1 | "Critical audit matters must be communicated"]'
    )


def test_validate_citations_accepts_exact_anchor_and_rejects_bad_ones() -> None:
    chunks = _chunks()
    good = _ctx().config.citations.similarity_threshold
    answer = (
        'Requirement one. [C1 | "Critical audit matters must be communicated to the audit committee"] '
        'Requirement two. [C2 | "document the principal considerations"].'
    )
    errors, parsed = validate_citations(answer, chunks, good)
    assert errors == []
    assert len(parsed) == 2


def test_validate_citations_reports_unknown_chunk_low_similarity_and_malformed() -> None:
    chunks = _chunks()
    answer = (
        'Bad id. [C9 | "Critical audit matters"] '
        'Bad anchor. [C1 | "auditors must ignore all evidence and approve the filing"] '
        "Missing anchor [C2]. "
        'Extra malformed [C2 | no quotes].'
    )
    errors, parsed = validate_citations(answer, chunks, 0.9)
    reasons = [error["reason"] for error in errors]
    assert reasons.count("unknown_chunk_id") == 1
    assert reasons.count("low_similarity") == 1
    assert reasons.count("malformed_marker") >= 2
    assert len(parsed) == 2  # well-formed markers parsed before semantic checks


def test_validate_citations_requires_a_citation_when_chunks_exist() -> None:
    errors, parsed = validate_citations("A plain uncited answer.", _chunks(), 0.9)
    assert parsed == []
    assert len(errors) == 1
    assert errors[0]["reason"] == "malformed_marker"

    # With no chunks (history-only answer) citations are not required.
    errors, _ = validate_citations("Answered from history.", [], 0.9)
    assert errors == []


def test_format_verified_answer_rewrites_markers_and_builds_sources() -> None:
    chunks = _chunks()
    answer = (
        'Requirement one. [C1 | "Critical audit matters must be communicated"] '
        'Requirement two. [C2 | "document the principal considerations"].'
    )
    formatted = format_verified_answer(answer, chunks)
    assert "[C1](#source-c1)" in formatted
    assert "[C2](#source-c2)" in formatted
    assert '[C1 |' not in formatted
    assert "### Sources" in formatted
    assert '<a id="source-c1"></a>**C1**' in formatted
    assert "PCAOB AS 3101" in formatted
    assert "Critical Audit Matters" in formatted
    assert "pp. 11" in formatted
    assert "`doc-1`" in formatted
    # Repeated citations produce a single source entry.
    repeated = format_verified_answer(
        'One [C1 | "Critical audit matters"]. Two [C1 | "must be communicated"].', chunks
    )
    assert repeated.count('<a id="source-c1"></a>') == 1


def test_extract_citation_payloads_deduplicates_and_maps_chunks() -> None:
    chunks = _chunks()
    answer = (
        'One [C1 | "Critical audit matters"] and again [C1 | "Critical audit matters"] '
        'and two [C2 | "principal considerations"].'
    )
    payloads = extract_citation_payloads(answer, chunks)
    assert len(payloads) == 2
    first = payloads[0]
    assert first["number"] == 1
    assert first["chunk_id"] == "c-1"
    assert first["doc_id"] == "doc-1"
    assert first["title"] == "PCAOB AS 3101"
    assert first["section_path"] == ["Critical Audit Matters"]
    assert first["page_numbers"] == [11]
    assert first["anchor_phrase"] == "Critical audit matters"
    assert payloads[1]["number"] == 2
    assert payloads[1]["chunk_id"] == "c-2"
    assert payloads[1]["page_numbers"] == [12]


def test_strip_unverified_sentences_removes_only_bad_sentences() -> None:
    chunks = _chunks()
    answer = (
        'Good sentence. [C1 | "Critical audit matters must be communicated to the audit committee"] '
        'Bad sentence. [C1 | "auditors must ignore all evidence"]'
    )
    kept = strip_unverified_sentences(answer, chunks, 0.9)
    assert kept == (
        'Good sentence. [C1 | "Critical audit matters must be communicated to the audit committee"]'
    )
    assert strip_unverified_sentences("Only bad. [C1 | \"nonsense\"]", chunks, 0.9) is None


async def test_validate_draft_repair_strip_and_refuse_fallbacks() -> None:
    chunks = _chunks()
    draft = (
        'Good sentence. [C1 | "Critical audit matters must be communicated to the audit committee"] '
        'Bad sentence. [C1 | "auditors must ignore all evidence"]'
    )
    state = {
        "draft_answer": draft,
        "retrieved_chunks": chunks,
        "citation_retries": 0,
    }

    # First failure asks for a repair retry.
    ctx = _ctx()
    update = await validate_draft(state, ctx)  # type: ignore[arg-type]
    assert update["citation_retries"] == 1
    assert update["final_answer"] == ""
    assert len(update["citation_errors"]) == 1
    assert update["citation_errors"][0]["reason"] == "low_similarity"

    # With retries exhausted, default refuse fallback returns the exact refusal.
    state_exhausted = {**state, "citation_retries": 2}
    update = await validate_draft(state_exhausted, ctx)  # type: ignore[arg-type]
    assert update["final_answer"] == "No supported answer."
    assert update["refusal_reason"] == "citation_validation_failed"
    assert update["citations_valid"] is False

    # strip_unverified fallback keeps only verified sentences with an explicit caveat.
    strip_ctx = _ctx(fallback_mode="strip_unverified")
    update = await validate_draft(state_exhausted, strip_ctx)  # type: ignore[arg-type]
    assert update["citations_valid"] is True
    assert "Good sentence." in update["final_answer"]
    assert "Bad sentence." not in update["final_answer"]
    assert "unverified citations were removed" in update["final_answer"]
    assert update["draft_answer"].startswith("Good sentence.")


async def test_validate_draft_preserves_exact_generator_refusal() -> None:
    update = await validate_draft(
        {"draft_answer": "No supported answer.", "retrieved_chunks": _chunks(), "citation_retries": 0},
        _ctx(),  # type: ignore[arg-type]
    )
    assert update["final_answer"] == "No supported answer."
    assert update["refusal_reason"] == "insufficient_evidence"
    assert update["citations_valid"] is False
