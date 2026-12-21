from __future__ import annotations

from src.ingestion.gates import GateThresholds, evaluate_gates, normalize_for_duplicate_detection
from tests.fakes import make_chunk


def _chunk(chunk_id: str, content: str, *, tokens: int | None = None):
    chunk = make_chunk(chunk_id, 0, content)
    return chunk.model_copy(update={"token_count": tokens if tokens is not None else len(content.split())})


def test_gates_pass_for_healthy_corpus() -> None:
    chunks = [
        _chunk("c1", "critical audit matters must be communicated to the audit committee", tokens=200),
        _chunk("c2", "the auditor should plan the engagement and assess risks of material misstatement", tokens=210),
        _chunk("c3", "documentation must support the conclusions reached by the engagement team", tokens=190),
    ]
    report = evaluate_gates(chunks, GateThresholds(), min_tokens=100, max_tokens=1000)
    assert report.passed is True
    assert report.failures == ()
    assert report.empty_ratio == 0.0
    assert report.duplicate_ratio == 0.0
    assert report.overlong_ratio == 0.0
    assert report.chunk_count == 3
    assert report.to_dict()["failures"] == []


def test_gates_fail_on_empty_short_chunks() -> None:
    chunks = [
        _chunk("c1", "short chunk", tokens=50),
        _chunk("c2", "another short chunk", tokens=80),
        _chunk("c3", "a" * 10 + " content", tokens=200),
    ]
    report = evaluate_gates(chunks, GateThresholds(), min_tokens=100, max_tokens=1000)
    assert report.passed is False
    assert "empty_ratio" in report.failures
    assert report.empty_ratio == 2 / 3


def test_gates_fail_on_whitespace_only_chunks() -> None:
    chunks = [_chunk("c1", "    ", tokens=150), _chunk("c2", "real content", tokens=150)]
    report = evaluate_gates(chunks, GateThresholds(), min_tokens=100, max_tokens=1000)
    assert report.passed is False
    assert "empty_ratio" in report.failures


def test_gates_fail_on_exact_and_near_duplicates() -> None:
    base = (
        "critical audit matters must be communicated to the audit committee in the auditor report "
        "and each matter must be described with sufficient detail for users to understand the "
        "principal considerations that led the auditor to determine the matter was critical"
    )
    near = base.replace("must be communicated", "should be communicated")
    chunks = [
        _chunk("c1", base, tokens=150),
        _chunk("c2", base, tokens=150),  # exact duplicate
        _chunk("c3", near, tokens=150),  # near duplicate
        _chunk("c4", "documentation requirements for quality management and supervision", tokens=150),
        _chunk("c5", "independence rules prohibit certain non audit services for issuers", tokens=150),
    ]
    report = evaluate_gates(chunks, GateThresholds(), min_tokens=100, max_tokens=1000)
    assert report.passed is False
    assert "duplicate_ratio" in report.failures
    assert report.duplicate_ratio == 2 / 5


def test_gates_use_pre_cap_overlong_ratio() -> None:
    chunks = [_chunk("c1", "healthy content", tokens=200), _chunk("c2", "more content", tokens=200)]
    # Chunks are now within max_tokens after capping, but the raw chunker output had 50% overlong.
    report = evaluate_gates(
        chunks, GateThresholds(), min_tokens=100, max_tokens=1000, pre_cap_overlong_ratio=0.5
    )
    assert report.passed is False
    assert "overlong_ratio" in report.failures
    assert report.overlong_ratio == 0.5


def test_gates_detect_overlong_without_pre_cap_ratio() -> None:
    chunks = [_chunk("c1", "big", tokens=1500), _chunk("c2", "healthy", tokens=200)]
    report = evaluate_gates(chunks, GateThresholds(), min_tokens=100, max_tokens=1000)
    assert "overlong_ratio" in report.failures


def test_gates_fail_on_no_chunks() -> None:
    report = evaluate_gates([], GateThresholds())
    assert report.passed is False
    assert report.failures == ("no_chunks",)


def test_normalize_for_duplicate_detection() -> None:
    assert normalize_for_duplicate_detection("  Hello\n\tWORLD  ") == "hello world"
