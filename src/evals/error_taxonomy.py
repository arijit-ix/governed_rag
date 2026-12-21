"""Automated failure-mode taxonomy for `eval_results.failure_bucket` (specs/05 §3)."""

from __future__ import annotations

from enum import Enum


class FailureBucket(str, Enum):
    ROUTER_FALSE_REJECT = "router_false_reject"
    ROUTER_FALSE_ACCEPT = "router_false_accept"
    RETRIEVAL_MISS = "retrieval_miss"
    RERANKER_DROP = "reranker_drop"
    CHUNK_BOUNDARY_SPLIT = "chunk_boundary_split"
    CITATION_STRICT_FALSE_NEGATIVE = "citation_strict_false_negative"
    HALLUCINATED_SYNTHESIS = "hallucinated_synthesis"


def classify_failure(
    *,
    expected_route: str,
    predicted_route: str,
    expected_refusal: bool,
    refused: bool,
    refusal_reason: str | None,
    expected_anchor_count: int = 0,
    pre_rerank_hits: int = 0,
    post_rerank_hits: int = 0,
    answer_correct: bool = True,
    has_citation_error: bool = False,
    neighbor_has_expected_terms: bool = False,
) -> list[FailureBucket]:
    """Return the ordered root-cause buckets for a failed golden query.

    Buckets are ordered from earliest pipeline stage to latest so the first element is the
    primary `failure_bucket` stored on `eval_results`.
    """
    buckets: list[FailureBucket] = []

    def add(bucket: FailureBucket) -> None:
        if bucket not in buckets:
            buckets.append(bucket)

    if predicted_route != expected_route:
        if expected_route == "in_domain":
            add(FailureBucket.ROUTER_FALSE_REJECT)
        else:
            add(FailureBucket.ROUTER_FALSE_ACCEPT)

    if expected_refusal:
        # An unanswerable in-domain query that still produced an answer is an unsupported
        # synthesis; an out-of-domain/injection query that was answered was already tagged as
        # a router false accept above.
        if not refused and expected_route == "in_domain":
            add(FailureBucket.HALLUCINATED_SYNTHESIS)
        if refused and refusal_reason is not None and refusal_reason == "citation_validation_failed":
            add(FailureBucket.CITATION_STRICT_FALSE_NEGATIVE)
        if refused and refusal_reason == "insufficient_evidence" and expected_route == "in_domain":
            # A clean "No supported answer." is the expected refusal for unanswerable cases.
            buckets = [b for b in buckets if b is not FailureBucket.HALLUCINATED_SYNTHESIS]
        return buckets

    if expected_anchor_count > 0:
        if pre_rerank_hits < expected_anchor_count:
            add(FailureBucket.RETRIEVAL_MISS)
        elif post_rerank_hits < expected_anchor_count:
            add(FailureBucket.RERANKER_DROP)

        if refused or not answer_correct:
            if neighbor_has_expected_terms:
                add(FailureBucket.CHUNK_BOUNDARY_SPLIT)
            elif has_citation_error:
                add(FailureBucket.CITATION_STRICT_FALSE_NEGATIVE)
            elif not buckets:
                add(FailureBucket.HALLUCINATED_SYNTHESIS)
    elif not answer_correct:
        add(FailureBucket.HALLUCINATED_SYNTHESIS)

    return buckets


__all__ = ["FailureBucket", "classify_failure"]
