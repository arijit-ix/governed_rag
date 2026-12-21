"""Shared test doubles for offline, credential-free Phase 1 tests."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Any, Callable

from src.adapters.decision.base import (
    DecisionResult,
    QuestionResult,
)
from src.adapters.llm.litellm_client import RerankResult
from src.config import DomainConfig, load_domain_config
from src.ingestion.ir import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def make_config(
    *,
    dims: int = 8,
    chunking: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
    citations: dict[str, Any] | None = None,
    routing: dict[str, Any] | None = None,
    quality_gates: dict[str, Any] | None = None,
) -> DomainConfig:
    os.environ.setdefault("GCP_PROJECT_ID", "test-project")
    config = load_domain_config("configs/regulatory_accounting.yaml")
    config.backends.search = "in_memory"
    config.models.embedding_dimensions = dims
    if chunking:
        for key, value in chunking.items():
            setattr(config.ingestion.chunking, key, value)
    if quality_gates:
        for key, value in quality_gates.items():
            setattr(config.ingestion.quality_gates, key, value)
    if retrieval:
        for key, value in retrieval.items():
            setattr(config.retrieval, key, value)
    if citations:
        for key, value in citations.items():
            setattr(config.citations, key, value)
    if routing:
        for key, value in routing.items():
            setattr(config.routing, key, value)
    return config


def hashed_embedding(text: str, dims: int = 8) -> list[float]:
    vector = [0.0] * dims
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        vector[0] = 1.0
        return vector
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest[:2], "big") % dims
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class FakeLLM:
    """Scriptable LiteLLM stand-in for tests."""

    def __init__(
        self,
        *,
        dims: int = 8,
        chat_responses: list[str] | None = None,
        chat_fn: Callable[[list[dict[str, str]], str | None], str] | None = None,
        rerank_fn: Callable[[str, list[str]], list[RerankResult]] | None = None,
        rerank_scores: list[list[float]] | None = None,
        embed_fail: bool = False,
    ) -> None:
        self.dims = dims
        self._chat_responses = list(chat_responses or [])
        self._chat_fn = chat_fn
        self._rerank_fn = rerank_fn
        self._rerank_scores = list(rerank_scores or [])
        self._embed_fail = embed_fail
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[dict[str, Any]] = []
        self.rerank_calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        self.chat_calls.append({"messages": messages, "model": model, "temperature": temperature})
        if self._chat_fn is not None:
            return self._chat_fn(messages, model)
        if self._chat_responses:
            if len(self._chat_responses) > 1:
                return self._chat_responses.pop(0)
            return self._chat_responses[0]
        return "No supported answer."

    async def embed(
        self,
        texts: list[str],
        *,
        input_type: str = "passage",
        model: str | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        self.embed_calls.append(
            {"texts": list(texts), "input_type": input_type, "model": model}
        )
        if self._embed_fail:
            raise RuntimeError("embedding provider exploded")
        return [hashed_embedding(text, self.dims) for text in texts]

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        model: str | None = None,
        top_n: int | None = None,
        **kwargs: Any,
    ) -> list[RerankResult]:
        self.rerank_calls.append(
            {"query": query, "documents": list(documents), "model": model, "top_n": top_n}
        )
        if self._rerank_fn is not None:
            ranked = self._rerank_fn(query, documents)
        elif self._rerank_scores:
            scores = self._rerank_scores.pop(0) if len(self._rerank_scores) > 1 else self._rerank_scores[0]
            ranked = [
                RerankResult(index=index, relevance_score=float(score))
                for index, score in enumerate(scores[: len(documents)])
            ]
        else:
            query_terms = set(_TOKEN_RE.findall(query.lower()))
            ranked = []
            for index, document in enumerate(documents):
                terms = set(_TOKEN_RE.findall(document.lower()))
                overlap = len(query_terms & terms) / max(1, len(query_terms))
                ranked.append(RerankResult(index=index, relevance_score=min(0.99, overlap)))
        ranked = sorted(ranked, key=lambda item: item.relevance_score, reverse=True)
        if top_n is not None:
            ranked = ranked[:top_n]
        return ranked


class FakeDecision:
    """Scriptable DecisionClient stand-in (System 1)."""

    def __init__(
        self,
        *,
        injection_prob: float = 0.0,
        injection_fn: Callable[[Any], float] | None = None,
        route: str = "in_domain",
        route_confidence: float = 0.95,
        needs_retrieval: bool = True,
        sufficiency: str = "sufficient",
        sufficiency_fn: Callable[[Any], str] | None = None,
        route_fn: Callable[[Any], tuple[str, float]] | None = None,
        injection_scan_fn: Callable[[Any], float] | None = None,
    ) -> None:
        self.injection_prob = injection_prob
        self.injection_fn = injection_fn
        self.injection_scan_fn = injection_scan_fn
        self.route = route
        self.route_confidence = route_confidence
        self.route_fn = route_fn
        self.needs_retrieval = needs_retrieval
        self.sufficiency = sufficiency
        self.sufficiency_fn = sufficiency_fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate(
        self,
        state: Any,
        questions: dict[str, Any],
    ) -> DecisionResult:
        self.calls.append({"state": state, "questions": dict(questions)})
        results: dict[str, QuestionResult] = {}
        for key in questions:
            if key == "is_injection":
                prob = (
                    float(self.injection_fn(state))
                    if self.injection_fn is not None
                    else self.injection_prob
                )
                results[key] = QuestionResult(label="yes" if prob >= 0.5 else "no", probability=prob)
            elif key == "injection":
                if self.injection_scan_fn is not None:
                    prob = float(self.injection_scan_fn(state))
                elif self.injection_fn is not None:
                    prob = float(self.injection_fn(state))
                else:
                    prob = self.injection_prob
                results[key] = QuestionResult(label="yes" if prob >= 0.5 else "no", probability=prob)
            elif key == "domain_route":
                if self.route_fn is not None:
                    label, confidence = self.route_fn(state)
                else:
                    label, confidence = self.route, self.route_confidence
                results[key] = QuestionResult(
                    label=label,
                    probability=confidence,
                    probabilities={label: confidence},
                )
            elif key == "needs_retrieval":
                prob = 1.0 if self.needs_retrieval else 0.0
                results[key] = QuestionResult(label="yes" if prob >= 0.5 else "no", probability=prob)
            elif key == "sufficiency":
                label = (
                    self.sufficiency_fn(state)
                    if self.sufficiency_fn is not None
                    else self.sufficiency
                )
                results[key] = QuestionResult(
                    label=label,
                    probability=0.85,
                    probabilities={label: 0.85},
                )
        return DecisionResult(results=results)


def make_chunk(
    chunk_id: str,
    chunk_index: int,
    content: str,
    *,
    doc_id: str = "doc-1",
    title: str = "PCAOB AS 3101",
    section_path: list[str] | None = None,
    page_numbers: list[int] | None = None,
    has_injection: bool = False,
    tenant_id: str = "default",
    effective_from: str = "",
    effective_until: str = "",
    custom_metadata: dict[str, Any] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        tenant_id=tenant_id,
        effective_from=effective_from,
        effective_until=effective_until,
        title=title,
        chunk_index=chunk_index,
        section_path=section_path if section_path is not None else ["Critical Audit Matters"],
        page_numbers=page_numbers if page_numbers is not None else [11],
        char_start=0,
        char_end=len(content),
        content=content,
        token_count=len(content.split()),
        has_injection=has_injection,
        injection_score=0.95 if has_injection else 0.01,
        custom_metadata=custom_metadata or {},
    )


async def seed_collection(
    search: Any,
    collection_id: str,
    chunks: list[Chunk],
    *,
    dims: int = 8,
    llm_fake: FakeLLM | None = None,
) -> None:
    await search.create_index(collection_id, dims, [])
    embeddings = [hashed_embedding(chunk.content, dims) for chunk in chunks]
    await search.upsert_chunks(collection_id, chunks, embeddings)
