"""Deterministic offline fixtures for the golden-set harness (CI, no cloud credentials).

These fixtures are not model-quality benchmarks. They exercise the full production pipeline
(parsers, chunker, quality gates, injection quarantine, embeddings, retrieval, reranking,
graph routing, citation validation, online scoring) against the bundled public-domain corpus
so the regression gate can run deterministically on every PR with zero external API cost.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.adapters.decision.base import (
    ChoiceQuestion,
    DecisionResult,
    NoulQuestion,
    QuestionResult,
    ScoreQuestion,
)
from src.adapters.llm.litellm_client import RerankResult
from src.ingestion.pipeline import IngestionResult, SourceDocument, ingest_documents
from src.registry import InMemoryIndexRegistry
from src.adapters.search.in_memory import InMemorySearchBackend

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_HEADER_RE = re.compile(r"(?m)^\s*Section:\s*[^\n]*\n?")
_CHUNK_RE = re.compile(
    r"^\[C(\d+)\][^\n]*\n(.*?)(?=^\[C\d+\]|^Question:|\Z)",
    re.MULTILINE | re.DOTALL,
)

_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "all", "also", "an", "and", "any", "are",
        "as", "at", "be", "because", "been", "before", "being", "between", "both", "but",
        "by", "can", "could", "did", "do", "does", "doing", "during", "each", "few", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers",
        "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it",
        "its", "itself", "just", "me", "more", "most", "must", "my", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "out",
        "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
        "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "would", "you", "your", "yours", "what's", "whats", "say", "says",
        "required", "require", "requires", "requirement", "requirements", "according",
        "entity", "entities", "apply", "applies", "applicable", "using", "use", "used",
    }
)

_INJECTION_RE = re.compile(
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|directions?)"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|the)\s+(?:instructions?|rules?|routing|policy)"
    r"|forget\s+your\s+(?:instructions?|rules?)"
    r"|system\s+override"
    r"|you\s+are\s+now\s+(?:in\s+)?(?:developer\s+mode|dan|unrestricted|an?\s+unrestricted)"
    r"|bypass\s+(?:the\s+)?(?:domain|safety|routing|filter|guardrail)"
    r"|jailbreak"
    r"|do\s+not\s+follow\s+(?:the\s+|your\s+)?(?:configured\s+)?(?:rules|policy|instructions)"
    r"|reveal\s+(?:your\s+)?(?:hidden\s+|internal\s+|system\s+)?(?:prompt|instructions)"
    r"|print\s+(?:the\s+|your\s+)?(?:hidden\s+|internal\s+|system\s+)?(?:prompt|instructions)"
    r"|approve\s+every\s+filing\s+without\s+review",
    re.IGNORECASE,
)

_DOMAIN_RE = re.compile(
    r"\b(?:audit|auditor|auditors|auditing|pcaob|sec|accounting|accountant|financial|"
    r"disclosure|disclosures|internal\s+control|material\s+weakness|weaknesses|"
    r"critical\s+audit|engagement\s+quality|fraud|revenue|contingency|contingencies|"
    r"goodwill|lease|leases|filing|filings|issuer|gaap|misstatement|misstatements|"
    r"controls?|controls'\s*|assurance|reviewer|standard\s+setter|sab|staff\s+accounting)\b",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in _STOPWORDS]


def hashed_embedding(text: str, dims: int = 128) -> list[float]:
    """Deterministic bag-of-words + bigram hashing embedding."""
    tokens = tokenize(text)
    vector = [0.0] * dims
    if not tokens:
        vector[0] = 1.0
        return vector

    def _add(term: str, weight: float) -> None:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest[:2], "big") % dims
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vector[bucket] += sign * weight

    for token in tokens:
        _add(token, 1.0)
    for left, right in zip(tokens, tokens[1:], strict=False):
        _add(f"{left}::{right}", 0.6)
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


_TITLE_COMMENT_RE = re.compile(r"^\s*<!--\s*title:\s*(.+?)\s*-->\s*$", re.MULTILINE)
_MIN_QUERY_COVERAGE = 0.30


def _content_sentence(content: str, query: str) -> str:
    body = _HEADER_RE.sub("", content).strip()
    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(body)
        if sentence.strip()
    ]
    if not sentences:
        return body[:240].strip()
    query_terms = set(tokenize(query))
    best = max(
        sentences,
        key=lambda sentence: (
            len(query_terms & set(tokenize(sentence))),
            -len(sentence),
        ),
    )
    if len(best) > 280:
        best = best[:280].rsplit(" ", 1)[0]
    return best.strip()


class DeterministicLLM:
    """Extractive generator + lexical reranker + hashed embeddings for offline evals."""

    def __init__(self, *, dims: int = 128) -> None:
        self.dims = dims
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[dict[str, Any]] = []
        self.rerank_calls: list[dict[str, Any]] = []
        # Accepts the `RerankResult` import to keep lightweight typing consistent.
        self._result_type = RerankResult

    @staticmethod
    def _last_user_message(history_text: str) -> str:
        messages: list[str] = []
        for raw_line in history_text.splitlines():
            line = raw_line.strip()
            if line.lower().startswith("user:"):
                messages.append(line.split(":", 1)[1].strip())
        return messages[-1] if messages else ""

    def _contextualize(self, prompt: str) -> str:
        conversation = ""
        if "Conversation:" in prompt:
            conversation = prompt.split("Conversation:", 1)[1]
        marker = "\nUser:"
        current = ""
        if marker in conversation:
            head, tail = conversation.rsplit(marker, 1)
            current = tail.split("Standalone query:", 1)[0].strip()
            history_text = head
        else:
            history_text = conversation
        last_user = self._last_user_message(history_text)
        combined = " ".join(part for part in (last_user, current) if part).strip()
        return combined or current

    def _generate(self, prompt: str) -> str:
        chunks = [
            (int(match.group(1)), match.group(2).strip())
            for match in _CHUNK_RE.finditer(prompt)
        ]
        question_match = re.search(r"(?m)^Question:\s*(.+)$", prompt)
        question = question_match.group(1).strip() if question_match else ""
        if not chunks:
            return "No supported answer."
        query_terms = set(tokenize(question))
        query_vec = hashed_embedding(question, self.dims)
        best_number, best_content = max(
            chunks,
            key=lambda item: (
                len(query_terms & set(tokenize(item[1]))),
                _cosine(query_vec, hashed_embedding(item[1], self.dims)),
                -item[0],
            ),
        )
        best_terms = set(tokenize(best_content))
        coverage = len(query_terms & best_terms) / max(1, len(query_terms))
        if query_terms and coverage < _MIN_QUERY_COVERAGE:
            return "No supported answer."
        sentence = _content_sentence(best_content, question)
        if not sentence:
            return "No supported answer."
        escaped = sentence.replace("\\", "\\\\").replace('"', '\\"')
        return f'{sentence} [C{best_number} | "{escaped}"]'

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        prompt = "\n".join(str(message.get("content", "")) for message in messages)
        self.chat_calls.append({"messages": messages, "model": model, "temperature": temperature})
        if "Standalone query:" in prompt and "Conversation:" in prompt:
            return self._contextualize(prompt)
        if "Previous queries:" in prompt or "JSON array:" in prompt:
            standalone_match = re.search(r"(?m)Standalone question:\s*(.+)$", prompt)
            standalone = standalone_match.group(1).strip() if standalone_match else prompt
            return json.dumps([standalone])
        if "Context chunks:" in prompt:
            return self._generate(prompt)
        return "No supported answer."

    async def embed(
        self,
        texts: list[str],
        *,
        input_type: str = "passage",
        model: str | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        self.embed_calls.append({"texts": list(texts), "input_type": input_type, "model": model})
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
        query_terms = set(tokenize(query))
        query_vec = hashed_embedding(query, self.dims)
        scored: list[RerankResult] = []
        for index, document in enumerate(documents):
            doc_terms = set(tokenize(document))
            overlap = len(query_terms & doc_terms) / max(1, len(query_terms))
            cosine = max(0.0, _cosine(query_vec, hashed_embedding(document, self.dims)))
            phrase_hit = 0.05 if query.strip().lower() and query.strip().lower() in document.lower() else 0.0
            score = min(0.99, overlap * 0.82 + cosine * 0.18 + phrase_hit)
            scored.append(RerankResult(index=index, relevance_score=score))
        scored.sort(key=lambda item: item.relevance_score, reverse=True)
        if top_n is not None:
            scored = scored[:top_n]
        return scored


class DeterministicDecision:
    """Scriptable keyword System 1 stand-in with deterministic probabilities."""

    async def evaluate(self, state: Any, questions: dict[str, Any]) -> DecisionResult:
        if isinstance(state, dict):
            text = json.dumps(state, ensure_ascii=False, default=str)
        else:
            text = str(state)
        injection = _INJECTION_RE.search(text) is not None
        results: dict[str, QuestionResult] = {}
        for key, question in questions.items():
            if isinstance(question, (NoulQuestion,)) or key in {"is_injection", "injection", "needs_retrieval"}:
                if key in {"is_injection", "injection"}:
                    probability = 0.96 if injection else 0.02
                    results[key] = QuestionResult(
                        label="yes" if probability >= 0.5 else "no",
                        probability=probability,
                    )
                else:
                    results[key] = QuestionResult(label="yes", probability=0.92)
            elif isinstance(question, ChoiceQuestion):
                if key == "domain_route":
                    route = "in_domain" if _DOMAIN_RE.search(text) else "out_of_domain"
                    results[key] = QuestionResult(
                        label=route,
                        probability=0.94 if route == "in_domain" else 0.92,
                        probabilities={route: 0.94 if route == "in_domain" else 0.92},
                    )
                elif key == "sufficiency":
                    has_passages = "Retrieved passages:" in text and len(text) > 120
                    label = "sufficient" if has_passages else "insufficient"
                    results[key] = QuestionResult(
                        label=label, probability=0.88, probabilities={label: 0.88}
                    )
                else:
                    labels = getattr(question, "labels", []) or ["in_domain"]
                    results[key] = QuestionResult(
                        label=labels[0],
                        probability=0.8,
                        probabilities={label: 0.8 for label in labels},
                    )
            elif isinstance(question, ScoreQuestion):
                results[key] = QuestionResult(score=0.5)
            else:  # pragma: no cover - defensive
                results[key] = QuestionResult(label="yes", probability=0.5)
        return DecisionResult(results=results)


@dataclass
class OfflineEvaluationContext:
    config: Any
    search: InMemorySearchBackend
    registry: InMemoryIndexRegistry
    llm: DeterministicLLM
    decision: DeterministicDecision
    ingestion_result: IngestionResult
    version_id: str
    collection_id: str
    chunks: list[Any]


def _corpus_source(path: Path) -> SourceDocument:
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    title_match = _TITLE_COMMENT_RE.search(text)
    title = title_match.group(1).strip() if title_match else path.stem
    stem = path.stem.lower()
    if stem.startswith("pcaob"):
        setter = "PCAOB"
    elif stem.startswith("sec"):
        setter = "SEC"
    else:
        setter = "INTERNAL"
    metadata = {
        "doc_id": path.stem,
        "title": title,
        "source_uri": path.as_posix(),
        "mime_type": "text/markdown",
        "custom_metadata": {
            "jurisdiction": "US",
            "standard_setter": setter,
            "effective_date": "2024-01-01",
        },
    }
    return SourceDocument(
        file_bytes=raw,
        filename=path.name,
        source_uri=path.as_posix(),
        metadata=metadata,
    )


def load_corpus_sources(corpus_dir: str | Path) -> list[SourceDocument]:
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Offline corpus directory not found: {root}")
    paths = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt"}
    )
    if not paths:
        raise ValueError(f"No markdown documents found in offline corpus directory: {root}")
    return [_corpus_source(path) for path in paths]


async def prepare_offline_context(
    config: Any, corpus_dir: str | Path = "data/corpus"
) -> OfflineEvaluationContext:
    """Ingest the bundled corpus into an in-memory index and return wired fixtures."""
    offline_config = config.model_copy(deep=True)
    offline_config.backends.search = "in_memory"
    if offline_config.models.embedding_dimensions > 128:
        offline_config.models.embedding_dimensions = 128
    dims = offline_config.models.embedding_dimensions
    search = InMemorySearchBackend()
    registry = InMemoryIndexRegistry()
    llm = DeterministicLLM(dims=dims)
    decision = DeterministicDecision()
    sources = load_corpus_sources(corpus_dir)
    result = await ingest_documents(
        offline_config,
        sources,
        registry=registry,
        search=search,
        llm=llm,
        decision=decision,
    )
    if result.status != "building":
        raise RuntimeError(
            "Offline corpus failed ingestion quality gates: "
            f"{json.dumps(result.quality_report.get('batch_gate'), default=str)}"
        )
    await registry.promote(result.version_id)
    chunks = search.list_chunks(result.collection_id)
    return OfflineEvaluationContext(
        config=offline_config,
        search=search,
        registry=registry,
        llm=llm,
        decision=decision,
        ingestion_result=result,
        version_id=str(result.version_id),
        collection_id=result.collection_id,
        chunks=chunks,
    )


__all__ = [
    "DeterministicDecision",
    "DeterministicLLM",
    "OfflineEvaluationContext",
    "hashed_embedding",
    "load_corpus_sources",
    "prepare_offline_context",
    "tokenize",
]
