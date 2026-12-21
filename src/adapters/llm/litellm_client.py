"""LiteLLM wrapper for NVIDIA NIM chat, embeddings and rerank (specs/01 §3, specs/04 §1).

`litellm` is imported lazily so config/search unit tests never pay its import cost.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from src.config.models import ModelsConfig


class RerankResult(BaseModel):
    index: int
    relevance_score: float


def _import_litellm() -> Any:
    import litellm

    return litellm


class LiteLLMClient:
    """Thin async facade over LiteLLM for the three System 2 model roles."""

    def __init__(self, models: ModelsConfig) -> None:
        self._models = models

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        litellm = _import_litellm()
        response = await litellm.acompletion(
            model=model or self._models.generator,
            messages=messages,
            temperature=temperature,
            **kwargs,
        )
        content = response.choices[0].message.content
        return content or ""

    async def embed(
        self,
        texts: list[str],
        *,
        input_type: str = "passage",
        model: str | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """Embed texts. `input_type` is "passage" at ingestion and "query" at search."""
        litellm = _import_litellm()
        response = await litellm.aembedding(
            model=model or self._models.embedding,
            input=texts,
            input_type=input_type,
            **kwargs,
        )
        return [[float(value) for value in item["embedding"]] for item in response.data]

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        model: str | None = None,
        top_n: int | None = None,
        **kwargs: Any,
    ) -> list[RerankResult]:
        litellm = _import_litellm()
        response = await litellm.arerank(
            model=model or self._models.reranker,
            query=query,
            documents=documents,
            top_n=top_n,
            **kwargs,
        )
        return [
            RerankResult(index=int(item["index"]), relevance_score=float(item["relevance_score"]))
            for item in response.results
        ]
