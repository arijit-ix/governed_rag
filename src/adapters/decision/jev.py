"""TypeSafe AI Jev (`jev-latest`) System 1 client (specs/04 §2.2).

Uses the System 1 HTTP endpoint directly so it stays dependency-light and works behind a
private gateway (`TYPESAFE_BASE_URL`). A `langchain-typesafe` implementation can be swapped in
later behind the same `DecisionClient` protocol without touching graph code.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from src.adapters.decision.base import (
    ChoiceQuestion,
    DecisionQuestion,
    DecisionResult,
    QuestionResult,
    ScoreQuestion,
)

DEFAULT_BASE_URL = "https://api.typesafe.ai"
SYSTEM_ONE_PATH = "/v1/systemone"


def _serialize_question(question: DecisionQuestion) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": question.type, "question": question.question}
    if isinstance(question, ChoiceQuestion):
        payload["labels"] = question.labels
    elif isinstance(question, ScoreQuestion):
        payload["min_value"] = question.min_value
        payload["max_value"] = question.max_value
    return payload


def _first_float(item: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = item.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _parse_response(data: dict[str, Any]) -> DecisionResult:
    raw_results = data.get("results")
    if raw_results is None:
        raw_results = data.get("outputs", {})
    items: list[tuple[str | None, dict[str, Any]]]
    if isinstance(raw_results, dict):
        items = [(str(name), item) for name, item in raw_results.items() if isinstance(item, dict)]
    elif isinstance(raw_results, list):
        items = [
            (item.get("name") or item.get("question_name"), item)
            for item in raw_results
            if isinstance(item, dict)
        ]
    else:
        items = []

    results: dict[str, QuestionResult] = {}
    for name, item in items:
        if not name:
            continue
        probabilities = item.get("probabilities") or {}
        results[name] = QuestionResult(
            label=item.get("choice") or item.get("label"),
            probability=_first_float(item, "probability", "confidence", "prob"),
            score=_first_float(item, "score"),
            probabilities={str(key): float(value) for key, value in probabilities.items()},
        )
    return DecisionResult(results=results, raw=data)


class JevClient:
    """`DecisionClient` implementation calling TypeSafe AI's System 1 endpoint."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "jev-latest",
        timeout_s: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("TYPESAFE_API_KEY", "")
        resolved_base = base_url or os.environ.get("TYPESAFE_BASE_URL") or DEFAULT_BASE_URL
        self._base_url = resolved_base.rstrip("/")
        self._model = model
        self._timeout_s = timeout_s
        self._transport = transport  # injectable for unit tests (httpx.MockTransport)

    async def evaluate(
        self,
        state: str | dict[str, Any],
        questions: dict[str, DecisionQuestion],
    ) -> DecisionResult:
        if not self._api_key:
            raise RuntimeError("TYPESAFE_API_KEY is not set; cannot call the System 1 API.")
        payload = {
            "model": self._model,
            "state": state,
            "questions": [
                {"name": name, **_serialize_question(question)}
                for name, question in questions.items()
            ],
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport) as client:
            response = await client.post(
                f"{self._base_url}{SYSTEM_ONE_PATH}", json=payload, headers=headers
            )
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Unexpected System 1 response payload (expected a JSON object).")
        return _parse_response(data)
