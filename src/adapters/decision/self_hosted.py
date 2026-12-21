"""Self-hosted in-region `DecisionClient` (Phase 3, specs/05 §6).

For air-gapped / zero-external-API deployments, System 1 decisions are served by a local
model (e.g. CLM-8B) behind an OpenAI-compatible chat-completions endpoint — the shape vLLM,
TGI, SGLang and Ollama all expose. The adapter renders the state + typed questions into one
deterministic prompt (temperature 0), requires a JSON answer, and normalizes each answer into
the same `QuestionResult` contract the Jev client produces, so graph/nodes never change.

Servers that natively speak the System 1 results shape (`{"results": {...}}`) are also
accepted. Configuration resolution (first non-empty wins):

* base URL: constructor arg → ``backends.self_hosted_decision_base_url`` (factory) →
  ``SELF_HOSTED_DECISION_BASE_URL`` → ``http://localhost:8000``
* model: constructor arg → ``SELF_HOSTED_DECISION_MODEL`` → ``clm-8b``
* API key: constructor arg → ``SELF_HOSTED_DECISION_API_KEY`` → none (local servers often
  need no auth; when set it is sent as a Bearer token)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from src.adapters.decision.base import (
    ChoiceQuestion,
    DecisionQuestion,
    DecisionResult,
    NoulQuestion,
    QuestionResult,
    ScoreQuestion,
)

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_PATH = "/v1/chat/completions"
DEFAULT_MODEL = "clm-8b"

_SYSTEM_PROMPT = (
    "You are a deterministic classification engine inside a governed RAG platform. "
    "Answer every question from the provided state only. Respond with ONLY a JSON object "
    "mapping each question name to an answer object, with no prose, markdown, or commentary. "
    "For choice questions use {\"label\": \"<one allowed label>\", \"probability\": <0..1>, "
    "\"probabilities\": {\"<label>\": <0..1>, ...}}. For yes/no questions use "
    "{\"probability\": <0..1 for yes>}. For score questions use {\"score\": <number>}."
)


def _render_prompt(state: str | dict[str, Any], questions: dict[str, DecisionQuestion]) -> str:
    state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    lines = [f"State:\n{state_text}", "", "Questions:"]
    for name, question in questions.items():
        if isinstance(question, ChoiceQuestion):
            lines.append(
                f"- {name} (choice): {question.question} "
                f"Allowed labels: {', '.join(question.labels)}"
            )
        elif isinstance(question, ScoreQuestion):
            lines.append(
                f"- {name} (score): {question.question} "
                f"Range: [{question.min_value}, {question.max_value}]"
            )
        else:
            lines.append(f"- {name} (noul): {question.question} Answer yes/no with a probability.")
    lines.append(
        '\nReturn only JSON like {"<name>": {"label": "...", "probability": 0.0, '
        '"probabilities": {...}}} for choice, {"probability": 0.0} for noul, '
        '{"score": 0.0} for score.'
    )
    return "\n".join(lines)


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("response contains no JSON object")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("response JSON is not an object")
    return parsed


def _content_to_items(data: dict[str, Any]) -> dict[str, Any]:
    """Map an HTTP response body to {question_name: raw_answer} from any supported shape."""
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):  # OpenAI content-parts shape
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        if isinstance(content, str) and content.strip():
            return _extract_json_object(content)
        raise ValueError("chat completion response has no message content")
    results = data.get("results", data.get("outputs"))
    if isinstance(results, dict):
        return results
    if isinstance(results, list):
        items: dict[str, Any] = {}
        for item in results:
            if isinstance(item, dict) and (item.get("name") or item.get("question_name")):
                items[str(item.get("name") or item.get("question_name"))] = item
        return items
    if isinstance(data.get("content"), str):
        return _extract_json_object(data["content"])
    raise ValueError("unrecognized decision response shape")


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        label = value.strip().lower()
        if label in {"yes", "true"}:
            return 1.0
        if label in {"no", "false"}:
            return 0.0
        try:
            return float(label)
        except ValueError:
            return None
    return None


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _normalize_choice(item: Any, question: ChoiceQuestion) -> QuestionResult:
    label: Any = None
    probability: float | None = None
    probabilities: dict[str, float] = {}
    if isinstance(item, dict):
        label = item.get("label") or item.get("choice")
        probability = _as_float(item.get("probability", item.get("confidence")))
        raw_probs = item.get("probabilities") or {}
        if isinstance(raw_probs, dict):
            probabilities = {
                str(key): float(value)
                for key, value in raw_probs.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
    elif isinstance(item, str):
        label = item
    if label not in question.labels:
        label = (
            max(probabilities, key=lambda key: probabilities[key])
            if probabilities
            else (question.labels[0] if question.labels else "out_of_domain")
        )
    if label not in probabilities and probability is not None:
        probabilities[label] = probability
    if probability is None:
        probability = probabilities.get(label, 0.0)
    return QuestionResult(
        label=str(label), probability=_clamp(probability, 0.0, 1.0), probabilities=probabilities
    )


def _normalize_noul(item: Any) -> QuestionResult:
    probability: float | None = None
    probabilities: dict[str, float] = {}
    if isinstance(item, dict):
        probability = _as_float(item.get("probability", item.get("confidence", item.get("score"))))
        if probability is None and item.get("label") is not None:
            probability = _as_float(item["label"])
        raw_probs = item.get("probabilities") or {}
        if isinstance(raw_probs, dict):
            probabilities = {
                str(key): float(value)
                for key, value in raw_probs.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
    else:
        probability = _as_float(item)
    if probability is None:
        probability = probabilities.get("yes", 0.0)
    probability = _clamp(probability, 0.0, 1.0)
    probabilities.setdefault("yes", probability)
    probabilities.setdefault("no", _clamp(1.0 - probability, 0.0, 1.0))
    return QuestionResult(probability=probability, probabilities=probabilities)


def _normalize_score(item: Any, question: ScoreQuestion) -> QuestionResult:
    score: float | None = None
    if isinstance(item, dict):
        score = _as_float(item.get("score", item.get("value", item.get("probability"))))
    else:
        score = _as_float(item)
    if score is None:
        score = question.min_value
    score = _clamp(score, question.min_value, question.max_value)
    span = question.max_value - question.min_value
    probability = (score - question.min_value) / span if span > 0 else 0.0
    return QuestionResult(score=score, probability=_clamp(probability, 0.0, 1.0))


def _normalize_item(item: Any, question: DecisionQuestion) -> QuestionResult:
    if isinstance(question, ChoiceQuestion):
        return _normalize_choice(item, question)
    if isinstance(question, ScoreQuestion):
        return _normalize_score(item, question)
    return _normalize_noul(item)


class SelfHostedDecisionClient:
    """`DecisionClient` backed by a self-hosted OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        path: str = DEFAULT_PATH,
        timeout_s: float = 30.0,
        max_tokens: int = 512,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_base = (
            base_url
            or os.environ.get("SELF_HOSTED_DECISION_BASE_URL", "")
            or DEFAULT_BASE_URL
        )
        self._base_url = resolved_base.rstrip("/")
        self._path = path if path.startswith("/") else f"/{path}"
        self._api_key = (
            api_key if api_key is not None else os.environ.get("SELF_HOSTED_DECISION_API_KEY", "")
        )
        self._model = (
            model or os.environ.get("SELF_HOSTED_DECISION_MODEL", "") or DEFAULT_MODEL
        )
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._transport = transport  # injectable for unit tests (httpx.MockTransport)

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model(self) -> str:
        return self._model

    async def evaluate(
        self,
        state: str | dict[str, Any],
        questions: dict[str, DecisionQuestion],
    ) -> DecisionResult:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _render_prompt(state, questions)},
            ],
            "temperature": 0,
            "max_tokens": self._max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_s, transport=self._transport
            ) as client:
                response = await client.post(
                    f"{self._base_url}{self._path}", json=payload, headers=headers
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Self-hosted decision endpoint at {self._base_url}{self._path} failed: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError("Self-hosted decision endpoint returned a non-object payload.")
        try:
            items = _content_to_items(data)
        except (ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Self-hosted decision model {self._model} returned unparseable output: {exc}"
            ) from exc

        results: dict[str, QuestionResult] = {}
        for name, question in questions.items():
            if name in items:
                results[name] = _normalize_item(items[name], question)
            else:
                # Missing question: empty result; nodes apply their safe defaults.
                results[name] = QuestionResult()
        return DecisionResult(results=results, raw=data)


__all__ = ["SelfHostedDecisionClient"]
