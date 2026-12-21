"""System 1 DecisionClient protocol and typed question/result models (specs/04 §2.2)."""

from __future__ import annotations

from typing import Any, Literal, Protocol, Union, runtime_checkable

from pydantic import BaseModel, Field


class ChoiceQuestion(BaseModel):
    """Single-label classification with calibrated probabilities."""

    type: Literal["choice"] = "choice"
    question: str
    labels: list[str]


class NoulQuestion(BaseModel):
    """Yes/No boolean decision returning a calibrated probability."""

    type: Literal["noul"] = "noul"
    question: str


class ScoreQuestion(BaseModel):
    """Continuous score in a bounded range."""

    type: Literal["score"] = "score"
    question: str
    min_value: float = 0.0
    max_value: float = 1.0


DecisionQuestion = Union[ChoiceQuestion, NoulQuestion, ScoreQuestion]


class QuestionResult(BaseModel):
    label: str | None = None
    probability: float | None = None
    score: float | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)


class DecisionResult(BaseModel):
    results: dict[str, QuestionResult] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class DecisionClient(Protocol):
    async def evaluate(
        self,
        state: str | dict[str, Any],
        questions: dict[str, DecisionQuestion],
    ) -> DecisionResult: ...
