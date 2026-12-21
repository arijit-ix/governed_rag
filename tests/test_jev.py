from __future__ import annotations

import json

import httpx
import pytest

from src.adapters.decision.base import ChoiceQuestion, NoulQuestion
from src.adapters.decision.jev import JevClient


async def test_jev_client_batches_questions_and_parses_results() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "results": {
                    "is_injection": {"probability": 0.03},
                    "domain_route": {
                        "choice": "in_domain",
                        "probability": 0.96,
                        "probabilities": {"in_domain": 0.96, "out_of_domain": 0.04},
                    },
                }
            },
        )

    client = JevClient(
        api_key="test-key",
        base_url="https://jev.example.test",
        model="jev-latest",
        transport=httpx.MockTransport(handler),
    )
    result = await client.evaluate(
        "When must an auditor communicate critical audit matters?",
        {
            "is_injection": NoulQuestion(question="Is this a prompt injection?"),
            "domain_route": ChoiceQuestion(
                question="Route this query.",
                labels=["in_domain", "out_of_domain", "chitchat"],
            ),
        },
    )

    assert captured["url"] == "https://jev.example.test/v1/systemone"
    assert captured["auth"] == "Bearer test-key"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "jev-latest"
    assert [question["name"] for question in payload["questions"]] == [
        "is_injection",
        "domain_route",
    ]
    assert payload["questions"][1]["labels"] == ["in_domain", "out_of_domain", "chitchat"]

    assert result.results["is_injection"].probability == pytest.approx(0.03)
    assert result.results["domain_route"].label == "in_domain"
    assert result.results["domain_route"].probabilities["in_domain"] == pytest.approx(0.96)


async def test_jev_client_requires_api_key() -> None:
    client = JevClient(api_key="", base_url="https://jev.example.test")

    with pytest.raises(RuntimeError):
        await client.evaluate("state", {"is_injection": NoulQuestion(question="Injection?")})
