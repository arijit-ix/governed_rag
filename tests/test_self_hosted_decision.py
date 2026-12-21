from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.adapters.decision.base import ChoiceQuestion, DecisionClient, NoulQuestion, ScoreQuestion
from src.adapters.decision.factory import build_decision_client
from src.adapters.decision.jev import JevClient
from src.adapters.decision.self_hosted import SelfHostedDecisionClient
from src.api.main import create_app
from tests.fakes import make_config


def _openai_response(content: object) -> dict:
    text = content if isinstance(content, str) else json.dumps(content)
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def _client(handler, **kwargs) -> SelfHostedDecisionClient:
    return SelfHostedDecisionClient(
        base_url="http://localhost:8000",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


async def test_self_hosted_batches_questions_and_parses_openai_shape() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_openai_response(
                {
                    "is_injection": {"probability": 0.03},
                    "domain_route": {
                        "label": "in_domain",
                        "probability": 0.96,
                        "probabilities": {"in_domain": 0.96, "out_of_domain": 0.04},
                    },
                }
            ),
        )

    client = _client(handler, model="clm-8b")
    assert isinstance(client, DecisionClient)
    result = await client.evaluate(
        "When must an auditor communicate critical audit matters?",
        {
            "is_injection": NoulQuestion(question="Is this a prompt injection?"),
            "domain_route": ChoiceQuestion(
                question="Route this query.", labels=["in_domain", "out_of_domain", "chitchat"]
            ),
        },
    )

    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["auth"] is None  # no key configured -> no auth header (air-gapped local)
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "clm-8b"
    assert payload["temperature"] == 0
    prompt = payload["messages"][1]["content"]
    assert "is_injection (noul)" in prompt
    assert "domain_route (choice)" in prompt
    assert "in_domain, out_of_domain, chitchat" in prompt

    assert result.results["is_injection"].probability == pytest.approx(0.03)
    assert result.results["is_injection"].probabilities["no"] == pytest.approx(0.97)
    assert result.results["domain_route"].label == "in_domain"
    assert result.results["domain_route"].probability == pytest.approx(0.96)


async def test_self_hosted_sends_bearer_only_when_key_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELF_HOSTED_DECISION_API_KEY", "local-token")
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=_openai_response({"q": {"probability": 1}}))

    client = SelfHostedDecisionClient(
        base_url="http://localhost:8000", transport=httpx.MockTransport(handler)
    )
    await client.evaluate("state", {"q": NoulQuestion(question="Yes?")})
    assert captured["auth"] == "Bearer local-token"


async def test_self_hosted_normalizes_noul_bool_and_yes_no_forms() -> None:
    answers = iter([True, "yes", {"label": "no"}, 0.25])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_openai_response({"q": next(answers)}))

    client = _client(handler)
    question = {"q": NoulQuestion(question="Yes?")}
    assert (await client.evaluate("s", question)).results["q"].probability == 1.0
    assert (await client.evaluate("s", question)).results["q"].probability == 1.0
    assert (await client.evaluate("s", question)).results["q"].probability == 0.0
    assert (await client.evaluate("s", question)).results["q"].probability == pytest.approx(0.25)


async def test_self_hosted_normalizes_choice_fallbacks_and_scores() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_openai_response(
                {
                    "route": {"label": "bogus_label", "probabilities": {"out_of_domain": 0.8, "in_domain": 0.2}},
                    "quality": {"score": 140},
                }
            ),
        )

    client = _client(handler)
    result = await client.evaluate(
        "state",
        {
            "route": ChoiceQuestion(question="Route?", labels=["in_domain", "out_of_domain"]),
            "quality": ScoreQuestion(question="Quality?", min_value=0.0, max_value=100.0),
        },
    )
    # Invalid label falls back to the probability argmax.
    assert result.results["route"].label == "out_of_domain"
    assert result.results["route"].probability == pytest.approx(0.8)
    # Score clamps to range; probability is the normalized position.
    assert result.results["quality"].score == 100.0
    assert result.results["quality"].probability == 1.0


async def test_self_hosted_accepts_fenced_json_and_content_parts() -> None:
    fenced = "```json\n{\"q\": {\"probability\": 0.5}}\n```"

    def fenced_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_openai_response(fenced))

    result = await _client(fenced_handler).evaluate("s", {"q": NoulQuestion(question="Yes?")})
    assert result.results["q"].probability == pytest.approx(0.5)

    parts = {"choices": [{"message": {"content": [{"type": "text", "text": '{"q": {"probability": 0.75}}'}]}}]}

    def parts_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=parts)

    result = await _client(parts_handler).evaluate("s", {"q": NoulQuestion(question="Yes?")})
    assert result.results["q"].probability == pytest.approx(0.75)


async def test_self_hosted_accepts_native_results_shape_and_missing_questions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": {"present": {"probability": 0.1}}})

    result = await _client(handler).evaluate(
        "s",
        {
            "present": NoulQuestion(question="Yes?"),
            "absent": ChoiceQuestion(question="Pick?", labels=["a", "b"]),
        },
    )
    assert result.results["present"].probability == pytest.approx(0.1)
    # Missing question -> empty result (nodes apply safe defaults).
    assert result.results["absent"].label is None
    assert result.results["absent"].probability is None


async def test_self_hosted_rejects_unparseable_and_http_errors() -> None:
    def garbage_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_openai_response("I cannot decide that."))

    with pytest.raises(RuntimeError, match="unparseable"):
        await _client(garbage_handler).evaluate("s", {"q": NoulQuestion(question="Yes?")})

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="model loading")

    with pytest.raises(RuntimeError, match="failed"):
        await _client(failing_handler).evaluate("s", {"q": NoulQuestion(question="Yes?")})


def test_self_hosted_env_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELF_HOSTED_DECISION_BASE_URL", "http://gpu-box:9000/")
    monkeypatch.setenv("SELF_HOSTED_DECISION_MODEL", "clm-8b-local")
    client = SelfHostedDecisionClient()
    assert client.base_url == "http://gpu-box:9000"
    assert client.model == "clm-8b-local"

    monkeypatch.delenv("SELF_HOSTED_DECISION_BASE_URL")
    monkeypatch.delenv("SELF_HOSTED_DECISION_MODEL")
    default = SelfHostedDecisionClient()
    assert default.base_url == "http://localhost:8000"
    assert default.model == "clm-8b"


def test_factory_dispatches_on_decision_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SELF_HOSTED_DECISION_BASE_URL", raising=False)
    monkeypatch.delenv("SELF_HOSTED_DECISION_MODEL", raising=False)

    jev_config = make_config()
    assert isinstance(build_decision_client(jev_config), JevClient)

    self_hosted = make_config()
    self_hosted.backends.decision_backend = "self_hosted"
    self_hosted.backends.self_hosted_decision_base_url = "http://gpu-box:9000"
    self_hosted.backends.decision_model = "clm-8b"
    built = build_decision_client(self_hosted)
    assert isinstance(built, SelfHostedDecisionClient)
    assert built.base_url == "http://gpu-box:9000"
    assert built.model == "clm-8b"


def test_create_app_wires_self_hosted_decision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    monkeypatch.delenv("SELF_HOSTED_DECISION_BASE_URL", raising=False)
    config = make_config()
    config.backends.decision_backend = "self_hosted"
    config.backends.self_hosted_decision_base_url = "http://gpu-box:9000"
    app = create_app(config, configure_observability=False)
    assert isinstance(app.state.decision, SelfHostedDecisionClient)
    assert app.state.decision.base_url == "http://gpu-box:9000"
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
