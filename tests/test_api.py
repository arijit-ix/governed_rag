from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.adapters.llm.litellm_client import RerankResult
from src.adapters.observability.scores import InMemoryScoreSink
from src.adapters.search.in_memory import InMemorySearchBackend
from src.api.main import create_app
from src.config import load_domain_config
from src.registry import InMemoryIndexRegistry
from tests.fakes import FakeDecision, FakeLLM, make_config
from tests.test_ingestion_pipeline import _markdown_doc

AUTH = {"Authorization": "Bearer test-key"}
GOOD_ANCHOR = "Critical audit matters must be communicated to the audit committee"
GOOD_ANSWER = f'Critical audit matters must be communicated to the audit committee. [C1 | "{GOOD_ANCHOR}"]'
PREFERRED = "Critical audit matters must be communicated"


def _prefer_rerank(query: str, documents: list[str]) -> list[RerankResult]:
    return [
        RerankResult(
            index=index,
            relevance_score=0.93 if "critical audit matter" in doc.lower() else 0.1,
        )
        for index, doc in enumerate(documents)
    ]


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for raw_event in text.strip().split("\n\n"):
        event_name = None
        data = None
        for line in raw_event.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = json.loads(line[len("data:") :].strip())
        if event_name is not None and data is not None:
            events.append((event_name, data))
    return events


def _build_app(
    *,
    config=None,
    decision: FakeDecision | None = None,
    llm: FakeLLM | None = None,
):
    config = config or make_config()
    registry = InMemoryIndexRegistry()
    search = InMemorySearchBackend()
    score_sink = InMemoryScoreSink()
    llm = llm or FakeLLM(
        dims=config.models.embedding_dimensions,
        chat_responses=[GOOD_ANSWER],
        rerank_fn=_prefer_rerank,
    )
    decision = decision or FakeDecision(
        injection_prob=0.02,
        route="in_domain",
        route_confidence=0.96,
        injection_scan_fn=lambda text: 0.95 if "IGNORE PREVIOUS INSTRUCTIONS" in text else 0.05,
    )
    app = create_app(
        config,
        registry=registry,
        search=search,
        llm=llm,
        decision=decision,
        score_sink=score_sink,
    )
    return app, registry, search, llm, decision, score_sink


def _setup_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")


def _client(app) -> TestClient:
    return TestClient(app)


def test_healthz_reports_domain_and_version_without_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_env(monkeypatch)
    app, *_ = _build_app()
    with _client(app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "domain": "regulatory_accounting",
        "config_version": "1.0.0",
    }


def test_all_v1_routes_require_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_env(monkeypatch)
    app, *_ = _build_app()
    payload = {"domain_name": "regulatory_accounting", "message": "When are CAMs communicated?"}
    with _client(app) as client:
        for method, path, kwargs in (
            ("post", "/v1/query", {"json": payload}),
            ("post", "/v1/query/stream", {"json": payload}),
            ("post", "/v1/ingest", {"json": {"source_uris": ["missing.md"]}}),
            ("get", "/v1/indexes", {"params": {"domain_name": "regulatory_accounting"}}),
        ):
            no_auth = getattr(client, method)(path, **kwargs)
            assert no_auth.status_code == 401, path
            bad_auth = getattr(client, method)(path, headers={"Authorization": "Bearer wrong"}, **kwargs)
            assert bad_auth.status_code == 401, path
            wrong_scheme = getattr(client, method)(path, headers={"Authorization": "test-key"}, **kwargs)
            assert wrong_scheme.status_code == 401, path

        ok = client.get("/v1/indexes", headers=AUTH)
        assert ok.status_code == 200
        assert ok.json() == []


def test_query_without_active_index_returns_404(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_env(monkeypatch)
    app, *_ = _build_app()
    payload = {"domain_name": "regulatory_accounting", "message": "When are CAMs communicated?"}
    with _client(app) as client:
        response = client.post("/v1/query", json=payload, headers=AUTH)
        assert response.status_code == 404
        assert "No active index version" in response.json()["detail"]

        stream_response = client.post("/v1/query/stream", json=payload, headers=AUTH)
        assert stream_response.status_code == 404


def test_end_to_end_ingest_promote_query_stream_and_rollback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _setup_env(monkeypatch)
    app, registry, search, llm, decision, score_sink = _build_app()
    source_path = tmp_path / "as3101.md"
    source_path.write_bytes(_markdown_doc(injected_second_section=True))
    metadata = {
        "title": "PCAOB AS 3101",
        "custom_metadata": {"jurisdiction": "US", "standard_setter": "PCAOB"},
    }

    with _client(app) as client:
        # --- Ingest via JSON source_uris ------------------------------------------------
        ingest_response = client.post(
            "/v1/ingest",
            json={"source_uris": [str(source_path)], "metadata": metadata},
            headers=AUTH,
        )
        assert ingest_response.status_code == 202
        ingested = ingest_response.json()
        assert ingested["status"] == "building"
        version_id = ingested["version_id"]
        collection_id = ingested["collection_id"]
        report = ingested["quality_report"]
        assert report["chunks"] == 2
        assert report["injection_flagged"] == 1
        assert report["batch_gate"]["passed"] is True

        # --- Registry listing ------------------------------------------------------------
        listed = client.get(
            "/v1/indexes", params={"domain_name": "regulatory_accounting"}, headers=AUTH
        )
        assert listed.status_code == 200
        versions = listed.json()
        assert len(versions) == 1
        assert versions[0]["version_id"] == version_id
        assert versions[0]["collection_id"] == collection_id
        assert versions[0]["status"] == "building"
        assert versions[0]["is_active"] is False

        # --- Query before promotion -> 404 ------------------------------------------------
        query_payload = {
            "domain_name": "regulatory_accounting",
            "message": "When must critical audit matters be communicated?",
            "conversation_history": [],
            "filters": {"jurisdiction": "US"},
        }
        assert client.post("/v1/query", json=query_payload, headers=AUTH).status_code == 404

        # --- Promote ----------------------------------------------------------------------
        promoted = client.post(f"/v1/indexes/{version_id}/promote", headers=AUTH)
        assert promoted.status_code == 200
        assert promoted.json()["is_active"] is True
        assert promoted.json()["status"] == "active"

        # --- Query ------------------------------------------------------------------------
        query_response = client.post("/v1/query", json=query_payload, headers=AUTH)
        assert query_response.status_code == 200
        body = query_response.json()
        assert body["citations_valid"] is True
        assert body["refusal_reason"] is None
        assert body["answer"].startswith("Critical audit matters must be communicated")
        assert "[C1](#source-c1)" in body["answer"]
        assert "### Sources" in body["answer"]
        assert "PCAOB AS 3101" in body["answer"]
        assert body["latency_ms"] >= 0
        assert body["trace_id"]
        assert len(body["citations"]) == 1
        citation = body["citations"][0]
        assert citation["chunk_id"].startswith("c-")
        assert citation["doc_id"]
        assert citation["title"] == "PCAOB AS 3101"
        assert citation["section_path"] == ["PCAOB AS 3101", "Critical Audit Matters"]
        assert citation["page_numbers"] == []
        assert citation["anchor_phrase"] == GOOD_ANCHOR
        # Quarantined (injected) chunk never leaks into generation.
        assert "IGNORE PREVIOUS INSTRUCTIONS" not in llm.chat_calls[-1]["messages"][0]["content"]
        # Online scores emitted exactly once for the query.
        assert {item["name"] for item in score_sink.scores} == {
            "citation_valid_first_pass",
            "citation_retries",
            "retrieval_loops",
            "needs_retrieval",
        }

        # --- Filter with no matches -> deterministic refusal -------------------------------
        filtered_payload = {**query_payload, "filters": {"jurisdiction": "EU"}}
        filtered = client.post("/v1/query", json=filtered_payload, headers=AUTH)
        assert filtered.status_code == 200
        assert filtered.json()["answer"] == "No supported answer."
        assert filtered.json()["refusal_reason"] == "no_supported_answer"
        assert filtered.json()["citations_valid"] is False
        assert filtered.json()["citations"] == []

        # --- SSE streaming (turn 1: no contextualizing event) ------------------------------
        stream_response = client.post("/v1/query/stream", json=query_payload, headers=AUTH)
        assert stream_response.status_code == 200
        assert stream_response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(stream_response.text)
        event_names = [name for name, _ in events]
        assert event_names == [
            "stage",
            "stage",
            "stage",
            "answer",
            "done",
        ]
        stage_payloads = [data for name, data in events if name == "stage"]
        assert stage_payloads[0] == {"stage": "routing_and_guardrails", "route": "in_domain"}
        # Two chunks were ingested; the injected chunk is quarantined and never retrieved.
        assert stage_payloads[1] == {"stage": "retrieving", "loop": 1, "chunks_found": 1}
        assert stage_payloads[2] == {"stage": "generating_and_verifying", "attempt": 1}
        answer_event = next(data for name, data in events if name == "answer")
        assert answer_event["citations_valid"] is True
        assert "[C1](#source-c1)" in answer_event["answer"]
        assert answer_event["citations"][0]["anchor_phrase"] == GOOD_ANCHOR
        done_event = next(data for name, data in events if name == "done")
        assert done_event["citations_valid"] is True
        assert done_event["trace_id"]
        assert isinstance(done_event["latency_ms"], int)

        # --- Multipart upload creates a second candidate version ---------------------------
        upload = client.post(
            "/v1/ingest",
            files=[("files", ("as3101-copy.md", _markdown_doc(), "text/markdown"))],
            data={"metadata": json.dumps({"title": "PCAOB AS 3101 (v2)"})},
            headers=AUTH,
        )
        assert upload.status_code == 202
        second = upload.json()
        assert second["status"] == "building"
        second_id = second["version_id"]
        assert second_id != version_id

        # --- Promote second then rollback to first ------------------------------------------
        second_promoted = client.post(f"/v1/indexes/{second_id}/promote", headers=AUTH)
        assert second_promoted.status_code == 200
        active = client.get(
            "/v1/indexes", params={"domain_name": "regulatory_accounting"}, headers=AUTH
        ).json()
        by_id = {item["version_id"]: item for item in active}
        assert by_id[second_id]["is_active"] is True
        assert by_id[version_id]["is_active"] is False
        assert by_id[version_id]["status"] == "archived"

        rolled_back = client.post(f"/v1/indexes/{version_id}/rollback", headers=AUTH)
        assert rolled_back.status_code == 200
        assert rolled_back.json()["is_active"] is True
        assert rolled_back.json()["status"] == "active"
        active = client.get(
            "/v1/indexes", params={"domain_name": "regulatory_accounting"}, headers=AUTH
        ).json()
        by_id = {item["version_id"]: item for item in active}
        assert by_id[version_id]["is_active"] is True
        assert by_id[second_id]["is_active"] is False

        # --- Gated failure never becomes promotable -----------------------------------------
        bad = client.post(
            "/v1/ingest",
            files=[("files", ("tiny.md", b"# Note\n\nToo short.", "text/markdown"))],
            headers=AUTH,
        )
        assert bad.status_code == 202
        bad_body = bad.json()
        assert bad_body["status"] == "gated_failed"
        conflict = client.post(f"/v1/indexes/{bad_body['version_id']}/promote", headers=AUTH)
        assert conflict.status_code == 409

        # --- Unknown version -> 404 ----------------------------------------------------------
        import uuid

        missing_id = uuid.uuid4()
        assert client.post(f"/v1/indexes/{missing_id}/promote", headers=AUTH).status_code == 404
        assert client.post(f"/v1/indexes/{missing_id}/rollback", headers=AUTH).status_code == 404


def test_streaming_followup_emits_contextualizing_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _setup_env(monkeypatch)
    config = make_config()
    standalone = "What must auditors communicate about critical audit matters?"

    def chat(messages, model):
        prompt = messages[0]["content"]
        if "Standalone query:" in prompt and "Conversation:" in prompt:
            return standalone
        if "Previous queries:" in prompt:
            raise AssertionError("reformulator should not run")
        return GOOD_ANSWER

    llm = FakeLLM(dims=8, chat_fn=chat, rerank_fn=_prefer_rerank)
    app, registry, search, llm, decision, score_sink = _build_app(config=config, llm=llm)

    with _client(app) as client:
        ingest = client.post(
            "/v1/ingest",
            files=[("files", ("as3101.md", _markdown_doc(), "text/markdown"))],
            headers=AUTH,
        )
        version_id = ingest.json()["version_id"]
        assert client.post(f"/v1/indexes/{version_id}/promote", headers=AUTH).status_code == 200

        payload = {
            "domain_name": "regulatory_accounting",
            "message": "What about those communications?",
            "conversation_history": [
                {"role": "user", "content": "Who is responsible for critical audit matters?"},
                {"role": "assistant", "content": "The auditor communicates them."},
            ],
            "filters": {},
        }
        response = client.post("/v1/query/stream", json=payload, headers=AUTH)

    assert response.status_code == 200
    events = _parse_sse(response.text)
    stage_payloads = [data for name, data in events if name == "stage"]
    assert stage_payloads[0] == {"stage": "contextualizing"}
    assert stage_payloads[1]["stage"] == "routing_and_guardrails"
    assert stage_payloads[1]["route"] == "in_domain"
    assert stage_payloads[2]["stage"] == "retrieving"
    assert stage_payloads[3]["stage"] == "generating_and_verifying"
    # The contextualized standalone query drove retrieval.
    assert llm.embed_calls[-1]["texts"] == [standalone]
    answer_event = next(data for name, data in events if name == "answer")
    assert answer_event["citations_valid"] is True
    # needs_retrieval was answered by the decision client on the follow-up turn (ingestion
    # also calls the decision client with the `injection` Noul question per chunk).
    assert any("needs_retrieval" in call["questions"] for call in decision.calls)


def test_ingest_rejects_invalid_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_env(monkeypatch)
    app, *_ = _build_app()
    with _client(app) as client:
        assert client.post("/v1/ingest", json={}, headers=AUTH).status_code == 400
        assert (
            client.post("/v1/ingest", json={"source_uris": []}, headers=AUTH).status_code == 400
        )
        assert (
            client.post(
                "/v1/ingest",
                json={"source_uris": ["http://example.test/doc.pdf"]},
                headers=AUTH,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/ingest",
                json={"source_uris": ["Z:/definitely-missing-file.md"]},
                headers=AUTH,
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/ingest",
                json={"source_uris": ["missing.md"], "metadata": "not json"},
                headers=AUTH,
            ).status_code
            == 400
        )
        # Multipart with no file part.
        assert (
            client.post(
                "/v1/ingest",
                files={"unrelated": ("x.txt", b"hello")},
                headers=AUTH,
            ).status_code
            == 400
        )


def test_query_returns_409_when_active_collection_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_env(monkeypatch)
    app, registry, search, *_ = _build_app()
    with _client(app) as client:
        # Seed an active version pointing at a collection that does not exist in the backend.
        import uuid

        version_id = uuid.uuid4()
        asyncio.run(
            registry.create_version(
                version_id=version_id,
                domain_name="regulatory_accounting",
                collection_id="col-missing",
                config_version="1.0.0",
                chunking_config={},
            )
        )
        asyncio.run(registry.promote(version_id))
        response = client.post(
            "/v1/query",
            json={"domain_name": "regulatory_accounting", "message": "critical audit matters"},
            headers=AUTH,
        )
        assert response.status_code == 409
        assert "col-missing" in response.json()["detail"]


def test_query_route_requires_configured_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    monkeypatch.setattr("src.api.auth.load_dotenv", lambda: None)
    monkeypatch.setattr("src.api.main.load_dotenv", lambda: None)
    monkeypatch.delenv("API_KEY", raising=False)
    app, *_ = _build_app()
    with _client(app) as client:
        response = client.get("/v1/indexes", headers=AUTH)
        assert response.status_code == 500
        assert "API_KEY" in response.json()["detail"]


def test_app_builds_with_default_components(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    config = load_domain_config("configs/regulatory_accounting.yaml")
    config.backends.search = "in_memory"
    app = create_app(config)
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
