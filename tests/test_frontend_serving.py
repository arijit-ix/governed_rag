from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.adapters.observability.scores import InMemoryScoreSink
from src.adapters.search.in_memory import InMemorySearchBackend
from src.api.main import create_app
from src.registry import InMemoryIndexRegistry
from tests.fakes import FakeDecision, FakeLLM, make_config


def _build_app(monkeypatch: pytest.MonkeyPatch, *, frontend_dir: Path | None = None):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    config = make_config()
    return create_app(
        config,
        registry=InMemoryIndexRegistry(),
        search=InMemorySearchBackend(),
        llm=FakeLLM(dims=config.models.embedding_dimensions),
        decision=FakeDecision(),
        score_sink=InMemoryScoreSink(),
        configure_observability=False,
        frontend_dir=frontend_dir,
    )


def _write_build(root: Path) -> Path:
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><div id=\"root\"></div>", encoding="utf-8")
    (root / "assets" / "app.js").write_text("console.log('ui');", encoding="utf-8")
    return root


def test_frontend_is_served_at_ui_with_root_redirect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dist = _write_build(tmp_path / "dist")
    app = _build_app(monkeypatch, frontend_dir=dist)
    with TestClient(app) as client:
        index = client.get("/ui/")
        asset = client.get("/ui/assets/app.js")
        root = client.get("/", follow_redirects=False)
        health = client.get("/healthz")

    assert index.status_code == 200
    assert "id=\"root\"" in index.text
    assert asset.status_code == 200
    assert "console.log('ui')" in asset.text
    assert root.status_code == 307
    assert root.headers["location"] == "/ui/"
    assert health.status_code == 200


def test_frontend_mount_is_skipped_when_build_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _build_app(monkeypatch, frontend_dir=tmp_path / "missing")
    with TestClient(app) as client:
        assert client.get("/ui/").status_code == 404
        assert client.get("/").status_code == 404
        assert client.get("/healthz").status_code == 200


def test_cors_origins_are_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173, https://demo.example")
    app = _build_app(monkeypatch)
    with TestClient(app) as client:
        allowed = client.options(
            "/v1/query",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        denied = client.options(
            "/v1/query",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert denied.headers.get("access-control-allow-origin") is None
