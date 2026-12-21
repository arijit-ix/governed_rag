"""FastAPI entry point (specs/03, specs/04 §5)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from src.adapters.decision.factory import build_decision_client
from src.adapters.llm.litellm_client import LiteLLMClient
from src.adapters.observability.otel import configure_tracing
from src.adapters.observability.scores import build_score_sink
from src.adapters.search.factory import build_search_backend
from src.api.routes import indexes, ingest, query
from src.config import DomainConfig, load_domain_config, load_dotenv
from src.db import dispose_engine
from src.query.context import QueryContext
from src.query.graph import build_graph
from src.registry import build_index_registry


def create_app(
    config: DomainConfig | None = None,
    *,
    registry: Any | None = None,
    search: Any | None = None,
    llm: Any | None = None,
    decision: Any | None = None,
    score_sink: Any | None = None,
    configure_observability: bool | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Optional keyword overrides exist so tests (and offline evals) can inject an in-memory
    registry, search backend, LLM, DecisionClient and score sink without cloud credentials.
    Live exporters are wired automatically for the default production composition (all
    dependencies built from config with `backends.search=agent_retrieval`); pass
    `configure_observability=True/False` to override.
    """
    load_dotenv()
    cfg = config or load_domain_config()
    if configure_observability is None:
        configure_observability = (
            registry is None
            and search is None
            and llm is None
            and decision is None
            and score_sink is None
            and cfg.backends.search != "in_memory"
        )
    if score_sink is None and configure_observability:
        score_sink = build_score_sink(cfg.backends.observability)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if configure_observability:
            configure_tracing(
                service_name="governed-rag",
                observability=cfg.backends.observability,
            )
        yield
        await dispose_engine()

    app = FastAPI(
        title="Governed RAG",
        version="0.1.0",
        description="Governed, cited RAG platform (specs 01-05).",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.llm = llm or LiteLLMClient(cfg.models)
    app.state.decision = decision or build_decision_client(cfg)
    app.state.search = search or build_search_backend(cfg)
    app.state.registry = registry or build_index_registry()
    app.state.score_sink = score_sink
    ctx = QueryContext(
        config=cfg,
        search=app.state.search,
        decision=app.state.decision,
        llm=app.state.llm,
        score_sink=score_sink,
    )
    app.state.query_ctx = ctx
    app.state.graph = build_graph(ctx)

    app.include_router(query.router)
    app.include_router(ingest.router)
    app.include_router(indexes.router)

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "domain": cfg.domain.name,
            "config_version": cfg.domain.config_version,
        }

    return app


load_dotenv()
app = create_app()
