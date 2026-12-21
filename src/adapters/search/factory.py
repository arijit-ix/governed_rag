"""SearchBackend selection from `backends.search` (specs/04 §1)."""

from __future__ import annotations

from src.adapters.search.base import SearchBackend
from src.adapters.search.in_memory import InMemorySearchBackend
from src.config.models import DomainConfig


def build_search_backend(config: DomainConfig) -> SearchBackend:
    if config.backends.search == "in_memory":
        return InMemorySearchBackend()
    from src.adapters.search.agent_retrieval import AgentRetrievalBackend

    return AgentRetrievalBackend(config.agent_retrieval)
