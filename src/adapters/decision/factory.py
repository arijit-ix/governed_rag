"""Build the configured `DecisionClient` (specs/04 §2.2, Phase 3 self-hosted).

Dispatches on ``backends.decision_backend``: ``jev`` (TypeSafe cloud/private gateway) or
``self_hosted`` (in-region OpenAI-compatible local model, e.g. CLM-8B — zero external API).
"""

from __future__ import annotations

from src.adapters.decision.base import DecisionClient
from src.adapters.decision.jev import JevClient
from src.adapters.decision.self_hosted import SelfHostedDecisionClient
from src.config.models import DomainConfig


def build_decision_client(config: DomainConfig) -> DecisionClient:
    backends = config.backends
    if backends.decision_backend == "self_hosted":
        return SelfHostedDecisionClient(
            base_url=backends.self_hosted_decision_base_url or None,
            model=backends.decision_model if backends.decision_model != "jev-latest" else None,
        )
    return JevClient(model=backends.decision_model)


__all__ = ["build_decision_client"]
