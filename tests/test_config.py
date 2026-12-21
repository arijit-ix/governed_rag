from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import DomainConfig, load_domain_config

REFERENCE_CONFIG = "configs/regulatory_accounting.yaml"


def test_reference_config_loads_and_expands_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")

    config = load_domain_config(REFERENCE_CONFIG)

    assert config.domain.name == "regulatory_accounting"
    assert config.agent_retrieval.project_id == "test-project"
    assert config.backends.search == "agent_retrieval"
    assert config.ingestion.chunking.strategy == "structure_aware"
    assert config.retrieval.max_search_loops == 2
    assert config.citations.max_repair_retries == 2
    assert config.citations.fallback_mode == "refuse"
    assert [field.name for field in config.metadata_schema] == [
        "jurisdiction",
        "standard_setter",
        "effective_date",
    ]


def test_unset_env_var_expands_to_empty_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)

    config = load_domain_config(REFERENCE_CONFIG)

    assert config.agent_retrieval.project_id == ""


def test_invalid_thresholds_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    raw = load_domain_config(REFERENCE_CONFIG).model_dump()
    raw["retrieval"]["rerank_low_threshold"] = 0.9  # must stay below rerank_high_threshold

    with pytest.raises(ValidationError):
        DomainConfig.model_validate(raw)


def test_unknown_config_keys_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project")
    raw = load_domain_config(REFERENCE_CONFIG).model_dump()
    raw["citations"]["repair_retries"] = 2  # typo for max_repair_retries

    with pytest.raises(ValidationError):
        DomainConfig.model_validate(raw)
