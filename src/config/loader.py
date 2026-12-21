"""YAML loader with `${ENV_VAR}` expansion (specs/04 §1)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from src.config.models import DomainConfig

DEFAULT_CONFIG_PATH = Path("configs") / "regulatory_accounting.yaml"
_ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_VAR.sub(lambda match: os.environ.get(match.group(1), ""), value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def load_domain_config(path: str | Path | None = None) -> DomainConfig:
    """Load and validate a domain YAML config.

    Resolution order: explicit `path`, then the `DOMAIN_CONFIG` env var, then the reference
    config at `configs/regulatory_accounting.yaml`.
    """
    if path is None:
        path = os.environ.get("DOMAIN_CONFIG") or DEFAULT_CONFIG_PATH
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return DomainConfig.model_validate(_expand_env(raw))
